# Engine & Kernel Optimization Guide

Practical engineering guidelines for profiling, tuning, and writing high-performance CUDA/CPU kernels across Strata engines (`strata`, `strata-q4lite`, `strata-hy4`, `strata-inkling`) on new hardware — including legacy **Pascal (`sm_61`)** and multi-GPU workstations.

---

## 1. Measure Hardware & Bottlenecks First

Never tune blind. Before touching flags or kernels, capture the machine's actual topology:

```bash
# CPU cores, NUMA, and exact SIMD ISA (AVX2 vs AVX-512F/BW/VL vs AVX-512 VNNI/VBMI)
lscpu | grep -E "Model name|CPU\(s\)|Thread|Core|Socket|NUMA|Flags"

# GPU interconnect topology (PHB/SYS = PCIe host bridge, PIX = shared switch, NV# = NVLink)
nvidia-smi topo -m

# VRAM & driver version
nvidia-smi --query-gpu=index,name,compute_cap,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv
```

### Key Hardware Pitfalls to Check Immediately
- **AVX-512 sub-extensions:** Skylake-X / Cascade Lake Xeons (e.g. Xeon W-2123) have `avx512f/bw/vl/dq` but **lack** `avx512vnni` and `avx512vbmi`. Kernels requiring VNNI/VBMI (like `hy4_cpu_k512.cpp`) will correctly fall back to `fast(avx2)`.
- **PCIe topology (`PHB`/`SYS`):** When two GPUs sit behind a host bridge without a PCIe switch or NVLink, P2P can be slower than host-pinned bounce buffers — always A/B test.
- **Lookup tables (PLE / Engram) MUST live on SSD:** `--ple-io direct` and `Hy4-Flash-Engram-Q8.strata` issue thousands of random 4 KB `O_DIRECT` reads per second. Spinning HDDs (~100 IOPS) crush decode to ~2 tok/s; SATA/NVMe SSDs deliver 30,000–70,000+ pages/s (~0.02 s overhead).

---

## 2. Built-In Engine Profiling

Always start with each engine's built-in profiler before reaching for Nsight:

### `strata` / `strata-q4lite`
Check `~/.strata/logs/<profile>.engine.log` for:
- `PLE direct read probe: <N> rows/s` (target > 25,000 rows/s on SSD)
- `expert cache <S> slots ...` and `decode expert cache hit rate: <P>%`
- `KV streaming: <P>% of ... block reads hit VRAM`
- `prompt <N> tokens ... (<tok/s>), <M> generated ... (<tok/s>), drafts accepted <A> of <B>`

### `strata-hy4`
Run standalone CLI with `--prof` (or `--prof2` for per-layer breakdown):
```bash
strata-hy4 --model <SQ-64.strata> --engram <Engram-Q8.strata> \
  --gpus 0,1 --kv q8 --draft dfly2 --tokens <prompt.txt> --gen 128 --prof
```
Read these exact lines:
- `[load] multi-GPU experts`: how many experts fit in VRAM per GPU vs RAM vs SSD
- `[cpuexp]`: active ISA (`avx2` / `avx512`), thread count, THP (`AnonHugePages`), resident GB
- `[engram-probe]`: random pages/s and `io` seconds per generation
- `[prof prefill]`: time split across `engram`, `attn swa/sparse`, `mlp0`, `moe`
- `[spec]`: `accepted drafts per step`, `draft ms/step`, `verify ms/step`, `plain ms/step`, and `verify ms by m: m2=.. m8=..`

### Deep GPU / System Profiling (Nsight)
- **Timeline / overlap gaps (CPU wait, PCIe H2D/D2H stalls, CUDA Graph breaks):**
  ```bash
  nsys profile -t cuda,nvtx,osrt -o trace ./strata-hy4 ...
  ```
- **Single-kernel roofline (memory BW vs compute, occupancy, register spills, L1/smem bank conflicts):**
  ```bash
  ncu --set full --kernel-name <kernel_regex> ./strata ...
  ```

---

## 3. System-Level Tuning Levers (Ranked by Impact)

### 3.1 Maximize VRAM Expert Residency
Every expert that moves from RAM to VRAM eliminates PCIe/CPU latency on every hit:
- **Use Q8 KV cache:** `--kv int8` (`strata`) or `--kv q8` (`strata-hy4`) — cuts KV VRAM ~2× with negligible quality loss (avoid `q4_0` KV, which degrades reasoning).
- **Use growable / resident KV caps:**
  - `strata`: `--kv-resident 4096..16384`
  - `strata-hy4`: `HY4_KV_INIT_SLOTS=16384` (starts sparse KV+indexer at 16K and auto-grows to 128K+, freeing ~1.5–1.7 GiB on GPU0 for extra hot experts!).
- **Always supply `--expert-profile`** (`expert-profile-real.bin` / `expert-profile.bin`) so VRAM caches the highest-frequency routed experts rather than arbitrary layers.

### 3.2 Multi-GPU Strategy
- **100% VRAM-resident models (e.g. Qwen4 `Gyro-M` on 2× P4000):**
  - `--layer-split <K>` + `--pipeline-windows 1` overlaps verify windows across both GPUs (+5–12% decode).
  - `STRATA_SELECT_SIMT=1` improves prefill throughput on Pascal.
- **RAM-spilled models (e.g. `UD-Q8_K_XL`, `Hy4-Flash-SQ-64`):**
  - Compare `--gpus 0,1` (expert parallelism) vs `--layer-split auto` — EP often wins when GPU1 can hold a large contiguous hot-expert bank while GPU0 holds trunk+KV.
  - Test `HY4_DEC_PCIE_SHARE` (default `-1` = auto-calibrated PCIe DMA + CPU hybrid split during multi-token verify `m=2..8`) — on low-core CPUs (4C/8T), offloading 35–60% of missed experts over PCIe to the GPUs can beat CPU-only execution.

### 3.3 CPU Expert Pool Tuning
- **Thread count (`HY4_CPU_THREADS` / `--pool-workers`):** Start at physical core count, then test `physical + 2` and `all logical threads`. Memory-bandwidth-bound MoE GEMVs often peak at `physical cores` or `physical + 2`, while compute-bound dequant (e.g. `TQ2_T`/`TQP6`/`S_K`) can gain from SMT.
- **Memory pages:** Disable THP on `strata` (`STRATA_NO_ARENA_THP=1`) if arena allocation stalls; on `strata-hy4`, check `[cpuexp] THP` and `HY4_ENGRAM_CACHE_MIB=1024..2048` when RAM has headroom.

### 3.4 Speculative Decoding (`MTP` / `DFly2`)
- Speculative decoding turns decode from `m=1` GEMV into `m=4..8` batched verify — **optimize `m=4..8` kernels first!**
- Use language-matched draft vocabularies (`--mtp-draft-vocab draft_vocab_en_it.bin`) for higher acceptance rates.
- Watch `[spec] accepted histogram`: if mean acceptance drops below ~1.5, drafting overhead may outweigh verify savings.

---

## 4. Writing & Porting CUDA / CPU Kernels

### 4.1 Pascal (`sm_61`) Kernel Guidelines
- **No Tensor Cores / no BF16 MMA:** Use `__dp4a(int a, int b, int c)` (4× int8 MAC per instruction) for both prefill and decode quantization kernels.
- **Codebook & LUT placement:** Keep dequantization codebooks **≤ 8 KiB** so they stay resident in Pascal's L1/texture cache (`__ldg`) or shared memory without thrashing.
- **Shared memory & occupancy:** Pascal SMs have 96 KiB shared memory (max 48 KiB/block) and 64K 32-bit registers. Watch `ptxas -v` register counts (`--maxrregcount` or tighter live ranges) to keep ≥ 2–4 active blocks/SM.
- **Warp primitives:** Use `__shfl_xor_sync(0xffffffff, ...)` (supported on `sm_61` with CUDA 12.x); guard all `sm_70+` / `sm_80+` (`mma.sync`, `cp.async`, `bf16` intrinsics) behind `#if __CUDA_ARCH__ >= 800`.

### 4.2 x86 CPU Kernel Guidelines
- **Strict TU isolation for ISA targets:** Keep AVX-512 kernels in a separate `.cpp` file compiled with `-mavx512f -mavx512bw ...` (or `__attribute__((target(...)))`) so the compiler never emits EVEX instructions in shared dispatch code before runtime CPUID checks.
- **Software prefetching:** For MoE expert rows streaming from RAM, prefetch 2–4 rows ahead (`_mm_prefetch`) and align hot weight blocks to 64-byte cache lines.

### 4.3 Mandatory Verification Checklist (Before Keeping Any Optimization)
1. **Never hardcode derived strides, byte sizes, or geometry constants:** Always query the single source of truth (e.g. `mla_cache_bytes(1, kv_q8)` instead of `576 * 2`; tensor shapes from the GGUF/pack header instead of magic constants). Hardcoded FP16 row sizes break `--kv q8` (`ConvCache` `HIP error 1`), hardcoded layer counts break MTP blocks, and hardcoded VRAM reserves break 8 GB cards.
2. **Parity test:** Bit-exact (or KL < `1e-3`) against the reference FP32/CPU kernel (`tqp_cpu_test`, `iq_parity`, `--spec-check`).
3. **Cold multi-chunk prefill (>4K tokens) + needle recall:** Catches KV indexing, RoPE, and chunk-boundary bugs that short 50-token prompts miss.
4. **256-token decode in target languages (EN + IT):** Verify decode tok/s, draft acceptance rate, and natural output quality.
5. **Zero engine errors:** Check `~/.strata/logs/<profile>.engine.log` for zero `non-finite`, `NaN`, or CUDA errors, plus verify peak VRAM (`nvidia-smi`) and RAM RSS (`ps`).
