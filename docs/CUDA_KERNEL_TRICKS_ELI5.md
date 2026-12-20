# The Complete CUDA & Inference Engine Optimization Handbook (ELI5)

A jargon-decoded, model-agnostic encyclopedia of **every major GPU kernel, memory, math, and multi-GPU trick** distilled from:
- **Strata** (`qsa_*`, `iq_kernels`, `dense_i8_tc`, `i8_expert`, `q4_sealkv`, `vhead_bitplane`, `q4_gdn`, `q4_moe`, `q4_tree`, `hy4_gpu`, `inkling2`, `hybrid_doorbell`, `peer_experts`)
- **Betelgeuse** (`tools/inkling2`, `tools/qsa-host` BasinKV, `mmq-few`, `mmvq` sparse MoE, LRU CUDA graph cache)
- **`llama.cpp` (`ggml-cuda`)** (`fattn-vec`/`fattn-tile`, `vecdotq`, `norm`, `rope`, `softmax`, `topk-moe`, `gated_delta_net`, `ssm-scan`, `allreduce`)

Designed to carry straight into a **brand-new inference engine built from scratch**—targeting **both** older GPUs (like Pascal `sm_61` Quadro P4000s) and modern GPUs (`sm_80`+ Ampere/Ada/Hopper/Blackwell).

---

## Chapter 0 — The 60-Second Mental Model of a GPU (ELI5)

Picture a GPU as a **giant factory**:

- **Warps (Teams of 32):** Workers are chained in teams of **32** called a **warp**. All 32 do the exact same instruction at the exact same tick. If only 8 have work, 24 stand idle.
- **SMs (Factory Rooms):** A Quadro P4000 has **14 rooms** (SMs). Each room holds several teams at once so while Team A waits for parts from the warehouse, Team B works. How many teams fit per room is **occupancy**.
- **Registers (Each Worker's Hands):** Instant speed, tiny space.
- **Shared Memory / SMEM (The Room's Whiteboard):** Very fast, shared inside one **block (CTA)**, capped at **48 KiB on Pascal `sm_61`** (vs 99–228 KiB on `sm_80`+). Hogging whiteboard space kicks other teams out of the room.
- **L2 Cache (The Hallway Shelf — 2 MB on P4000):** Shared by all rooms. Dumping giant streams of one-time weights onto the shelf knocks off the activations and KV cache everyone else needed.
- **VRAM (The Main Warehouse — 8 GB per P4000):** Big, much slower than hands. **LLM decode (1 token at a time) is almost always waiting on VRAM bandwidth**, not math.
- **Host RAM + PCIe (The Truck Road Outside):** Huge (64 GB), narrow road (~10–12 GB/s on PCIe 3.0).

### The 5 Golden Pascal (`sm_61`) Gotchas
If you want your new engine to fly on `sm_61` (GTX 10-series / Quadro P4000) AND modern GPUs:
1. **`half2` (`__hadd2`/`__hsub2`/`__hmul2`/`__hfma2`) runs at 1/64th speed on `sm_61`!** Never do FP16 ALU math on `__CUDA_ARCH__ == 610`. Convert `half2 ↔ float2`, compute in FP32, or use **`__dp4a`** (4-way `int8` dot product, which runs at **full speed** on `sm_61`!). *(Note: `sm_60` P100 and `sm_70` V100 are the exact opposite: fast FP16, no `dp4a`.)*
2. **Strict 4-byte alignment for 32-bit loads:** Many GGUF blocks (`Q4_0`=18 B, `Q5_0`=22 B, `Q8_0`=34 B, `Q6_K`=210 B) are only **2-byte aligned**. Casting them to `int*` crashes on NVIDIA! Use two 16-bit `__ldg` loads + shift-OR.
3. **48 KiB SMEM hard ceiling:** Never assume 64–99 KiB opt-in SMEM without a smaller tile fallback for `sm_61`.
4. **No `__nanosleep` (`sm_70+`), no `cp.async`/`mma.sync`/`redux.sync` (`sm_80+`), no DSMEM/PDL (`sm_90+`):** Guard spin-waits with plain volatile loops, `cp.async` with `float4` loads, and `redux.sync` with `__shfl_xor_sync`.
5. **PCIe PHB P2P trap:** On multi-GPU motherboards without a shared PCIe switch or NVLink (PHB/SYS topology), `cudaDeviceEnablePeerAccess` can silently drop data or stall ~98 ms/copy. Always probe topology and fall back to pinned mapped host RAM!

---

## Chapter 1 — Quantized Matmul, Bit-Packing & `dp4a` Tricks

### 1.1 The 3-Instruction FP4 (`E2M1`) → `int8×4` Unpack (`e2m1_i8x4`)
- **ELI5:** 4-bit FP4 (`E2M1`) only has 16 possible numbers (`±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`). Multiply them by 2 and they become **exact small integers** (`0, 1, 2, 3, 4, 6, 8, 12`). NVIDIA's `prmt.b32` instruction is a 1-cycle mini lookup table inside the worker's hands. Run it once for positive values, once for negative values, and subtract (`__vsub4`) → 4 signed `int8`s ready for `__dp4a` in **3 integer ops**, zero FP16 ALU, zero SMEM!
```cpp
__device__ __forceinline__ uint32_t e2m1_i8x4(uint32_t v) {
    uint32_t pos, neg;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(pos) : "r"(0x03020100u), "r"(0x0c080604u), "r"(v));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(neg) : "r"(0x03020100u), "r"(0x0c080604u), "r"(v ^ 0x8888u));
    return __vsub4(pos, neg); // values are 2*E2M1; divide final scale by 2.0f
}
```
- **Works on:** `sm_61`+ (full rate).

### 1.2 `w4a8` `__vsub4` + `__dp4a` & 1-Multiply Signed 4-Bit Sign-Extension
- **ELI5:** For unsigned 4-bit weights (`0..15` representing `-8..+7`), mask 4 nibbles and subtract 8 from all 4 bytes at once with `__vsub4(v & 0x0f0f0f0fu, 0x08080808u)`.
- For **already-signed** 4-bit nibbles (`-8..+7` stored in low 4 bits of each byte), sign-extend all 4 bytes into signed `int8` in **1 integer multiply**: `v | ((v & 0x08080808u) * 0x1Eu)` (because `0x08 * 0x1E = 0xF0`, filling bits 4..7 with `1`s whenever the sign bit is set, with zero carry between bytes!).
- **Works on:** `sm_61`+ (full rate).

### 1.3 Register-Only 16-Entry LUT via 3× `__byte_perm` (`IQ4_NL` / `IQ4_XS` / `MXFP4` / `S4_K`)
- **ELI5:** Non-linear 4-bit quants use a 16-entry lookup table. Putting that table in shared/constant memory causes bank conflicts and cache traffic. Instead, pack the 16 bytes into **4 registers** (`t[0..3]`). `__byte_perm(a, b, sel)` does an 8-entry lookup using bits `0..2` of each nibble. Do one lookup in the low half (`t[0], t[1]`), one in the high half (`t[2], t[3]`), and a third `__byte_perm` using bit 3 (`sel = 0x32103210u | ((q4 & 0x88888888u) >> 1)`) to pick low vs high!
- **Works on:** `sm_61`+ (zero memory/LUT traffic, zero branches).

### 1.4 1-Bit/2-Bit `PRMT` Expansion & Activation-Side 4×4 Byte Transpose
- **ELI5:**
  - **1-bit & 2-bit quants (`Q1_0`, `Q2_0`):** Don't shift and mask 16 times—feed 2-bit crumbs straight into `__byte_perm(0x020100FF, 0x020100FF, q)` to expand 8 weights in 4 `PRMT` ops.
  - **Activation-side transpose (`s2_expert_grouped.cu`):** In 2-bit packed formats where 4 consecutive elements are spread across 4 bit-planes, transposing every weight row is expensive. Instead, **leave the weights untouched** and do a tiny 4×4 byte transpose on the `Q8_0` activations **once per chunk** (8 `__byte_perm` ops), amortized across every output row!
- **Works on:** `sm_61`+.

### 1.5 SIMD Zero-Point & Sum Folding via Dummy `__dp4a` + Borrow-Free SWAR Subtract
- **ELI5:**
  - Need to add up 4 signed `int8` activation bytes? Run `__dp4a(0x01010101, u, sum)` — **4 additions in 1 instruction!**
  - Need to subtract a constant quant zero-point (`-4` for `Q3_K`, `-32` for `Q6_K`) from every weight before multiplying by activation `u`? Don't subtract it from the weights—just run `__dp4a(0xFCFCFCFC, u, acc)` (or `0xE0E0E0E0`)! Even better: for `Q4_0`, `Q8_1` already pre-stores `sum(u)` in `ds.y`, so subtract `8 * sum(u)` once per 32-element block.
  - Need to subtract `32` from 4 packed bytes without `__vsub4`? Use borrow-free SWAR: `((((x | 0x80808080u) - 0x20202020u) ^ 0x80808080u))` (setting bit 7 absorbs any borrow between bytes).
- **Works on:** `sm_61`+.

### 1.6 Branchless K-Quant Scale Unpack & Parity-Bit Sign Unpack (`IQ2`/`IQ3`)
- **ELI5:**
  - **`Q4_K` / `Q5_K` scales:** Packing 8 6-bit scales into 12 bytes normally has an `if (j < 4)` branch. Replace it with a bitmask `hi = -(j >= 2)` and `(low & ~hi) | (high & hi)` so warps never diverge and `nvcc` hoists scale unpacking out of batched loops.
  - **`IQ2`/`IQ3` parity signs:** 7 stored sign bits imply the 8th bit by even parity. Skip the 128-byte LUT and compute `s = v ^ ((__popc(v) & 1) << 7)` in 2 instructions. Then apply 4 sign bits to 4 unsigned magnitude bytes branchlessly via magic multiply (`b = ((n & 0xF) * 0x00204081u) & 0x01010101u; m = (b << 8) - b; signed = (mag ^ m) + b;`) or `__vcmpne4` + `__vsub4`.
- **Works on:** `sm_61`+.

### 1.7 Alignment-Aware Sub-Word Loads (`get_int_b2` / `i8_ld32`)
- **ELI5:** `Q4_0` (18 B), `Q8_0` (34 B), and `Q6_K` (210 B) blocks start on 2-byte boundaries. A 32-bit `int` load crashes with misaligned address on NVIDIA. Load two `uint16_t`s via `__ldg` and combine (`lo | (hi << 16)`)—safe and still half as many loads as byte loads!
- **Works on:** Required on `sm_61`+.

### 1.8 Zero-SMEM `__ldg` GEMVs, Sub-Warp Layouts (`WL = 8/16`), Packed `Q8_0` Planes & Unbranched K-Loops
- **ELI5:**
  - **Zero-SMEM `__ldg`:** For `y = W * x`, don't waste whiteboard (SMEM) and `__syncthreads()` staging `x`—read `x` via `__ldg(const float4*)` so L1 broadcasts it to all warps with higher occupancy.
  - **Sub-warp widths (`WL = 8` or `16`):** For narrow `K` (routers, gates, Gemma 4 PLE `K=256`), give 8 or 16 lanes per row instead of 32 so nobody sits idle, reducing with `__shfl_xor_sync(..., offset, WL)`.
  - **Packed `Q8_0` planes (`q8_sm60`):** Separating 34 B `Q8_0` into aligned `int8_t* qs` + `half* dpl` arrays unlocks 16-byte `__ldg` loads (nearly **2× bandwidth** on Pascal!).
  - **Interleaved multi-column `Q8_1` (`Q81Il`) + unbranched K-loop:** For `batch = 2..8`, interleave `Q8_1` columns so every load is a single `int4`, and split the K-loop into an unbranched full-blocks loop + tail so `ptxas` doesn't sink prefetched loads behind `if (k < K)` branches.
- **Works on:** `sm_61`+.

### 1.9 Pascal `sm_61` `dp4a` Prefill GEMMs, `0x4B400000` Fast I2F & Magic INT8→FP16
- **ELI5:**
  - **SMEM-staged `dp4a` tiles (`i8_expert.cuh`, `dense_dp4a_prefill`):** During prefill (`T >= 16`), don't decode quantized weights over and over for each token. Decode a tile of weights **once** into bank-padded SMEM (`s_W[128][20]`), keep FP32 scales in the 36 B `block_q8_1::ds` slot, combine pairs of scales with `__mul24`, and run `dp4a` at full Pascal speed!
  - **Fast `int32 → float32` (`0x4B400000` trick):** For signed `int32` in `[-2^22, +2^22)`, adding `0x4B400000` (bit-casting to `float`) and subtracting `12582912.0f` converts `int32 → float32` in **1 fast FADD** instead of slow `I2F`.
  - **Fast `int8 → FP16` (Volta+ only!):** `__byte_perm(x ^ 0x80808080u, 0x64646464u, 0x5140u)` + `__hsub2(..., 1152.0f)` builds two exact FP16s in 2 ops (use FP32 `0x4B400000` on `sm_61` instead!).
- **Works on:** `dp4a` tiles + `0x4B400000` are 100% `sm_61` native; `i8x2_to_h2` is `sm_70`+.

### 1.10 (`sm_80`+ Bonus) Unaligned 16B `cp.async.cg` Staging & 22-Bit Ozaki FP16 TC Split
- **ELI5:** On Ampere+, 210-byte `Q6_K` or odd-sized superblocks can still use 16-byte hardware `cp.async.cg` by aligning the source down (`addr & ~15`), copying into SMEM with an **odd 16-byte stride** (zero bank conflicts), and adding `addr & 15` back on SMEM read. For FP32-accurate Tensor Cores, split `x = hi_f16 + lo_f16` after exact power-of-two `frexpf`/`ldexpf` prescaling (`2^14`) so `lo_f16` never underflows to subnormals—giving ~22-bit accuracy at FP16 TC speed.

---

## Chapter 2 — Attention, FlashAttention & Sparse Selection

### 2.1 Dynamic-Range-Shifted Online Softmax + `SOFTMAX_FTZ` + `0/0` Mask Guard
- **ELI5:** Online softmax computes attention in 1 pass by rescaling a running sum as new maxes arrive. Three subtle bugs kill naive implementations:
  1. Adding `FATTN_KQ_MAX_OFFSET = 3 * ln(2)` to `KQ_max` shifts `exp(KQ - KQ_max)` down by 8× so FP16 accumulators (`sm_70`+) don't overflow on long contexts.
  2. Initializing `KQ_max = -FLT_MAX / 2` (NOT `-INFINITY`) prevents `-INF - (-INF) = NaN`, and flushing `diff < -20.0f` to `0.0f` skips useless `expf()` calls.
  3. Explicitly guarding `rowsum == 0.0f ? 0.0f : val / rowsum` prevents `NaN` on fully masked queries (e.g. sliding-window edges).
- **Works on:** `sm_61`+ (use FP32 accumulators on `sm_61`).

### 2.2 Pre-Folded Logit Softcapping (Gemma 2/3/4) & Zero-Cost Attention Sinks
- **ELI5:**
  - **Gemma softcapping (`cap * tanh(score / cap)`):** Never divide by `cap` inside the inner `O(N_kv)` loop! Multiply `Q` by `scale / cap` **once** when loading `Q`, so the inner loop is just `cap * tanhf(score)`.
  - **Attention sinks:** A learned per-head sink token has a zero Value vector—don't put it in the KV cache! After the KV loop finishes, **only Split 0 (`blockIdx.y == 0`)** folds `sink[head]` into `(KQ_max, KQ_sum, VKQ)` in 3 lines of math. Zero inner-loop cost!
- **Works on:** `sm_61`+.

### 2.3 On-the-Fly `Q8_1` Query Quant + Sub-Warp `dp4a` Quantized KV Decode
- **ELI5:** During decode, reading `K` and `V` from VRAM is the bottleneck. Quantize `Q` to `Q8_1` **inside the attention kernel prologue** (using warp shuffles + reusing the `KQ` SMEM buffer), keep `Q` in registers, and dot it directly against `Q4_0`/`Q8_0` `K` using `__dp4a`—folding `Q4_0`'s `-8` zero-point via `Q8_1.sum` (`ds.y`). Cuts KV memory bandwidth 2×–4× with zero FP32 K-dequant!
- **Works on:** `sm_61`+ (a superstar on Pascal!).

### 2.4 Fused GQA (Read KV Once) + Z-Shaped SMEM `KQ` + Loop-Hoisted KV Format
- **ELI5:** In GQA (Gemma 4, Qwen, Llama), 4–8 Query heads share the same K/V head. Put **all `NREP` Q heads in the same thread block** so K/V is read from VRAM **once** instead of 8×! Store the softmax `KQ` tile in a Z-shaped 3D SMEM layout (plus row padding) for conflict-free 128-bit reads/writes, and make KV format a **C++ template parameter** so `if (kv_fmt == Q4)` is never checked inside the inner loop.
- **Works on:** `sm_61`+.

### 2.5 Wave-Aware Split-K, Round-Robin Causal Split-K, Mask-Scan `KV_max` & 64-Slot Ballot Skip
- **ELI5:**
  - **Wave-aware Split-K:** During decode, 8 KV heads won't fill 14 SMs. Query `cudaOccupancyMaxActiveBlocksPerMultiprocessor` and pick `n_splits` so total blocks fill full SM waves (>= 95% efficiency).
  - **Round-robin Split-K (`mla_latent_attn.cu`):** For causal/windowed attention, don't give Split 0 the start and Split 3 the end (Split 3 will be empty for early tokens!). Deal 64-token chunks **round-robin** across splits so every split does equal work.
  - **Mask-scan `KV_max` & 64-slot ballot skip:** Run a tiny pre-pass to find where trailing `-inf` mask starts (`KV_max`), or have Warp 0 test 64 slots in parallel with `__ballot_sync` and jump 64 invisible slots at once.
- **Works on:** `sm_61`+.

### 2.6 Select-Free Two-Cell Butterfly Reduce-Scatter (`qsa_pattn` & `warp_sum8`)
- **ELI5:** Normally, summing 8 (or 12) independent scores across a 32-thread warp takes `8 × 5 = 40` shuffle instructions. Instead, **pre-permute** which heads each lane loads *once* at kernel start, then run a butterfly reduce-scatter where each lane only sends the half of its slots its partner needs: **`4 + 2 + 1 + 1 + 1 = 9` shuffles instead of 40** (4.4× fewer shuffles, bit-identical FP32 sums, zero conditional `hi ? a : b` selects!).
- Pair with **4-dim/thread software-pipelined V-fold** (`ps_value_d4_kernel`: `__syncthreads_or` detects unmasked tiles and issues 4 cells of `uint32_t` V-loads ahead into registers to hide scattered gather latency).
- **Works on:** `sm_61`+ (built specifically for SIMT/Pascal!).

### 2.7 Register-Resident 4-Pass Radix Top-K & Certified Two-Pass Interval Selection (`qsa_select.cu`)
- **ELI5:**
  - **Order-preserving float → `uint32_t` (`order_key`):** Flip sign bit for positives, flip all bits for negatives (`(b & 0x80000000u) ? ~b : (b | 0x80000000u)`). Now unsigned integer comparison/radix-sort/atomicMax equals exact IEEE-754 float order!
  - **4-pass register radix top-k:** Keep keys in registers across all 4 byte passes, histogram in SMEM, and use a **256-thread parallel descending warp-scan** across the 256 bins (no serial thread-0 loop!).
  - **Certified two-pass selection:** Run a fast low-precision pass, use IEEE-754 directed rounding (`__fsub_rd`, `__fadd_ru`) to compute exact `[lo, hi]` error intervals, and re-score **only** the tiny band of blocks straddling the top-K cutoff → bit-identical to full high-precision!
- **Works on:** `sm_61`+ (just avoid `__match_any_sync`, which is `sm_70`+).

### 2.8 (`sm_80`+ Bonus) 3-Limb INT8 Tensor-Core Attention & Per-Warp Single-Stage `cp.async`
- **ELI5:** Split FP32 queries into 3×8-bit limbs (signed hi, signed mid, unsigned lo) and run `s8×s8` + `u8×s8` INT8 Tensor Cores directly against INT8 KV (2× FP16 TC throughput, ~23-bit accuracy). Assign each warp its own 64-dim SMEM slice so `cp.async` only needs `__syncwarp()` (no `__syncthreads()`), shrinking SMEM from 45 KB to 25 KB.

---

## Chapter 3 — KV Cache Quantization, Rotation & Elastic Memory

### 3.1 Zero-SMEM Warp-Register FWHT-128/256 + Deterministic Q4_0 Signed-Scale Tie-Breaking
- **ELI5:** Outliers ruin 4-bit KV quantization. A **Fast Walsh-Hadamard Transform (FWHT)** spreads any giant outlier evenly across all 128 or 256 dimensions—and because it's orthogonal (`H^T H = I`), rotating both `Q` and `K` leaves `Q·K` **mathematically identical**!
  - Run FWHT-256 completely in warp registers (8 floats/lane: 5 `__shfl_xor_sync` stages + 3 local register butterfly stages, zero SMEM, zero `__syncthreads()`).
  - **Subtle Q4_0 bug fix:** When finding `amax` to compute the signed scale `d = mval / -8.0f`, tie-break deterministically (`a > amax || (a == amax && v > mval)`), otherwise `+x` and `-x` ties can give different lanes opposite signs and corrupt half the block!
- **Works on:** `sm_61`+.

### 3.2 3-Clip MSE-Optimal INT4 KV Quantizer in Warp Registers
- **ELI5:** Even after rotation, clipping a single mild outlier slightly improves 4-bit accuracy. Before packing nibbles, test **3 clip ratios** (`1.0, 0.85, 0.70` of `absmax`) right inside warp registers, sum squared error `(x - x_hat)²` via `__shfl_xor_sync`, and store whichever clip had the lowest MSE. Negligible cost (runs once per new token), free long-context quality boost.
- **Works on:** `sm_61`+.

### 3.3 SealKV: Dual-Domain Online Softmax + Lloyd-Max 2-Bit/4-Bit Gaussian KV (`q4_sealkv_bw.cu`)
- **ELI5:** After random-sign + FWHT-128 + subtracting a 16-token channel mean, KV residuals look like a clean bell curve (Gaussian)—so you can quantize them with optimal **Lloyd-Max** 2-bit or 4-bit centroids (4–8× compression!).
- **The magic attention trick:** Keep recent/sink tokens in FP16 (unrotated) and older tokens sealed (rotated). Rotate `Q` **once** per warp, keep **two** accumulators (`acc_unrotated` and `acc_rotated`) sharing the same online-softmax `(m, l)`, and unrotate `acc_rotated` **ONCE at the very end** (`warp_fwht128(acc_rotated)`). Zero per-token inverse FWHT!
- **Works on:** 100% `sm_61` native!

### 3.4 Phase-Aware CUDA VMM Prefill Reclamation + Elastic KV Pool Borrowing
- **ELI5:** Prefill needs huge scratchpads; decode needs KV cache and MoE expert cache.
  - Put prefill scratch (>8 MiB) in **CUDA Virtual Memory (`cuMemAddressReserve/Map`)**. Map proportionally to chunk size `T` (halving `T` automatically if tight—no OOM!), and **unmap to 0 bytes** at prefill→decode (`pf_unmap`) to hand physical VRAM straight to KV/expert pools.
  - **Elastic KV (`q4_kv_elastic.cu`):** Reserve virtual addresses for full max context at 0 physical cost; map 2 MiB chunks as context grows, borrowing chunks from the MoE expert pool without changing the KV base pointer (so CUDA Graphs stay valid!).
  - **Gotcha:** Always call `cuMemRelease` on any cached unmapped VMM chunks (`vmm_drain_cached`) *before* `cudaGraphInstantiate()`, or the CUDA runtime allocator thinks VRAM is full and OOMs!
- **Works on:** `sm_61`+ (CUDA 10.2+ driver API).

### 3.5 On-GPU Zero-Sync CLOCK Page Table & Host-Backed KV Patterns
- **ELI5:**
  - **100% on-GPU CLOCK cache (`kv_stream.cu`):** Deduplicate sorted page IDs, claim misses once via `atomicCAS(&pt[b], -1, -2)`, run a 1024-thread parallel CLOCK eviction scan in SMEM, and pull missed pages directly from pinned host RAM via `uint4` loads—zero CPU sync, CUDA-Graph safe!
  - **Host-backed KV (`qsa-host-store.cu`):** For 256K–512K+ contexts, add an **admission threshold** (don't evict hot GPU blocks on a 1-token miss), track modified rows with a **64-bit dirty bitmask** for coalesced D2H writeback, and keep KV **GPU-resident during prefill** before flushing to host at the decode handoff.
- **Works on:** `sm_61`+.

---

## Chapter 4 — Norms, RoPE, Softmax & Elementwise Fusions

### 4.1 Single-Pass Register-Cached `RMSNorm + Mul + Add` + `fastmodulo`
- **ELI5:** Naive RMSNorm reads `x` from VRAM twice (pass 1: sum of squares; pass 2: normalize). For `ncols <= 16384`, load `float4 xs[vpt]` **once** into registers, block-reduce sum-of-squares, then scale, multiply weight, add residual, and store `float4`—never re-reading `x`! Replace `%` (slow 32-bit integer divide on GPU) with precomputed magic multiply-shift `fastmodulo`.
- **Works on:** `sm_61`+.

### 4.2 4-Op Fused `RMSNorm + Mul + RoPE + KV-Cache Scatter` (Huge for Gemma 3/4!)
- **ELI5:** Models with QK-norm (Gemma 3/4, Qwen3) normally launch 4 tiny memory-bound kernels per layer: `RMSNorm → Mul(weight) → RoPE → Copy into KV cache`. Fuse all 4 into **1 kernel, 1 VRAM pass**!
- **Partial-RoPE bonus:** When only the first `n_dims` of `head_dim` are rotated (Gemma 4 global layers, Qwen3.5, DeepSeek), unrotated tail threads `return` immediately in-place without touching memory.
- **Works on:** `sm_61`+.

### 4.3 3-Tier Adaptive Softmax (Short / SMEM / Cooperative-Grid Huge Vocab)
- **ELI5:** One softmax kernel can't be fast for all sizes:
  1. **Tiny rows (`<= 8`):** 1 thread per row in registers—zero warp/block sync!
  2. **Medium rows:** Cache `x*scale + mask` in SMEM so `x` is read once, not 3×.
  3. **Huge single-row vocab (256K tokens):** Launch `nsm` persistent blocks via `cudaLaunchCooperativeKernel` + `grid.sync()`, holding `n_elem_per_thread` logits in registers across the max and sum barriers so the 1 MB vocab row is read from VRAM **only once** across all SMs!
- **Works on:** `sm_61`+ (on Linux).

### 4.4 Fused `Gate + Up + SwiGLU/GeGLU (+ Hadamard + Q8_1)` & One-Time `Q8_1` Reuse
- **ELI5:** Never quantize the same input vector `x` to `Q8_1` three times for `Q`, `K`, `V` (or twice for `Gate`, `Up`)—quantize `x` **once** into scratch! And compute `Gate` and `Up` side-by-side in the same thread, apply `SiLU(gate) * up` (or `GeLU(gate) * up` for Gemma 4), optional FWHT-128, and `Q8_1` quantize in registers—skipping 2–3 full VRAM round-trips per layer.
- **Works on:** `sm_61`+.

### 4.5 Heterogeneous-CTA Super-Kernels (`k_ink_post_qkv_fused`)
- **ELI5:** Have 4 tiny independent ops (e.g., Q-norm, K-conv+write, V-norm+write, R-clip) that each only need 8–24 blocks? Map `blockIdx.x` ranges `[0..23]`, `[24..31]`, `[32..39]`, `[40..63]` inside **one kernel launch**! Saves 3 launch overheads and lets all 4 run concurrently on the GPU.
- **Works on:** `sm_61`+.

---

## Chapter 5 — Linear Attention, Gated Delta Net (GDN) & Mamba-2 (SSM)

### 5.1 Transposed Sub-Warp Register-Resident State (Decode)
- **ELI5:** Recurrent states (`S` matrix per head) are tiny enough to live in registers. Store `S` **transposed** so each column is contiguous in VRAM, split a 32-thread warp into 4 sub-warps of 8 lanes (`cols_per_warp = 4`), load `S` into registers **once**, do the `S^T @ k` dot with an 8-lane shuffle (3 ops, zero `__syncthreads()`!), update `S = g*S + k*delta`, and **fuse the `S^T @ q` readout into the exact same register loop** before writing `S` back once!
- **Works on:** `sm_61`+.

### 5.2 Single-Warp 16-Way Split-CTA GDN Decode + Zero-Conflict SMEM Tree Checkpoints
- **ELI5:** On small batches, split each 128-col head across **16 single-warp CTAs** (16× more parallelism, zero `__syncthreads()`!). For speculative tree verification, checkpoint up to 6 branch-parent states in bank-conflict-free SMEM `s_save[6][32][32]` (24 KiB — fits 2 CTAs/SM even on Pascal!), and only commit the winning branch to global memory at the end.
- **Works on:** `sm_61`+.

### 5.3 Chunked WY / State Space Duality (SSD) Prefill + Token-Parity Double-Buffered Reduction
- **ELI5:** Running a recurrent layer token-by-token over a 16K prompt is painfully serial. Group tokens into **chunks of 64–256** so intra-chunk interactions become dense matrix multiplications (cuBLAS SGEMM on `sm_61`, Tensor Cores on `sm_80`+ with 3-pass split-FP16), keeping decayed Gram matrices `exp(c_t - c_s) <= 1` so they never overflow. Double-buffer the chunk reduction by token parity (`t & 1`) so Warp 0 solves token `t` while Warps 1..3 already stage token `t+1`.
- **Works on:** FP32 chunked GDN/SSD works on `sm_61`+ (keep chunk size `CH = 32` to stay under Pascal's 48 KiB SMEM); TC WY path is `sm_80`+.

### 5.4 Dual-Snapshot SWA Ring SSD Conversation Cache
- **ELI5:** Models with Sliding-Window Attention (SWA) overwrite old ring entries as generation continues, so rewinding to the prompt boundary normally forces a full re-prefill. Keep **two** tiny ring snapshots (live + prompt-end checkpoint `ckbuf_`) so prefix rewind is instant!
- **Works on:** All GPUs.

---

## Chapter 6 — MoE Routing, Caching, Verification & Persistent Megakernels

### 6.1 All-In-Register Single-Warp Router + Interval-Bracketed Bit-Exact FP64 Softmax
- **ELI5:**
  - **Single-warp router (`topk-moe.cu`):** Assign 1 warp per token, hold all `<= 576` expert logits in registers (zero SMEM!), sanitize `NaN` to `-FLT_MAX` (not `-INF`), run softmax/sigmoid + DeepSeek group top-k + iterative top-K argmax completely in registers!
  - **Bit-exact parallel FP64 softmax (`router_top10.cu`):** Need bit-identical routing to serial FP64 summation without 512 slow serial FP64 adds? Sum in parallel, bracket `[tot*(1 - 2^-40), tot*(1 + 2^-40)]`; if `(float)(1.0/lo) == (float)(1.0/hi)` (99.9% of rows), the FP32 reciprocal is **proven bit-identical**—only 0.1% boundary rows fall back to serial!
- **Works on:** `sm_61`+.

### 6.2 In-Kernel Sparse-ID MoE Compaction & Wave-1 Shared-Expert Folding
- **ELI5:**
  - **Sparse-ID compaction (`mmvq.cu`):** When half the `(expert, token)` routing slots are `-1` (CPU misses), Warp 0 compacts active slots in 3 cycles using `__ballot_sync` + `__popc(mask & ((1u << lane) - 1))` inside SMEM—zero CPU sync!
  - **Wave-1 shared-expert folding (`moe_sh9_q4.cuh`):** Piggyback the shared expert onto `blockIdx.y == 0` of the routed MoE launch (Wave 1, no tail straggler) with an **early `return`** so the compiler keeps register live ranges disjoint (`<= 64` regs, zero spills!). Saves ~200 kernel launches/token.
- **Works on:** `sm_61`+.

### 6.3 Deduplicated Balanced-Chunk Speculative Verification (`M = 1..4` Weight Reuse)
- **ELI5:** When verifying `T = 4..8` speculative tokens, multiple tokens often pick the same MoE expert. Build a 64-bit route bitmask per expert, group duplicate tokens with `__popcll`/`__ffsll` into balanced chunks (`3 + 2`, not `4 + 1`), and load each expert's weights **once** from VRAM to multiply against all `M` tokens in registers!
- **Works on:** `sm_61`+ (amortizes memory bandwidth without Tensor Cores).

### 6.4 Persistent Single-Launch MoE Megakernel (`q4_moe.cu::k_fused`)
- **ELI5:** Launch one persistent grid pulling jobs from `atomicAdd(&ctr[0], 1)`: all Gate/Up blocks first, then Down blocks. Each Down block spins on its expert's completion counter, reads Gate/Up outputs via **`__ldcg`** (bypassing L1 so it never reads stale cache lines!), runs SwiGLU + warp FWHT-128 in SMEM, and streams Down rows. Last block out resets the counters.
- **Works on:** `sm_61`+ (use plain volatile spin on `sm_61`, `__nanosleep(64)` on `sm_70`+).

### 6.5 MoE Cache & PCIe Streaming: `__stwt`, Capped LFU, DMA Coalescing & `slab_ptrs`
- **ELI5:**
  - **`__stwt` write-through 2-CTA fetch stream (`k_fetch`):** Stream missing experts from Host RAM with 2 blocks on a high-priority stream, 4-in-flight `uint4` loads, and `__stwt` stores so incoming weights bypass the 2 MB L2 hallway shelf and leave 12/14 SMs free for math!
  - **Capped decayed-LFU (`fminf(4.0f, cnt + 1.0f)`):** Prevents old-topic experts from piling up huge scores; stale experts evict in ~34 tokens instead of ~117!
  - **Contiguous-run DMA coalescing:** Sort cold expert IDs and merge adjacent runs (`12, 13, 14, 15`) into **one `cudaMemcpyAsync`**.
  - **Unified `slab_ptrs` table (`q4_tier.cu`):** Point hot experts to VRAM and cold experts to `cudaHostGetDevicePointer` pinned RAM in one uniform pointer array so kernels read both transparently with zero branching.
- **Works on:** `sm_61`+.

---

## Chapter 7 — Vocab Head, Sampling & Speculative Decoding

### 7.1 2-Stage GPU Greedy Argmax & Ballot-Guarded Half-Warp Bitonic Top-16 Epilogue
- **ELI5:**
  - Never copy 262,144 floats (1 MB) to the CPU to find `argmax`—reduce on GPU and copy **4 bytes**!
  - Even better (`mmq_few_topk16_update`): attach a **16-lane register top-16 tracker** directly to the end of your LM-head GEMV. Check `__ballot_sync(hw_mask, new_k > thresh)` on each tile: 99.9% of tiles fail the ballot (1-cycle skip!), 0.1% do a 16-lane register bitonic merge. **Skips writing 1 MB of logits to VRAM altogether!**
- **Works on:** `sm_61`+ (pure warp shuffles + `__ballot_sync`).

### 7.2 Exact 2-Stage 4-Bit Bit-Plane LM Head (Cauchy-Schwarz Screening) & Exact Top-128 Histogram
- **ELI5:** An LM head (262K × 2048) weighs 500–900 MB! Do you really need to read full-precision weights for all 262,000 words when 261,900 of them aren't even close to winning?
  - **Stage 1 (Exact Argmax, `vhead_bitplane.cu`):** Repack LM-head weights into a half-size 4-bit hi-nibble plane + rounded-**UP** residual L2 norms (`rho_sb`). Stream ONLY the 4-bit plane, compute exact mathematical upper bounds `approx + rho * ||x||` per 16-row tile, run a 1.5 µs exact dot on the best approximate row (`seed`) to tighten the lower bound, then run exact dots **only** on the handful of tiles whose upper bound beats the seed! Reduce via 64-bit order-preserving `atomicMax((ordered_u32(val) << 32) | (~row))`. **~2× less DRAM traffic, 100.000% mathematically exact!**
  - **Exact Top-128 for Sampling (`ink_head_screen.cuh`):** In Stage 1, build a 65536-bin histogram of the top 16 bits of `order_key(lower_bound)` to find the guaranteed 128th-place threshold `T`, then run exact dots only on rows with `upper_bound >= T` and bitonic-sort them!
- **Works on:** `sm_61`+ (just use `dp4a` instead of `m16n8k32` in Stage 1).

### 7.3 SMEM Penalty Bitmap & Support-Invariant Gumbel-Max Coupling (`sampler.cu`)
- **ELI5:**
  - **SMEM penalty bitmap:** Set 1 bit per token in history via `atomicOr` in SMEM (`vocab / 32` words) so repetition-penalty checks are `O(1)` instead of scanning the entire history window for every vocab word!
  - **Support-invariant Gumbel-Max (`gumbel_exp`):** Sample by picking `argmax(p_i / -log(hash(seed, step, token_id)))`. Because each token's random noise depends only on its own ID (not on sort order), drafter and target agree on shared tokens during speculative decoding even when their top-k candidate sets differ!
- **Works on:** `sm_61`+. *(Note: `sampler_greedy_cluster_kernel` DSMEM argmax is `sm_90`+ only.)*

### 7.4 On-GPU Zero-Sync Suffix-Index + Tree16 Builder & 1-Launch All-Layer State Commit
- **ELI5:** Keep 2-gram/3-gram suffix hash tables in VRAM (`q4_tree_bw.cu`), build a 16-node speculative tree completely on GPU (combining MTP/DFlash2 chains + runner-up forks + suffix grafts), preserve out-of-top-16 probability mass via a 16-way split-K tail sink (`tree_verify_kernels.cu`), and commit only the accepted branch across all layers in **1 tiny grid launch** (`ink_spec.cuh`). Zero CPU-GPU sync!
- **Works on:** `sm_61`+.

---

## Chapter 8 — Multi-GPU (No NVLink!), Hybrid CPU-GPU & CUDA Graphs

### 8.1 Graph-Safe Self-Incrementing Mapped-Memory Doorbell & Autonomous Peer GPUs
- **ELI5:** Polling `cudaEventQuery` from the CPU costs 10–22 µs per spin and breaks CUDA Graphs.
  - **Self-incrementing doorbell (`hybrid_doorbell.cu`):** Put a tiny struct in pinned mapped host RAM. Inside the CUDA Graph, the GPU increments `*(volatile uint32_t*)seq` **in-place** (never pass `seq + 1` as a kernel argument—CUDA Graphs freeze arguments as constants!), calls `__threadfence_system()`, and writes the ring counter. CPU workers (or Peer GPU 1) spin on it and reply in **<1 µs**!
  - **Uncached collect (`__ldcv`):** When the GPU reads results written by CPU or Peer GPU from mapped host memory, ALWAYS use **`__ldcv`** (load cache-volatile, bypassing L1) so it never reads stale L1 cache lines from the previous layer!
  - **Last-CTA-out completion flag:** For multi-block peer scatters, use `if (atomicAdd(done_cnt, 1) == gridDim.x - 1) { __threadfence_system(); *flag = seq; }` so the receiver only wakes when *every* block has finished writing.
- **Works on:** `sm_61`+ (remember: plain volatile spin on `sm_61`, no `__nanosleep`).

### 8.2 PCIe PHB/ACS P2P Poisoning Guard & Remote-Side Pre-Reduction
- **ELI5:**
  - **Never blindly call `cudaDeviceEnablePeerAccess`!** Walk `/sys/bus/pci/devices/<bdf>` ancestor bridges (and run a tiny bidirectional data+latency probe). If GPUs don't share a PCIe switch (PHB/SYS topology—like most dual-GPU workstations), skip P2P completely and use portable pinned mapped host RAM.
  - **Remote pre-reduction (`remote_expert_opt.cu`):** In multi-GPU MoE, don't ship `K=8` separate expert outputs back over PCIe—compute the router-weighted sum **on the peer GPU** and ship **1 single reduced vector** (up to 8×–10× less PCIe traffic!).
- **Works on:** `sm_61`+.

### 8.3 Dual-Path PCIe 2-GPU AllReduce Without NVLink (`allreduce.cu`)
- **ELI5:**
  - **Small tensors (`< 1 MB`, decode):** Launch 8 blocks that write `FP16`/`BF16` wire values to mapped pinned host RAM, `__threadfence_system()`, and have each block write a monotonic token to its own **64-byte cache-line-padded arrival slot** (no host atomics needed!). Round local values through the same wire type before summing so both GPUs stay **bit-for-bit identical** (prevents TP drift!).
  - **Large tensors (`>= 1 MB`, prefill):** Pipeline `cudaMemcpyAsync` in 512 KB–2 MB chunks on a dedicated copy stream so SMs stay free for compute.
- **Works on:** `sm_61`+ (on `sm_61`, use FP16 or FP32 wire + plain volatile spin instead of BF16 + `__nanosleep`).

### 8.4 Exact Non-VNNI AVX2 / AVX-512BW INT8 CPU Dot Product (For Xeon W-2123)
- **ELI5:** No `AVX-VNNI` on your CPU? Flip signs so `w` becomes unsigned `0..128` (`abs_epi8`), flip `q` where `w` was negative (`sign_epi8`), and run `maddubs_epi16(aw, sq)` + `madd_epi16(p16, 1)`. Guaranteed **never to overflow `int16`** (`2 * 128 * 127 = 32,512 < 32,767`)! Trivially widens to 64-byte AVX-512BW `_mm512_maddubs_epi16`.
- **Works on:** Any AVX2 / AVX-512BW CPU (including Skylake-X Xeon W-2123).

### 8.5 VRAM-Guarded LRU CUDA Graph Cache + OOM Retry
- **ELI5:** Every captured CUDA Graph shape eats hidden driver VRAM. Before `cudaGraphInstantiate`, check `cudaMemGetInfo`; if `free < MIN_FREE_MIB`, evict the oldest (LRU) graph. If instantiation still returns `cudaErrorMemoryAllocation`, sync, evict another graph, and retry! Also chunk huge graphs every ~512 nodes.
- **Works on:** `sm_61`+.

---

## Chapter 9 — Tricks to Skip & The "New Engine From Scratch" Golden Checklist

### Tricks Usually NOT Worth Carrying Into a Clean-Room Engine
1. **`sm_80`+-only `mul_mat_q_few` (`cp.async` + `mma.sync`) / FP16 TC Indexer:** Skip for `sm_61`; use `__dp4a` register-blocked tiles instead.
2. **Decompressing 4-bit KV into an F16 scratch buffer before Attention:** Wastes VRAM and hits `sm_61`'s 1/64 FP16 penalty—always use **fused quantized attention** (Chapter 2.3 / 3.3).
3. **Learned per-model CPU routing oracles (I2O2 ResMLP):** High training/maintenance burden, breaks KISS, needs VNNI to shine.
4. **O_DIRECT NVMe live KV paging:** Drops decode to ~4 tok/s if it thrashes; only for 512K+ exceeding RAM.
5. **CUB-dependent top-k:** Adds version lock and host fallback syncs; a 60-line warp-radix + bitonic kernel has zero dependencies.

### The 10-Point Day-1 Checklist (Building From Scratch)
1. **Zero-copy GGUF `mmap` from Day 1:** Keep quantized blocks intact; never upcast weights to FP16 in RAM/VRAM.
2. **Zero hardcoded shapes or GPU counts:** Read every dimension, `sm_count`, and `free_vram` at runtime.
3. **Guard all `half2` ALU behind `#if __CUDA_ARCH__ >= 700`:** Use FP32 + `__dp4a` + `prmt` + `__vsub4` on `sm_61`.
4. **Respect 2-byte GGUF alignment (`ld32_b2`)** and **48 KiB SMEM** on `sm_61`.
5. **Quantize `x` to `Q8_1` once** per norm; **fuse** `RMSNorm+Mul+RoPE+KV-write` and `Gate+Up+Act`.
6. **Fuse GQA attention** (read KV once for all `NREP` Q heads), pre-fold Gemma softcap into `Q`, use template-hoisted KV formats, and add 3-clip MSE Q4 KV (or SealKV) + warp FWHT.
7. **Never write 1 MB of vocab logits for greedy/top-k:** Use 2-stage GPU argmax, ballot-guarded top-16 LM-head epilogue, or 2-stage 4-bit Cauchy-Schwarz bit-plane screening.
8. **Protect L2 and PCIe:** `__stwt` + 2-CTA high-priority stream for H2D weight/expert streaming, contiguous DMA coalescing, capped LFU (`<= 4.0f`), remote-side MoE pre-reduction, and PHB P2P probing.
9. **Protect 8 GB VRAM:** VMM-backed prefill scratch unmapped at prefill→decode, `vmm_drain_cached` + VRAM-guarded LRU CUDA Graph cache, self-incrementing mapped-memory doorbells with `__ldcv`.
10. **Unit-test every kernel against a 10-line FP32 CPU reference** (max abs diff + cosine similarity) *before* wiring it into a full model!
