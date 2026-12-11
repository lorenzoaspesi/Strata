# CUDA & Inference Engine Optimizations — Explained Like You're Five

A practical, jargon-decoded handbook of the best GPU kernel, memory, and scheduling tricks extracted from **Betelgeuse** (`llama.cpp` + BasinKV + Inkling 2) and **Strata**. Designed as a carry-over blueprint when building a new inference engine from scratch—especially if you want it to fly on **both** older GPUs (like Pascal `sm_61` Quadro P4000s) and modern GPUs (`sm_80`+ Ampere/Ada/Blackwell).

---

## 0. The 60-Second Mental Model of a GPU (ELI5)

Before any trick makes sense, picture a GPU as a **giant factory**:

- **Threads & Warps (Teams of 32):** Workers never work alone. They are chained together in teams of **32 workers** called a **warp**. All 32 workers in a warp do the exact same step at the exact same time. If only 16 workers have work to do, the other 16 stand around doing nothing—you just wasted half your factory.
- **SMs (Factory Rooms):** A Quadro P4000 has **14 rooms** (SMs). Each room can hold several teams (warps) at once. If one team is waiting for parts from the warehouse, another team in the same room works while they wait. Having lots of teams fit in a room is called **occupancy**.
- **Registers (Each Worker's Hands):** Instant speed, tiny capacity.
- **Shared Memory / SMEM (The Room's Whiteboard):** Very fast, shared by a group of teams (a **block / CTA**), but limited in size. If each team hogs too much whiteboard space, fewer teams fit in the room.
- **L2 Cache (The Hallway Shelf — 2 MB on P4000):** Shared across the whole GPU. Fast, small. If you dump huge piles of junk onto the hallway shelf, you knock off the tools everyone actually needed!
- **VRAM (The Main Warehouse — 8 GB per P4000):** Big, much slower than registers. **LLM token generation (decode) is almost always waiting for parts to arrive from VRAM**, not waiting on math.
- **Host RAM + PCIe (The Truck Road Outside):** Huge (64 GB), but the road into the GPU is narrow (~10–12 GB/s on PCIe 3.0).
- **The Pascal (`sm_61`) Secret Rule:**
  - On Pascal GPUs (GTX 10-series, Quadro P4000), the **FP16 (`half2`) math unit runs at 1/64th speed**—it's basically decorative. Never do `half2` multiply-add math on `sm_61`.
  - Meanwhile, **FP32 (`float`)** and **4-way 8-bit integer dot product (`__dp4a`)** run at **full speed**! (`__dp4a` multiplies 4 pairs of 8-bit integers and adds them all into a 32-bit integer in **one single clock tick**.)

Keep that factory picture in your head—every optimization below is just a clever way to stop workers from waiting, stop hogging the whiteboard, or stop trashing the hallway shelf.

---

## Part 1 — CUDA Kernel & Memory Tricks to Carry Into a New Engine

### 1. The 3-Instruction FP4 → `int8×4` Unpack (`e2m1_i8x4`)

**ELI5:**
Imagine weights are stored in a super-tiny 4-bit code (`E2M1` FP4, which only has 16 possible numbers: `±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6`).
The normal way to read them is to look them up in a table on the whiteboard (shared memory), turn them into `half2` floats, and multiply. On Pascal (`sm_61`), `half2` math is 64× slower—so your workers crawl.

Instead, notice that if you multiply every E2M1 value by 2, they become **exact small whole numbers**: `0, 1, 2, 3, 4, 6, 8, 12` (and their negatives)!
NVIDIA GPUs have a built-in byte-shuffling instruction (`prmt.b32`) that acts like a **1-cycle 16-entry mini lookup table inside the worker's own hands**. You run it twice (once for positive numbers, once for negative numbers) and subtract the two results (`__vsub4`). In **3 integer instructions**, 4 tiny FP4 weights become 4 signed `int8` numbers ready for `__dp4a`!

**Copy-paste pattern** (from Betelgeuse `ink2_native_lowbit.cuh`):
```cpp
// Input `v`: 4 packed E2M1 nibbles in the low 16 bits.
// Output: 4 packed signed int8 values equal to (2 * E2M1), ready for __dp4a!
__device__ __forceinline__ uint32_t e2m1_i8x4(uint32_t v) {
    uint32_t pos, neg;
    // LUT bytes: 0, 1, 2, 3 (in 0x03020100) and 4, 6, 8, 12 (in 0x0c080604).
    // Bit 3 of each nibble is the sign bit; prmt treats bit 3=1 as sign-extension of positive byte = 0!
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(pos) : "r"(0x03020100u), "r"(0x0c080604u), "r"(v));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(neg) : "r"(0x03020100u), "r"(0x0c080604u), "r"(v ^ 0x8888u));
    return __vsub4(pos, neg);
}
```
- **Why carry this over:** Full-rate FP4/NVFP4 on **every** CUDA GPU from Pascal `sm_61` all the way to Blackwell, zero shared memory, zero FP16 ALU. (Remember to divide the final scale by `2.0f` because the values are `×2`.)

---

### 2. `w4a8` INT4-Weight × INT8-Activation `__dp4a` GEMV + Warp-Shuffle Packing

**ELI5:**
For normal 4-bit integer weights (values `0..15` representing `-8..+7`), you don't want to convert each weight to `float` one by one.
Instead:
1. Mask out 4 nibbles at once (`v & 0x0f0f0f0fu`).
2. Subtract `8` from all 4 bytes at once in one integer instruction: `__vsub4(nibbles, 0x08080808u)`.
3. Feed them straight into `__dp4a(w_i8x4, act_i8x4, acc)`.

And when you need to **pack** newly quantized 4-bit numbers back into bytes (e.g., for KV cache or draft activations), don't write them to shared memory and read them back—just have neighbor workers hand each other their 4-bit nibble directly across registers using `__shfl_xor_sync`!

**Copy-paste pattern:**
```cpp
// Unpack 4 low nibbles (stored as unsigned 0..15 -> signed -8..+7) and dot with 4 int8 activations:
uint32_t w_lo = __vsub4(packed & 0x0f0f0f0fu, 0x08080808u);
uint32_t w_hi = __vsub4((packed >> 4) & 0x0f0f0f0fu, 0x08080808u);
acc = __dp4a(w_lo, a_lo, acc);
acc = __dp4a(w_hi, a_hi, acc);
```
- **Why carry this over:** This is the bread-and-butter inner loop of fast `sm_61` quantized linear layers (`Q4_0`, `Q4_K`, `IQ4`, draft models, Gemma 4 weights).

---

### 3. Write-Through Streaming Stores (`__stwt`) + 2-CTA High-Priority Fetch Stream

**ELI5:**
When your model is too big for VRAM (like a 35B MoE or 31B Dense model on 8 GB cards), you have to stream missing layers/experts from Host RAM over PCIe into VRAM.
Normally, when a GPU kernel copies bytes from RAM into VRAM (`dst[i] = src[i]`), the GPU puts those newly written bytes onto the **hallway shelf (L2 cache)**—knocking off the activations and KV cache that your math kernels are actively using right now!
Even worse, if the copy kernel uses lots of blocks, it steals factory rooms (SMs) from the math kernels running at the same time.

**The Trick:**
1. Launch the copy kernel on a **high-priority CUDA stream** (`cudaDeviceGetStreamPriorityRange`) with only **2 blocks (CTAs)**—enough to saturate PCIe 3.0 (~12 GB/s), while leaving 12 of your 14 SMs free for math!
2. Issue **4 `uint4` (16-byte) loads in flight** per loop step to hide PCIe latency.
3. Write to VRAM using **`__stwt(dst + i, val)`** ("store write-through"), which tells the GPU: *"Drop this straight into the VRAM warehouse—do NOT clutter the L2 hallway shelf!"*

**Copy-paste pattern** (from Betelgeuse `ink2_engine.cu:2702`):
```cpp
__global__ void k_fetch_streaming(const uint4* __restrict__ src,
                                  uint4* __restrict__ dst, size_t n_vec4) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n_vec4; i += 4 * stride) {
        const uint4 a = src[i], b = src[i + stride];
        const uint4 c = src[i + 2 * stride], d = src[i + 3 * stride];
        __stwt(dst + i, a);
        __stwt(dst + i + stride, b);
        __stwt(dst + i + 2 * stride, c);
        __stwt(dst + i + 3 * stride, d);
    }
    for (; i < n_vec4; i += stride) __stwt(dst + i, src[i]);
}
```
- **Why carry this over:** Works natively on `sm_61` (`st.global.wt.v4.u32`). Essential for any MoE expert cache or double-buffered layer streamer (like Gemma 4 26B/31B on 2× P4000).

---

### 4. Zero-Shared-Memory `__ldg` GEMVs + Sub-Warp Layouts (`WL = 8` or `16`)

**ELI5:**
In a matrix-vector multiply (`y = W * x`), every row of `W` is multiplied by the same input vector `x`.
Beginners usually copy `x` onto the room's whiteboard (shared memory) first. That adds a `__syncthreads()` stop sign, burns whiteboard space, and reduces how many teams fit in each room.
Instead:
1. **Read `x` directly via `__ldg(const float4*)` (read-only texture/L1 cache).** Since all teams read the exact same tiny `x` vector, L1 broadcasts it to everyone at near-whiteboard speed with **zero shared memory and zero syncs**.
2. **Match team width (`WL`) to the row width `K`:** If a projection is narrow (like a router, gate, or Gemma 4's `K=256` PLE projection), giving 32 workers to one row leaves half of them idle or doing tiny loads. Split the 32-worker warp into **2 sub-warps of 16** (`WL=16`) or **4 sub-warps of 8** (`WL=8`) and reduce only across `WL` lanes with `__shfl_xor_sync(..., offset, WL)`.

- **Why carry this over:** On a 14-SM P4000, higher occupancy from zero-SMEM kernels directly improves latency hiding, and `WL=8/16` prevents 50–75% warp waste on small/non-multiple-of-32 dimensions.

---

### 5. Ballot-Guarded Half-Warp Bitonic Top-16 LM-Head Epilogue

**ELI5:**
At the end of every token, the LM Head multiplies your hidden vector by a **huge vocabulary** (248,000 words for Qwen4; **262,144 words** for Gemma 4).
Normally:
1. Kernel 1 computes 262,144 floats and writes **1 MB** of logits out to VRAM.
2. Kernel 2 reads that **1 MB** back from VRAM just to find the top few tokens (greedy or top-k).

**The Trick:**
Don't write the 1 MB of logits to VRAM at all!
Keep a running **Top-16 list inside 16 workers' registers** (each worker holds 1 `(logit, token_id)` packed into a `uint64_t` where the float is bit-flipped so unsigned integer comparison equals float comparison).
As each tile of 16 new logits finishes, check if *anyone* in the 16 workers beat the current 16th-best score using a single `__ballot_sync` vote:
- **99.9% of the time, nobody beats it → skip sorting completely!** (Cost: 1 clock cycle.)
- **0.1% of the time, someone beats it → do a tiny 16-lane register-only bitonic merge** (`__shfl_xor_sync` width 16).
At the end, each block writes just 16 candidates instead of 262,144!

**Copy-paste pattern** (from Betelgeuse `mmq-few.cu:1577`):
```cpp
// best_k: this lane's element of the descending top-16 (lane 15 holds the 16th-best threshold).
// new_k:  newly computed (ordered_float << 32 | token_id) for this lane.
__device__ __forceinline__ void topk16_update(uint64_t& best_k, uint64_t new_k,
                                              int lane16, uint32_t hw_mask) {
    // Broadcast the 16th-best value (threshold) to all 16 lanes
    uint32_t th_lo = __shfl_sync(hw_mask, (uint32_t)best_k, 15, 16);
    uint32_t th_hi = __shfl_sync(hw_mask, (uint32_t)(best_k >> 32), 15, 16);
    uint64_t thresh = (uint64_t(th_hi) << 32) | th_lo;

    // Fast path: if NO lane beat the 16th-best score, do nothing!
    if (__ballot_sync(hw_mask, new_k > thresh) & hw_mask) {
        // Sort new_k ascending in 16 lanes, take max(best_k, new_asc), bitonic-merge descending.
        uint64_t new_asc = bitonic_sort_16_asc(new_k, lane16, hw_mask);
        uint64_t merged  = (best_k >= new_asc) ? best_k : new_asc;
        best_k = bitonic_merge_16_desc(merged, lane16, hw_mask);
    }
}
```
- **Why carry this over:** 100% `sm_61`-compatible (pure warp shuffles + `__ballot_sync`). Huge win for Gemma 4's 262K vocab. (If a user requests `top_k > 16` or full `logprobs`, simply fall back to writing logits.)

---

### 6. Phase-Aware CUDA VMM Prefill Reclamation + Physical Chunk Cache

**ELI5:**
Processing a long prompt (**prefill**) needs huge temporary scratchpads (hundreds of MB to >1 GB) because it runs 512–4096 tokens at once.
Generating one token at a time (**decode**) needs almost zero scratchpad—but it desperately wants every spare MB of VRAM for **KV cache** and **cached MoE experts**.
If you allocate prefill scratch with normal `cudaMalloc`, that VRAM sits wasted during decode (or you have to `cudaFree`/`cudaMalloc` and fragment VRAM).

**The Trick (CUDA Virtual Memory Management — `cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`):**
1. Reserve a virtual address range for prefill scratch at startup (costs 0 real VRAM).
2. At prefill start (`pf_map`), map only enough physical VRAM chunks for the current chunk size `T`. If VRAM is tight (`pf_fit`), automatically halve `T` (e.g. `2048 → 1024 → 512 → 256`) until it fits—no OOM crash!
3. At the **prefill → decode boundary (`pf_unmap`)**, unmap prefill scratch to **0 bytes** and hand those physical VRAM chunks straight to the MoE expert cache or KV cache!
4. **Gotcha fix (`vmm_drain_cached`):** If you keep unmapped VMM chunks in a fast reuse pool, **explicitly release (`cuMemRelease`) them before calling `cudaGraphInstantiate()`**—otherwise CUDA's internal graph allocator sees 0 free VRAM and crashes with OOM even though your pool is sitting idle.

- **Why carry this over:** Supported on `sm_61` (CUDA 10.2+ driver API). On 8 GB cards, reclaiming 400–800 MB of prefill scratch after prefill means extra MoE experts or layers fit in VRAM during decode.

---

### 7. VRAM-Guarded LRU CUDA Graph Cache with OOM Retry

**ELI5:**
CUDA Graphs replay a whole layer stack with 1 CPU call instead of 300 tiny kernel launches (huge decode speedup).
The catch: each unique execution shape (different batch sizes, different speculative verify widths `T = 1..8`, different KV lengths) needs its own instantiated graph, and **each graph eats a few MB of hidden driver VRAM**. On an 8 GB GPU, caching too many graphs silently triggers `cudaErrorMemoryAllocation`.

**The Trick:**
Wrap `cudaGraphInstantiate` in a small guard:
1. Before instantiating a new graph, check `cudaMemGetInfo`. While `free_vram < MIN_FREE_MIB` (e.g. 96–256 MiB) or `cached_graphs >= MAX_CACHED`, evict the **Least Recently Used (LRU)** graph.
2. If `cudaGraphInstantiate` *still* returns `cudaErrorMemoryAllocation`, call `cudaStreamSynchronize`, evict the oldest graph, and retry once.
3. Also, don't capture 10,000 nodes in one giant graph—chunking capture (e.g. per-layer or every ~512 nodes) keeps driver memory small.

- **Why carry this over:** ~40 lines of C++, works on every GPU, prevents mysterious OOM crashes on 8 GB cards.

---

### 8. In-Kernel Sparse-ID MoE Compaction (`__ballot_sync` + `__popc`)

**ELI5:**
In an MoE model with partial GPU residency (some experts live on GPU, some on CPU), you might have a routing table of 8 experts × 4 tokens = 32 slots, where half the slots are marked `-1` ("not on this GPU, skip it!").
Normally you'd either:
- Launch a kernel that wastes half its blocks doing nothing on `-1` entries, OR
- Copy the routing table back to the CPU, compact it, and copy it back to the GPU (slow sync!).

**The Trick:**
Inside the GPU kernel itself, have Warp 0 read the active flags, use **`__ballot_sync`** to get a 32-bit bitmask of valid (`id >= 0`) entries, and use **`__popc(mask & ((1u << lane) - 1))`** to assign each valid entry its exact compacted index in shared memory in **3 clock cycles**—then all warps process only the compacted list!

```cpp
// Compact up to 32 active slots in 3 instructions with zero CPU sync:
bool active = (lane < total_slots) && (expert_ids[lane] >= 0);
uint32_t mask = __ballot_sync(0xffffffffu, active);
if (active) {
    int dst_idx = __popc(mask & ((1u << lane) - 1u));
    s_active_slot[dst_idx] = lane;
    s_active_id[dst_idx]   = expert_ids[lane];
}
int n_active = __popc(mask);
```
- **Why carry this over:** 100% `sm_61`, zero host sync, super clean for hybrid CPU/GPU MoE (like Gemma 4 26B-A4B).

---

### 9. Deduplicated Balanced-Chunk Speculative Expert Verification (`M = 1..4` Weight Reuse)

**ELI5:**
During speculative decoding, you verify `T = 4..8` draft tokens at the same time.
In an MoE model, Token 1, Token 3, and Token 4 often pick the **exact same expert**.
If you run each token separately, you load that expert's weights from VRAM **3 separate times**—throwing away 3× memory bandwidth!

**The Trick:**
1. Build a 64-bit bitmask per expert of which `(token, topk_slot)` pairs chose it (since `T * TOPK <= 64`).
2. Use `__popcll` (count bits) and `__ffsll` (find next set bit) to group those tokens together into a `VerifyExpertJob` of size `M ∈ {1, 2, 3, 4}`.
3. If an expert is chosen by 5 tokens, split it into **balanced chunks** (`3 + 2`, not `4 + 1`) so you don't create a slow straggler block.
4. Load each weight block **once** from VRAM and multiply it against all `M` activation vectors sitting in registers!

- **Why carry this over:** Turns memory-bound decode GEMV into compute-amortized multi-vector GEMV **without needing Tensor Cores**—huge win on `sm_61` whenever you add speculative/MTP decoding.

---

### 10. 3-Clip MSE-Optimal INT4 KV Quantization in Warp Registers

**ELI5:**
When squeezing a KV cache vector into 4-bit integers (`-8..+7`), the naive way sets the scale to `max(|x|) / 7`.
Problem: if **one single outlier** in a 32-element group is huge (say `10.0`) while the other 31 numbers are tiny (`0.5`), the naive scale squashes all 31 normal numbers into `0`—destroying attention accuracy!

**The Trick:**
Before writing the quantized 4-bit KV values to VRAM, have the warp test **3 candidate clips** right inside registers: `clip ∈ {1.0, 0.85, 0.70}` of `absmax`.
For each clip, quantize → dequantize → compute squared error `(x - x_hat)²` → sum across the warp with `__shfl_xor_sync`. Pick whichever clip had the **lowest total squared error (MSE)** and store that one!

- **Why carry this over:** Pure FP32 + warp shuffles (full-rate on `sm_61`). You only pay this tiny cost *once* when writing a new token to KV cache (negligible time), and you get noticeably better long-context recall at 4-bit KV!

---

### 11. Fused GQA Decode Attention + Loop-Hoisted KV Format

**ELI5:**
In Grouped-Query Attention (GQA), multiple Query heads (e.g., 4 or 8 Q heads) share the **exact same K and V heads**.
If you launch 1 thread block per Q head, you read the entire K and V cache from VRAM **4× to 8× redundantly**!
Instead, assign **one block to all Q heads sharing a KV head** so each K/V token is loaded from VRAM **once** and dotted against all `NREP` Q heads in registers.
Also: **hoist KV format checks (`if (kv_type == Q4)`) OUTSIDE the token loop** (via C++ template parameters `template <KvFmt FMT>`). Checking an `if` inside the inner loop adds branch/predication overhead on every single KV token.

- **Why carry this over:** Mandatory for any modern LLM (Qwen, Gemma 4, Llama). Cuts attention memory traffic by `NREP`× (up to 8×).

---

### 12. Fused Gate+Up SwiGLU & One-Time Q8_1 Activation Quantization

**ELI5:**
Two simple "don't do the same work twice" rules:
1. **Quantize activations (`FP32 → Q8_1`) ONCE, reuse many times:** In every layer, `Q`, `K`, and `V` all multiply the *exact same* normalized input vector `x`. Similarly, `Gate` and `Up` multiply the *exact same* post-attention vector. Quantize `x` to `Q8_1` once into a scratch buffer and pass that quantized buffer to all of them.
2. **Fuse `Gate` + `Up` + `SiLU/GeGLU` into one kernel:** Don't write `gate` to VRAM, write `up` to VRAM, launch a third kernel to read both and compute `silu(gate) * up`, and write it back. Compute `gate` and `up` side-by-side in the same thread, apply `silu(gate) * up` (or `gelu(gate) * up` for Gemma 4) right in registers, and write the single activated result once!

- **Why carry this over:** Eliminates 2–3 full VRAM round-trips and 3–4 kernel launches per layer.

---

## Part 2 — Host, PCIe, RAM & CPU Tricks

### 13. Capped Decayed-LFU Expert Cache (`cnt = min(4.0, cnt + 1.0)`)

**ELI5:**
When caching MoE experts in VRAM, you track how "popular" each expert is (`cnt += 1` when used, `cnt *= 0.96` every token).
Bug with uncapped counts: if you spend 500 tokens talking about Python, Python experts build up a score of `25.0`. Then you switch to writing Italian prose—it takes **~117 tokens** for the stale Python experts to decay below `1.0` and get evicted!
**The 1-line fix:** Cap the score at `4.0f` (`cnt = fminf(4.0f, cnt + 1.0f)`). Now stale experts decay away in **~34 tokens**, adapting 3.5× faster to topic changes!

---

### 14. Contiguous-Run DMA Coalescing

**ELI5:**
During prefill, if you need to copy cold experts #12, #13, #14, #15 from Host RAM to VRAM, calling `cudaMemcpyAsync` **4 separate times** pays 4× PCIe/driver submission overhead.
Sort the requested expert IDs, detect adjacent runs (`12..15`), and merge them into **one single `cudaMemcpyAsync`** of `4 * expert_bytes`!

---

### 15. Host-Backed KV Store Patterns (Only Needed When KV Exceeds VRAM)

If you ever support 256K–512K context where KV cache won't fit in VRAM, steal these 4 sub-tricks from Betelgeuse's `qsa-host-store.cu`:
1. **GPU Hot Block Cache + Admission Threshold:** Don't evict a hot GPU KV block just because a cold block was touched by 1 single token—require `admit_rows` touches before promoting it.
2. **64-bit Dirty-Row Bitmask Writeback:** Track which rows inside a 64-token KV block were modified with a single `uint64_t`. On flush to Host RAM, coalesce contiguous dirty bits into one DMA transfer.
3. **Inverted Residency During Prefill:** Keep KV GPU-resident while prefilling (fast!), don't even allocate host KV RAM until prefill finishes, then flush layer-by-layer to RAM at the prefill→decode handoff so decode gets the VRAM back.
4. **Zero-Sync GPU Bitmap Union:** If doing sparse attention, build the union of selected KV blocks on GPU using `atomicOr` + `__popc` + prefix scan—never sync to the CPU mid-layer.

---

### 16. Exact Non-VNNI AVX2 / AVX-512BW INT8 Dot Product (For Xeon W-2123 CPU Fallback)

**ELI5:**
Newer CPUs have `AVX-VNNI` (`vpdpbusd`) for fast 8-bit integer dot products. Your Xeon W-2123 (Skylake-X) has AVX-512F/BW/VL, **not** VNNI.
How do you multiply two signed `int8` arrays (`w` and `q`) on a non-VNNI CPU without converting to slow `int16` first?
Use the classic sign-flip trick:
1. Take the absolute value of `w`: `abs_w = abs(w)` (now unsigned `0..128`).
2. Flip the sign of `q` wherever `w` was negative: `signed_q = sign(q, w)`.
3. Multiply-add adjacent pairs with `maddubs_epi16(abs_w, signed_q)` — **guaranteed never to overflow `int16`** because `2 * 128 * 127 = 32,512 < 32,767`!
4. Sum pairs to `int32` with `madd_epi16(prod16, ones16)`.

**Copy-paste pattern (AVX2; trivially widenable to 64-byte AVX-512BW `_mm512_maddubs_epi16`):**
```cpp
// Exact dot product of 32 signed int8 weights (w) and 32 signed int8 activations (q), NO VNNI needed:
__m256i aw   = _mm256_abs_epi8(w);           // unsigned 0..128
__m256i sq   = _mm256_sign_epi8(q, w);       // flip sign of q where w < 0
__m256i p16  = _mm256_maddubs_epi16(aw, sq); // 16 x int16, never overflows!
__m256i p32  = _mm256_madd_epi16(p16, _mm256_set1_epi16(1)); // 8 x int32
acc = _mm256_add_epi32(acc, p32);
```
- **Why carry this over:** Exact, bit-identical INT8 CPU math on your Xeon W-2123 for any CPU-offloaded MoE experts or dense overflow layers.

---

### 17. Decode-Phase-Only Pinned Host Arenas + Graph Rebuild on KV Shrink

**ELI5:**
Pinning (`cudaHostRegister` / `cudaHostAlloc`) gigabytes of host RAM makes PCIe transfers 2–3× faster, but locks that RAM so Linux can't swap or page-cache it.
- If you have tight RAM (16 GB), pin only during decode and unpin during prefill.
- If you have plenty of RAM (64 GB on your Proxmox host), pinning at startup is simpler and avoids transition pauses—just remember that **whenever elastic KV grows and shrinks an expert cache pool, you must update the pointer tables AND recapture the CUDA graph** (`gpu_fetch_rebuild`), otherwise the old graph reads evicted slots and crashes.

---

### 18. 2-Stage GPU Greedy Argmax

**ELI5:**
Never `cudaMemcpy` a 262,144-float logit array (1 MB) back to the CPU just to call `std::max_element`!
Run a tiny 2-stage GPU reduction (`argmax_partial` → `argmax_final`) and transfer **4 bytes** (one `int32_t` token ID) over PCIe. (Or use Trick #5's fused top-16 LM-head epilogue to skip writing logits completely!)

---

## Part 3 — Tricks From Betelgeuse You Should SKIP (For Now)

Not every optimization is worth the complexity or works on `sm_61`:

1. **`mul_mat_q_few` (`cp.async` + `mma.sync` int8/FP4 Tensor Cores):** Requires `sm_80`+ (Ampere). Won't compile/run on Pascal `sm_61`. For `sm_61` multi-token batches (`T = 2..32`), use `__dp4a` register-blocked tiles instead (Trick #9).
2. **Tensor-Core FP16 Indexer (`lightning_indexer_compact_tc`):** Requires `sm_70`+ Tensor Cores. Slow on `sm_61`.
3. **NVFP4 KV → F16 Tile Materialization:** Dequantizing 4-bit KV into a full F16 scratch buffer before FlashAttention wastes VRAM and hits `sm_61`'s slow FP16 path. **Fused quantized attention** (dequantizing Q4/Q8 KV directly in registers into FP32 accumulators) is faster and uses less memory.
4. **Learned CPU Routing Oracle (I2O2 ResMLP):** Requires training and shipping custom per-model neural networks to predict which MoE experts will fire next. High maintenance, breaks KISS, and is 2–3× slower without AVX-VNNI. Only consider after your engine is already PCIe-bound and rock-solid.
5. **O_DIRECT NVMe KV Paging:** Only matters at 512K+ context when KV overflows 64 GB RAM; thrashing drops decode to ~4 tok/s.
6. **CUB-Based Threshold Top-K (`qsa_thresh_topk`):** Needs a host-side fallback flag check and drags in CUB version dependencies. A self-contained warp-radix + bitonic top-k kernel (like Strata's `qsa_select.cu`) has zero host syncs and zero external dependencies.

---

## Part 4 — "Building a New Engine From Scratch" Golden Checklist

When you sit down to write the first line of a brand-new CUDA inference engine (e.g., for Gemma 4 or any future architecture):

1. **Zero-copy GGUF first:** `mmap` weights directly, keep quantization blocks intact, never allocate unnecessary FP16 weight copies.
2. **Never use `half2` math on `sm_61`:** Guard all `half2` ALU behind `#if __CUDA_ARCH__ >= 700` (or `>= 750`). Use FP32 + `__dp4a` + `prmt.b32` + `__vsub4` everywhere on `sm_61`.
3. **No hardcoded dimensions or GPU counts:** Read `n_layers`, `n_heads`, `n_kv_heads`, `head_dim`, `vocab_size`, `sm_count`, and `free_vram` at runtime.
4. **Quantize activations once, fuse everything adjacent:** `RMSNorm → Q8_1` once before Q/K/V; fused `Gate+Up+Act`; fused `GQA` reading KV once per KV-head; fused `LM-Head + Top-16` epilogue (or 2-stage GPU argmax).
5. **Respect L2 and PCIe:** Use `__stwt` + 2-CTA high-priority stream for H2D weight/expert streaming; coalesce contiguous DMA runs; cap LFU eviction counts (`<= 4.0f`).
6. **Respect 8 GB VRAM cards:** Put prefill scratch in CUDA VMM and unmap it at prefill→decode; wrap `cudaGraphInstantiate` with an LRU + free-VRAM guard and drain VMM caches first.
7. **Always build a CPU/FP32 reference test per kernel:** Before optimizing any kernel, verify its output against a 10-line FP32 reference (max abs diff & cosine similarity). Never debug a broken kernel inside a full 60-layer model!
