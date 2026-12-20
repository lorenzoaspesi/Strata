# Qwen4-35B-A3B Pascal (`sm_61`) Benchmarks — <4 GB VRAM 256K–1M & 2× Quadro P4000 `UD-Q8_K_XL`

- **Date:** 2026-12-07
- **Engine:** Strata fork (`q4_lite` geometry, `sm_61` CUDA 12.9.1, rebased on upstream `0.1.75.2`)
- **Commits:**
  - `82d4774b9` — `NativeDense` 32 MiB `SlabPool`, skip unused RoPE table, host-mapped `idx_pooled`, right-sized prefill (`GEMM_SCRATCH`, `GEMM_WS`, `sel_batch`, `cell_scores`)
  - `76d2d184f` — VRAM-gated `--lookup-max-t` cap (`<= 4.5 GiB`), auto `STRATA_KV_STAGE=0` on borrow overflow, `NativeHead::to_host()` rescue
  - per-stage disjoint `STRATA_ADAPT_FETCH=2` + `res_patch` for `--batch` + `--layer-split`

---

## 1. Sub-4 GB VRAM Emulation (`UD-IQ4_XS`, 1× GTX 1070 8 GB + `--vram-reserve-mib 4480`)

Flags: `--kv q4_0 --kv-resident 1024 --prefill 512 --spec 2 --vram-reserve-mib 4480 --vram-elastic`

### Before vs After (64K vs 256K Context)

| Metric | Before (`65,536` ctx) | After (`262,144` ctx — 4×!) |
|---|---:|---:|
| **Idle VRAM (`nvidia-smi`)** | `3,822 MiB` | **`3,500 MiB`** (`3.42 GiB`) |
| **Peak VRAM under 258K prompt** | N/A | **`3,612 MiB`** (`3.53 GiB`, **484 MiB under 4 GB**) |
| **GPU Expert Cache** | `406 slots` (`0.64 GiB`) | **`481 slots`** (`0.76 GiB`) |
| **Verifier Arena** | `76.7 MiB` (windows `1,2,3,4,12`) | **`43.7 MiB`** (windows `1,2,3,4`) |
| **Short Decode (256t)** | `32.2 tok/s` | **`34.9 tok/s`** |
| **7.5K Prefill / Decode** | `389.8 tok/s` (10.5K) | **`485.1 tok/s`** / **`31.0 tok/s`** |
| **258,116-token Prefill / Decode** | OOM / refused | **`378.6 tok/s`** (`681.7 s`) / **`18.3 tok/s`** (exact needle recall at 129K) |

### Context Ladder & Host RAM on < 4 GB VRAM (`UD-IQ4_XS`, `--kv q4_0`)

| Max Context | Fits < 4,096 MiB? | Total GPU VRAM | GPU Expert Slots | Pinned KV + `idx_pooled` RAM | Total Host RAM (`--ple-io ram` / `--ple-io direct`) |
|---|---|---:|---:|---:|---:|
| **262,144 (256K)** | Yes | **`3,500 MiB`** (peak `3,612 MiB`) | `481` | `1.72 GiB` | `30.72 GiB` (measured) / `~20.0 GiB` |
| **524,288 (512K)** | Yes | **`~3,586 MiB`** | `476` | `3.44 GiB` | `~32.4 GiB` / `~21.7 GiB` |
| **1,048,576 (1M)** | Yes (`STRATA_KV_STAGE=0`) | **`~3,580 MiB`** | `470` | `6.88 GiB` | `~35.9 GiB` / `~25.2 GiB` |

---

## 2. 2× Quadro P4000 8 GB (16 GB VRAM, Xeon W-2123 4C/8T, 62 GiB RAM) — `UD-Q8_K_XL` + Vision + MTP

Model: `Qwen4-35B-A3B-UD-Q8_K_XL` (`31.88 GiB` experts), `--layer-split 22`, `--kv int8`, `--mtp` Q4_0 (`--spec 3`), `--vram-elastic`, `strata-vision` (`swap_vram: true`).

### Prefill & Solo Optimization Progression (1M Native Context)

| Configuration | GPU Expert Slots | 27.5K Cold Prefill | Decode (Short / 27K) | GPU0 / GPU1 SM% (Prefill) |
|---|---:|---:|---:|---|
| Baseline (`1bef970b0`, `--prefill 1024`, `--prefill-pipe 2`, `--kv-resident 4096`) | `2,767` (`8.61 GiB`) | `360–427 tok/s` | `49.9` / `36–40 tok/s` *(KV overflow)* | `73–88%` / `99%` |
| New binary + `--prefill 2048 --prefill-pipe 1 --kv-resident 16384` | **`2,966`** (`9.24 GiB`, +199) | **`941.9 tok/s`** | `49.9` / **`44.3 tok/s`** *(95.9% KV hit)* | **`86.3%` / `85.9%`** |
| Same + `--prefill 4096 --prefill-pipe 1` | **`2,966`** (`9.24 GiB`) | **`974.8–979.2 tok/s`** | `49.9` / **`44.3 tok/s`** | **`86.3%` / `85.9%`** (peak `100%`) |

### Concurrent Decoding (`--batch 2 --batch-groups 2`, 512K Context, `--prefill 4096`)

| Mode | Solo Decode (256t) | 2× Concurrent (2×256t) | GPU0 / GPU1 SM% (2× Concurrent) |
|---|---:|---:|---|
| `parallel: 1` (1M ctx, solo + MTP + `ADAPT_FETCH=2`) | **`49.9 tok/s`** | ~50 tok/s aggregate (queued) | 50% / 50% |
| `--batch 2 --batch-groups 2` (before Solution A & `PIPED_MTP`) | `33.6 tok/s` | `35.3 tok/s` (`17.8` + `17.7`) | `88.6%` / `69.2%` |
| **`--batch 2 --batch-groups 2 --batch-mtp` + `STRATA_PIPED_MTP=2` + `STRATA_BATCH_SELF_COMMIT=0` + per-stage `STRATA_ADAPT_FETCH=2`** | **`37.1 tok/s`** (cold) | **`47.7 tok/s` wall / `52.9 rows/s` engine** (`24.9` + `23.8` tok/s, 50.2% MTP accept) | **`84.4%` (`98%` peak) / `75.1%` (`89%` peak)** |
