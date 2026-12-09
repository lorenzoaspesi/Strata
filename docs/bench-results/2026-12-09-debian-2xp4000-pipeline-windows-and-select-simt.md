# Debian 2× Quadro P4000 (`sm_61`) Benchmark: `--pipeline-windows` & `STRATA_SELECT_SIMT`

- **Date:** 2026-12-09
- **Host:** Debian (`llm@192.168.2.80`), 2× NVIDIA Quadro P4000 8 GB (16 GB VRAM total, `sm_61`), Xeon W-2123 (4C/8T), 62 GiB RAM
- **Engine commit:** `d04863e78` (rebased onto `upstream/main` `3c18849d1`, compiled in `strata-cuda12-builder:12.9.1` with `-DCMAKE_CUDA_ARCHITECTURES="61-real;61-virtual"`)
- **Common settings:** `--ple-io direct` (PLE on SSD), `--kv int8`, `ban_cjk: true`, `temperature=0` greedy for deterministic A/B comparisons, unique cold ~30.3K prompts with needle recall (zero prefix cache hit).

---

## 1. `Qwen4-35B-A3B-Gyro-M` (`strata-q4lite`, `--layer-split 22`, MTP `--spec 3`, 100% experts VRAM-resident)

All 10,240 `TQ2_T` Hadamard-128 experts fit in VRAM (`5,632` on CUDA0 = `4.38 GiB`, `4,608` on CUDA1 = `3.59 GiB`).

### A/B Sweep (1M Context, `--kv-resident 16384`)

| Arm | Flags / Env | Startup | VRAM (GPU0 / GPU1) | Engine RSS | Decode 256t (run1 / run2) | Decode SM% (GPU0 / GPU1) | 30.3K Prefill | Prefill SM% | Needle |
|---|---|---:|---|---:|---:|---|---:|---|---|
| `base` | `pw=0, simt=0` | 17.4 s | 7,013 / 7,115 MiB | 22.13 GiB | 42.1 / 38.8 tok/s | 47.1% / 50.5% | 928.1 tok/s (32.7 s) | 85.1% / 77.4% | PASS |
| **`pw1`** | **`--pipeline-windows 1`** | 17.6 s | 7,185 / 7,261 MiB | 22.27 GiB | **44.4 / 43.5 tok/s** | 50.8% / 51.3% | — | — | — |
| `pw2` | `--pipeline-windows 2` | 17.6 s | 7,257 / 7,275 MiB | 22.27 GiB | 44.4 / 42.4 tok/s | 54.0% / 64.8% | — | — | — |
| **`simt1`** | **`STRATA_SELECT_SIMT=1`** | 17.4 s | 7,013 / 7,115 MiB | 22.13 GiB | 40.7 / 37.8 tok/s | 47.6% / 50.2% | **940.4 tok/s** (32.2 s) | 84.1% / 75.7% | PASS |
| `simt2` | `STRATA_SELECT_SIMT=2` | 17.6 s | 7,013 / 7,115 MiB | 22.13 GiB | 42.6 / 39.7 tok/s | 46.3% / 49.9% | 934.7 tok/s (32.4 s) | 85.0% / 75.6% | PASS |

### Final Deployed Config (128K Context, `--pipeline-windows 1` + `STRATA_SELECT_SIMT=1`)
- **Context:** `--max-context 131072` (128K), `--ple-io direct`, `--kv int8`
- **VRAM:** `6,573 / 8,192 MiB` (GPU0), `6,655 / 8,192 MiB` (GPU1) — ~1.5 GiB headroom/card
- **RAM:** **`12.16 GiB`** engine RSS (`13.58 GiB` total Strata stack including `strata-vision` + Python server; `15 GiB` system used / `47 GiB` available)
- **Performance:** Decode `40.3 / 41.7 tok/s`, 30.3K prefill `918.2 tok/s` (33.0 s), needle `VEGA-4418-PULSE` **PASS**, zero `non-finite` / CUDA errors.

---

## 2. `Qwen4-35B-A3B-UD-Q8_K_XL` (`strata-q4lite`, `--layer-split 22`, MTP `--spec 3`, 1M Context, experts spill to RAM)

| Arm | Flags / Env | Startup | VRAM (GPU0 / GPU1) | Engine RSS | Decode 256t (run1 / run2) | Decode SM% (GPU0 / GPU1) | 30.3K Prefill | Prefill SM% | Needle |
|---|---|---:|---|---:|---:|---|---:|---|---|
| `base` | `pw=0, simt=0` | 90.3 s | 7,829 / 7,737 MiB | 46.05 GiB | **40.6 / 38.9 tok/s** | 47.7% / 50.9% | 920.1 tok/s (32.9 s) | 84.8% / 76.3% | PASS |
| `pw1` | `--pipeline-windows 1` | 93.0 s | 7,887 / 7,789 MiB | 46.19 GiB | 39.0 / 39.6 tok/s | 55.3% / 56.8% | — | — | — |
| `pw2` | `--pipeline-windows 2` | 93.2 s | 7,887 / 7,797 MiB | 46.23 GiB | 39.6 / 39.8 tok/s | 62.6% / 69.4% | — | — | — |
| `simt1` | `STRATA_SELECT_SIMT=1` | 93.1 s | 7,829 / 7,737 MiB | 46.04 GiB | 39.6 / 42.0 tok/s | 48.8% / 52.3% | 948.4 tok/s (32.0 s) | 83.4% / 75.3% | PASS |
| **`simt2`** | **`STRATA_SELECT_SIMT=2`** | 93.2 s | 7,829 / 7,737 MiB | 46.01 GiB | 39.2 / 39.5 tok/s | 49.0% / 52.7% | **951.0 tok/s** (31.9 s) | 83.8% / 76.0% | PASS |

**Applied to `qwen4-35b-1m.json`:** `STRATA_SELECT_SIMT=2` (+3.4% 30K prefill, zero VRAM cost), `--pipeline-windows` kept OFF.

---

## 3. `Qwen3.8-Flash-Next-Gyro-L` (`strata`, DFlash2 `--spec 7`, 256K Context)

`--pipeline-windows` is not applicable with DFlash2 (DFlash2 drafts from the finished window's taps).

| Arm | Env | Startup | VRAM (GPU0 / GPU1) | Engine RSS | Decode 256t (run1 / run2) | Decode SM% (GPU0 / GPU1) | 30.3K Prefill | Prefill SM% | Needle |
|---|---|---:|---|---:|---:|---|---:|---|---|
| **`base`** | `simt=0` | 123.5 s | 7,767 / 7,645 MiB | 50.78 GiB | 21.3 / 20.3 tok/s | 44.3% / 53.9% | **500.6 tok/s** (60.5 s) | 86.8% / 86.9% | PASS |
| `simt1` | `STRATA_SELECT_SIMT=1` | 123.4 s | 7,767 / 7,645 MiB | 50.78 GiB | 21.6 / 20.8 tok/s | 45.1% / 55.1% | 494.1 tok/s (61.3 s) | 84.6% / 87.1% | PASS |
| `simt2` | `STRATA_SELECT_SIMT=2` | 123.6 s | 7,767 / 7,645 MiB | 50.78 GiB | 21.6 / 20.8 tok/s | 45.2% / 54.1% | 496.7 tok/s (61.0 s) | 85.7% / 86.7% | PASS |

**Applied to `gyro-l-256k.json`:** kept clean baseline (`STRATA_SELECT_SIMT` unset).

---

## Key Takeaways
1. **`--pipeline-windows 1` pays off when experts are VRAM-resident (`Gyro-M`: +5.5% to +12.1% decode), and is neutral when spilling to CPU (`UD-Q8_K_XL`):** CPU miss contention serializes overlap and `ver_b` costs ~60–160 MiB/GPU of expert cache slots.
2. **`STRATA_SELECT_SIMT=1|2` gives a free +1.3% to +3.4% 30K prefill speedup on Qwen4 (`q4_lite`, `--prefill 4096`) on Pascal `sm_61`** with zero VRAM overhead and exact needle recall; neutral/slightly slower on Flash-Next (`--prefill 1280`).
3. **128K vs 1M context on `Qwen4-35B-A3B-Gyro-M` (`--ple-io direct`):** dropping host KV context from 1M to 128K cuts engine RSS nearly in half — **`22.13 GiB` → `12.16 GiB`** (`13.58 GiB` total stack, `47 GiB` free on 62 GiB host) while keeping 100% of all 10,240 experts resident in VRAM.

---

## 4. Qwen4 MTP Head A/B: Dec-4 (`qwen4-35b-a3b-q4_0`) vs Dec-7 `1207` (`qwen4-35b-a3b-1207`)

Tested on live `launch-qwen4-35b-gyro-m` (128K ctx, `--pipeline-windows 1`, `STRATA_SELECT_SIMT=1`, `--spec 3`, `--mtp-q4 all`, `--mtp-hnorm pooled`, `draft_vocab_en_it.bin`, greedy `temperature=0`, 256 tokens each). Built from `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` `mtp-patch-20261207.bin` (`--experts q4_0`, 499 MB).

| Workload (256t) | Dec-4 Wall / Engine (Accept) | Dec-7 `1207` Wall / Engine (Accept) | Gain |
|---|---|---|---:|
| **Code (Python)** | 47.3 / 51.0 tok/s (`152/206` = 73.8%) | **52.4 / 56.8 tok/s** (`159/192` = **82.8%**) | **+10.9%** wall / **+11.4%** engine |
| **English tech** | 42.5 / 45.3 tok/s (`136/238` = 57.1%) | **45.3 / 48.5 tok/s** (`143/224` = **63.8%**) | **+6.5%** wall / **+7.1%** engine |
| **Italian tech** | 42.6 / 45.7 tok/s (`135/241` = 56.0%) | **43.6 / 46.9 tok/s** (`137/236` = **58.1%**) | **+2.3%** wall / **+2.6%** engine |

**Applied:** All Debian Qwen4 profiles (`qwen4-35b-gyro-m`, `qwen4-35b-1m`, `qwen4-35b-256k`) upgraded to `~/Strata-data/mtp/qwen4-35b-a3b-1207`.
