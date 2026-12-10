# Hy4-Flash-SQ-64 Benchmark & Tuning on Proxmox LXC (2× Quadro P4000 + Xeon W-2123)

- **Date:** 2026-12-10
- **Hardware:** Proxmox VE 9.3.1 (kernel `7.0.14-32-pve`), unprivileged Debian 12 LXC (`CT 100`), 60 GiB RAM, Intel Xeon W-2123 (4C/8T, AVX2; no AVX-512 VNNI/VBMI), 2× NVIDIA Quadro P4000 (8 GiB each, `sm_61`, driver `580.196.11`, CUDA 12.9).
- **Storage:** `Hy4-Flash-SQ-64.strata` (`57.8 GiB`) + `Hy4-Flash-Vision.strata` (`891 MiB`) on HDD (`mp0`, `backup=0`); `Hy4-Flash-Engram-Q8.strata` (`62.9 GiB`) on `local-lvm` SSD (`mp4`, `backup=0`, probed at **60,257 pages/s**, `0.02 s` total I/O).
- **Engine:** `strata-hy4` compiled natively for `61-real;61-virtual` with commit `8a67c5209` (fixes `ConvCache` Q8 KV `row_b_` = `656 B/slot` vs hardcoded `1152 B/slot` FP16).

## Placement & Memory Footprint
- **GPU 0:** `6,735 / 8,192 MiB` (trunk `5.54 GB` + Q8 KV `0.16 GB` growable `16K→128K` + DFly2 `0.28 GB`)
- **GPU 1:** `7,385 / 8,192 MiB` (`1,974` hot experts, `7.33 GB`)
- **Host RAM:** `19,018` remaining experts (`48.71 GB`) 100% resident in RAM (`0 GB` on SSD), `1,024 MiB` Engram LRU cache (`9.26M` rows).

## Tuning Sweep (`--kv q8 --max-context 131072 --draft dfly2`)

| Config | EN-256 decode | IT-256 decode | 2,647-tok prefill + 64 gen | `plain` step | Prefill stream/pass | Notes |
|---|---:|---:|---:|---:|---:|---|
| **1. Baseline EP** (`--gpus 0,1`, 4T, `chunk 256`, `pf_cpu_frac=0`) | 3.97 tok/s | 3.98 tok/s | 255.4 s (~11.0 ppts) | 243 ms | 48.71 GB | `cpu=7.0 exp/ms` (T=1) |
| **2. 8 SMT Threads** (`--gpus 0,1`, 8T, `chunk 1024`, `pf_cpu_frac=0.30`) | 3.23 tok/s | 3.14 tok/s | 241.8 s (~11.8 ppts) | 318 ms | 33.86 GB | SMT hurts AVX2 GEMV by −19% (`cpu=3.6 exp/ms`) |
| **3. Winner** (`--gpus 0,1 --layer-split auto`, 4T, `chunk 1024`, `pf_cpu_frac=0.35`, `HY4_KV_INIT_SLOTS=16384`) | **4.02 tok/s** | **3.99 tok/s** | **239.6 s (~11.9 ppts)** | **243 ms** | **33.86 GB** | Best decode + prefill; coherent EN/IT & needle recall |

## Takeaways
- **4 physical cores beat 8 SMT threads by +25%** on AVX2 MoE GEMV (`243 ms` vs `318 ms` per plain token).
- **`--chunk 1024` + `HY4_PF_CPU_FRAC=0.35`** reduced per-pass PCIe streaming from `48.71 GB` to `33.86 GB`, cutting 2.6K-token prefill time by ~16 s.
- **Bottleneck:** At 220B total / 12B active parameters with 90.6% of experts in DDR4 RAM, decode is strictly memory-bandwidth + 4-core AVX2 bound (~4.0 tok/s plain, up to ~9.2 tok/s on high-acceptance DFly2 runs).
