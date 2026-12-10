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
| **3. Config 3** (`--gpus 0,1 --layer-split auto`, 4T, `chunk 1024`, `pf_cpu_frac=0.35`, `HY4_KV_INIT_SLOTS=16384`) | 4.02 tok/s | 3.99 tok/s | 239.6 s (~11.9 ppts) | 243 ms | 33.86 GB | Best config before `sm_61` kernel fix |
| **4. + `sm_61` FP32 `h2_sub`/`h2_mul` (`512d86f6a`)** | **4.25 tok/s** | **4.20 tok/s** | **220.3 s (~13.0 ppts)** | **227.5 ms** | **33.86 GB** | GPU `T=1` `0.8→1.0 exp/ms` (+25%), `T>=2` `0.9→1.2 exp/ms` (+33%), `pcie_share 0.00→0.13 / 0.24→0.31`, bit-exact |

## Takeaways
- **Pascal `sm_61` FP16 ALU fix (`512d86f6a`):** Replacing `__hsub2`/`__hmul2` (1/64th FP32 rate on GP104) with FP32 arithmetic in `hy4_gpu.h` lifted GPU expert throughput by **+25–33%**, decode by **+5.7%**, and 2.6K prefill by **+8.8%** (bit-exact).
- **4 physical cores beat 8 SMT threads by +25%** on AVX2 MoE GEMV (`227.5 ms` vs `318 ms` per plain token).
- **`--chunk 1024` + `HY4_PF_CPU_FRAC=0.35`** reduced per-pass PCIe streaming from `48.71 GB` to `33.86 GB`, cutting 2.6K-token prefill from `255.4 s → 220.3 s` (**+16% total**).
- **Remaining ceiling:** 90.6% of experts (`48.71 GB`) run on the 4-core AVX2 Xeon W-2123 (`~227 ms/token`). Further major gains would require either (a) writing a Skylake-X **AVX-512BW (non-VNNI)** `S_K` CPU kernel, (b) opt-in tail-expert skipping (`STRATA_HY4_TAIL_SKIP=12..14`, trades a tiny amount of quality for +15–25% speed), or (c) more GPU VRAM / higher-core CPU.
