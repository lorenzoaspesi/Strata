# Strata (Linux Hardened & Pascal Fork)

> [!WARNING]
> **Maintenance Notice:** This fork will be replaced in the future by a new inference engine built from scratch and may no longer be actively maintained.

A Linux-only, compile-only, zero-`sudo` fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) tailored for self-hosted workstations and Proxmox LXC deployments — including **NVIDIA Pascal (`sm_61`)** GPUs (Quadro P4000, GTX 1070/1080) and **Qwen4 Gyro-M / Gyro-L** models.

---

## Key Differences from Upstream

| Area | Upstream Strata | This Fork |
|---|---|---|
| **Target OS** | Windows, macOS, Linux | **Linux only** |
| **Installation** | Interactive `setup.py`, downloads prebuilt binaries from GitHub | **Compile-only**, zero `sudo`, native CMake/CUDA build via `deploy/install.sh` |
| **File Layout** | Scattered across `~/.local/state`, `~/.config`, `~/Strata-data`, etc. | **Self-contained `~/.strata/`** (`src/`, `bin/`, `build/`, `models/`, `packs/`, `mtp/`, `cache/`, `logs/`, `venv/`) |
| **Configuration** | One JSON file per profile, repeated settings | **Single `~/.strata/config.json`** (`0600`) with shared `"defaults"`, `"profiles"`, and auto-persisted `"default_profile"` |
| **Setup & Ops** | Manual `systemctl` / per-profile edits | **`strata-ctl setup`**, `add-profile`, `use`, `update`, `start\|stop\|logs` (`systemd --user`) |
| **API Keys** | Plaintext `api_key` in JSON | **Enforced `sha256:<hex>` hashes only** (`api_key_hashes`); plaintext `api_key` rejected |
| **Vision Inputs** | Allowed outbound HTTP(S) URLs & local file paths | **Enforced `data:` URI only** (blocks SSRF and local filesystem reads) |
| **Network** | Update checks / GitHub release polling | **Offline by default** (`--offline`, `STRATA_NO_ACQUIRE=1`, `STRATA_UPDATE_CHECK=0`) |
| **Pascal (`sm_61`) & Quality** | Experimental / Ampere+ focus | Verified `sm_61` builds (`strata`, `strata-q4lite`, `strata-inkling`), **Qwen4 Gyro-M/L**, **`--ban-non-latin`** / `--ban-cjk` GPU logit mask |

---

## Quick Start (Linux, Zero `sudo`)

1. **One-time admin prerequisites** (dedicated unprivileged user + compiler toolchain):
   ```bash
   sudo useradd -m -s /bin/bash -G video,render strata
   sudo chmod 700 /home/strata
   sudo loginctl enable-linger strata
   sudo apt-get update && sudo apt-get install -y \
     git ninja-build build-essential ccache pkg-config python3 python3-venv python3-dev libcurl4-openssl-dev
   ```
   *(Install CUDA 12.9 for Pascal `sm_61`, or CUDA 12/13 for Turing+. Running on Proxmox VE? Follow [deploy/PROXMOX_LXC.md](deploy/PROXMOX_LXC.md).)*

2. **Clone & compile natively (as `strata`, zero `sudo`):**
   ```bash
   su - strata
   git clone https://github.com/lorenzoaspesi/Strata.git ~/.strata/src
   ~/.strata/src/deploy/install.sh
   ```

3. **Interactive setup wizard (defaults, hashed API key, cache, models):**
   ```bash
   strata-ctl setup
   ```

4. **Daily commands:**
   ```bash
   strata-ctl list             # list profiles (* marks default/running)
   strata-ctl add-profile      # interactively add another model
   strata-ctl use <profile>    # switch default profile & restart (WebUI dropdown also persists this)
   strata-ctl update           # git pull -> incremental native rebuild -> restart (zero sudo)
   strata-ctl logs -f          # follow journald logs
   ```

---

## Documentation

- **Linux deployment & `strata-ctl` reference:** [deploy/README.md](deploy/README.md)
- **Proxmox VE 9 + NVIDIA + unprivileged LXC guide:** [deploy/PROXMOX_LXC.md](deploy/PROXMOX_LXC.md)
- **Engine & kernel optimization / profiling guide:** [docs/OPTIMIZATION_GUIDE.md](docs/OPTIMIZATION_GUIDE.md)
- **Complete CUDA & inference engine optimization handbook (ELI5):** [docs/CUDA_KERNEL_TRICKS_ELI5.md](docs/CUDA_KERNEL_TRICKS_ELI5.md)
- **Fork benchmarks (2× Quadro P4000, Italian quality, MTP):** [docs/bench-results/](docs/bench-results/)
- **Upstream engine architecture & kernel notes:** `docs/` *(retained from upstream for reference; platform/installer docs for Windows, macOS, AMD, Intel Arc, and prebuilt installers do not apply to this fork).*

---

## Credits

Built on top of [Niko1221/Strata](https://github.com/Niko1221/Strata). All core MoE inference engine, quantization kernels, and server architecture credit belongs to the upstream Strata authors.
