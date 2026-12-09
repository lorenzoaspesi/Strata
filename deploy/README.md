# Strata Linux-Only Deployment (`~/.strata`)

Self-contained, compile-only, zero-`sudo` deployment for Debian / Proxmox workstations and home servers.

## Security & Hygiene Guarantees (Enforced in This Fork)
- **Zero `sudo`:** Install, compile, update, and restart run strictly as a dedicated unprivileged user (`strata`).
- **Self-contained `~/.strata/`:** Source, builds, binaries, venv, configs, models, packs, MTP, cache, and logs all live under `~/.strata/`. Only `~/.config/systemd/user/strata@.service` and `~/.local/bin/strata-ctl` live outside it.
- **Compile-only:** Builds natively for the host CPU & GPU; never downloads prebuilt binaries or polls GitHub releases (`STRATA_NO_ACQUIRE=1`, `STRATA_NO_HANDOVER=1`, `STRATA_UPDATE_CHECK=0`).
- **Offline by default:** `systemd` starts `serve.server` with `--offline`.
- **`data:`-only Vision:** Outbound HTTP(S) image fetching (SSRF) and local file reads are unconditionally disabled in `Vision.load`.
- **Hashed API keys:** Plaintext `api_key` in JSON configs is rejected; only `sha256:<hex>` digests (`api_key_hashes`) are stored on disk (`chmod 600`).

## 1. One-Time Dedicated User Setup (as admin)
```bash
sudo useradd -m -s /bin/bash -G video,render strata
sudo chmod 700 /home/strata
sudo loginctl enable-linger strata
# Ensure build prerequisites exist once:
sudo apt-get install -y git cmake ninja-build g++ python3 python3-venv nvidia-cuda-toolkit
```

## 2. Install & Compile (as `strata`, zero `sudo`)
```bash
git clone https://github.com/lorenzoaspesi/Strata.git ~/.strata/src
~/.strata/src/deploy/install.sh
# For Pascal (sm_61) on a CUDA 13 host using the CUDA 12 Docker builder:
# ~/.strata/src/deploy/install.sh --cuda-arch "61-real;61-virtual" --docker strata-cuda12-builder:12.9.1
```

## 3. Configure & Run
```bash
# Generate a hashed API key (prints raw key once, stores sha256 in ~/.strata/config/settings.json)
strata-ctl keygen

# Import existing models/packs (symlinks in-place, no re-download)
strata-ctl import-models /mnt/ssd/models

# Import a portable profile template
strata-ctl import-config ~/.strata/src/deploy/templates/qwen4-35b-gyro-m-256k.json

# Start & enable on boot
strata-ctl enable qwen4-35b-gyro-m-256k
strata-ctl start  qwen4-35b-gyro-m-256k
strata-ctl logs   qwen4-35b-gyro-m-256k -f
```

## 4. Routine Updates (zero `sudo`)
```bash
strata-ctl update
```
Pulls the latest fork commits, runs an incremental native rebuild, refreshes the venv, and restarts any active `strata@*.service` instances.
