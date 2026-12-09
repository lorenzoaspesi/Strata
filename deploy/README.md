# Strata Linux-Only Deployment (`~/.strata`)

Self-contained, compile-only, zero-`sudo` deployment with **one single config file (`~/.strata/config.json`)**, an interactive setup wizard (`strata-ctl setup`), and **one `systemd --user` service (`strata.service`)** that automatically launches your default profile — and remembers the last model selected in the WebUI.

> Running on Proxmox VE? See the complete host + GPU + unprivileged LXC guide in [PROXMOX_LXC.md](PROXMOX_LXC.md).

## Security & Hygiene Guarantees (Enforced in This Fork)
- **Zero `sudo`:** Install, compile, configure, update, and restart run strictly as a dedicated unprivileged user (`strata`).
- **Self-contained `~/.strata/`:** Source (`~/.strata/src`), builds, binaries, venv, single `config.json`, models, packs, MTP, persistent conversation cache, and logs all live under `~/.strata/`. Only `~/.config/systemd/user/strata.service` and `~/.local/bin/strata-ctl` live outside it.
- **Single config file (`~/.strata/config.json`, `0600`):** Shared settings (`host`, `port`, `api_key_hashes`, `ban_non_latin`, `sampling`, `env`) live once under `"defaults"`, and each model lives under `"profiles"`. `"default_profile"` is updated automatically whenever you switch models via `strata-ctl use <name>` or the WebUI dropdown.
- **Compile-only:** Builds natively for the host CPU & GPU; never downloads prebuilt binaries or polls GitHub releases (`STRATA_NO_ACQUIRE=1`, `STRATA_NO_HANDOVER=1`, `STRATA_UPDATE_CHECK=0`).
- **Offline by default:** `strata.service` starts `serve.server` with `--offline`.
- **`data:`-only Vision:** Outbound HTTP(S) image fetching (SSRF) and local file reads are unconditionally disabled in `Vision.load`.
- **Hashed API keys:** Plaintext `api_key` in JSON configs is rejected; only `sha256:<hex>` digests (`api_key_hashes`) are stored on disk (`0600`).

## 1. One-Time Dedicated User Setup (as admin on Debian / Ubuntu)
```bash
sudo useradd -m -s /bin/bash -G video,render strata
sudo chmod 700 /home/strata
sudo loginctl enable-linger strata
# Install build prerequisites once (CUDA 12.9 for Pascal sm_61, or CUDA 12/13 for Turing+):
sudo apt-get update && sudo apt-get install -y \
  git ninja-build build-essential ccache pkg-config python3 python3-venv python3-dev libcurl4-openssl-dev
```

## 2. Clone & Compile (as `strata`, zero `sudo`)
```bash
git clone https://github.com/lorenzoaspesi/Strata.git ~/.strata/src
~/.strata/src/deploy/install.sh
```
`install.sh` auto-detects your GPU compute capability (`nvidia-smi`), installs `cmake>=3.28` into `~/.strata/venv` if the distro CMake is older, compiles `strata`, `strata-q4lite`, and `strata-inkling` natively, and installs `strata.service`.

## 3. Interactive Setup & Daily Use (Never Touch `systemctl` Again)
```bash
# Optional: symlink existing GGUFs/packs/MTP into ~/.strata first
strata-ctl import-models /path/to/Strata-data

# Interactive wizard: sets host/port, hashed API key, sampling, disk cache, and model profiles
strata-ctl setup

# Add another model profile later without touching existing ones
strata-ctl add-profile

# Switch active model anytime (CLI or WebUI dropdown — both persist default_profile!)
strata-ctl list
strata-ctl use <profile>

# Logs & status
strata-ctl status
strata-ctl logs -f
```

## 4. Routine Updates (zero `sudo`)
```bash
strata-ctl update
```
Pulls the latest fork commits into `~/.strata/src`, runs an incremental native rebuild (`ccache`), refreshes the venv, and restarts `strata.service` if running.
