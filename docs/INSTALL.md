# Installing This Fork (Linux Only)

> Upstream multi-OS / prebuilt-binary installation instructions have been replaced in this fork.

This fork is **Linux-only, compile-only, zero-`sudo`**, and self-contained under `~/.strata/` with a single `~/.strata/config.json`.

- **Standard Debian / Ubuntu install:** see [deploy/README.md](../deploy/README.md)
- **Proxmox VE 9 + NVIDIA + unprivileged LXC install:** see [deploy/PROXMOX_LXC.md](../deploy/PROXMOX_LXC.md)

### TL;DR (as dedicated `strata` user)

```bash
git clone https://github.com/lorenzoaspesi/Strata.git ~/.strata/src
~/.strata/src/deploy/install.sh
strata-ctl setup
```
