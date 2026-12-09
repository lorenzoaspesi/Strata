# Proxmox VE 9 + NVIDIA GPU + Unprivileged LXC Guide

Tested on **Proxmox VE 9.3.1** (Debian 13 `trixie`, kernel `7.0.14-32-pve`) with **2× NVIDIA Quadro P4000** (Pascal `sm_61`), running Strata inside an unprivileged **Debian 12 (`bookworm`)** LXC container with external `backup=0` storage bind-mounts.

---

## 1. Proxmox Host First-Boot Setup

Run as `root` on the Proxmox host:

### 1.1 Switch APT Repositories to `pve-no-subscription`

Disable the paid enterprise repos (PVE 9 uses DEB822 `.sources` files — append `Enabled: no` directly to the stanza with no blank line):

```bash
printf 'Enabled: no\n' >> /etc/apt/sources.list.d/pve-enterprise.sources
printf 'Enabled: no\n' >> /etc/apt/sources.list.d/ceph.sources

cat > /etc/apt/sources.list.d/pve-no-subscription.sources <<'EOF'
Types: deb
URIs: http://download.proxmox.com/debian/pve
Suites: trixie
Components: pve-no-subscription
Signed-By: /usr/share/keyrings/proxmox-archive-keyring.gpg
EOF
```

### 1.2 Full System Upgrade & Reboot

Always use `apt full-upgrade` (never plain `apt upgrade`) on Proxmox:

```bash
apt-get update
apt-get full-upgrade -y
apt-get install -y --no-install-recommends \
  intel-microcode htop tmux curl git nvme-cli smartmontools lm-sensors pciutils
systemctl enable --now fstrim.timer
reboot
```

*(For AMD CPUs install `amd64-microcode`. If your LAN has no IPv6 gateway, pass `-o Acquire::ForceIPv4=true` to `apt-get`.)*

---

## 2. Host NVIDIA Driver (DKMS)

For **Turing+ GPUs** (RTX 20xx/30xx/40xx/50xx, L4/A10/A100/H100), you can install from NVIDIA's `debian13` CUDA APT repo.

For **Pascal GPUs** (`Quadro P4000`, `GTX 1070/1080`, `sm_61`) on **Proxmox 9 / Kernel 7.0**:
- **580.x** is the final driver branch supporting Pascal (590+ dropped Maxwell/Pascal/Volta).
- Kernel `7.0` requires **`580.159.03` or newer** (tested with **`580.196.11`**).
- NVIDIA's `debian13` repo starts at `590.x` (no `580.x`), and `debian12`'s GPG key uses a SHA-1 binding signature rejected by Debian 13's `sqv`.
- Use NVIDIA's official `.run` installer with **`--dkms -m=kernel`** (proprietary module + DKMS auto-rebuild on kernel upgrades):

```bash
apt-get install -y --no-install-recommends \
  proxmox-headers-$(uname -r) proxmox-default-headers dkms build-essential pkg-config

cat > /etc/modprobe.d/blacklist-nouveau.conf <<'EOF'
blacklist nouveau
options nouveau modeset=0
EOF

# Unbind nouveau live (adjust PCI IDs from `lspci | grep -i nvidia`)
for vt in /sys/class/vtconsole/vtcon*; do
  [[ -f "$vt/bind" ]] && echo 0 > "$vt/bind" 2>/dev/null || true
done
for dev in $(lspci -D -d 10de: -n | awk '$2 ~ /^030/{print $1}'); do
  [[ -e "/sys/bus/pci/drivers/nouveau/$dev" ]] && echo "$dev" > /sys/bus/pci/drivers/nouveau/unbind
done
rmmod nouveau 2>/dev/null || true
update-initramfs -u -k "$(uname -r)"

curl -4 -fL -o /root/NVIDIA-Linux-x86_64-580.196.11.run \
  https://us.download.nvidia.com/XFree86/Linux-x86_64/580.196.11/NVIDIA-Linux-x86_64-580.196.11.run
chmod +x /root/NVIDIA-Linux-x86_64-580.196.11.run

sh /root/NVIDIA-Linux-x86_64-580.196.11.run \
  --silent --dkms --no-opengl-files --no-x-check --no-nouveau-check -m=kernel

nvidia-smi
dkms status
```

Ensure `/dev/nvidia*` and `/dev/nvidia-uvm*` are always created at boot before any LXC starts:

```bash
cat > /etc/modules-load.d/nvidia.conf <<'EOF'
nvidia
nvidia_uvm
nvidia_modeset
EOF

cat > /etc/udev/rules.d/70-nvidia.rules <<'EOF'
KERNEL=="nvidia", RUN+="/bin/bash -c '/usr/bin/nvidia-smi -L && /bin/chmod 666 /dev/nvidia*'"
KERNEL=="nvidia_uvm", RUN+="/bin/bash -c '/usr/bin/nvidia-modprobe -c0 -u && /bin/chmod 666 /dev/nvidia-uvm*'"
EOF

modprobe nvidia_uvm && nvidia-modprobe -c0 -u
```

Reboot once and confirm `nvidia-smi` and `ls -la /dev/nvidia*` come up cleanly.

---

## 3. Create Unprivileged Debian 12 LXC with GPU Passthrough

> **Why Debian 12 (`bookworm`) inside the LXC for Pascal?**
> Compiling for `sm_61` requires **CUDA 12.x** (`cuda-toolkit-12-9`, since CUDA 13.0 dropped `sm_61`). NVIDIA's `debian12` repo ships `cuda-toolkit-12-9`. On Turing+ GPUs you can use Debian 13 + CUDA 13.

```bash
pveam update
TPL=$(pveam available --section system | awk '/debian-12-standard/{print $2}' | sort -V | tail -n 1)
pveam download local "$TPL"

CTID=100
pct create $CTID "local:vztmpl/$TPL" \
  --hostname strata \
  --ostype debian \
  --unprivileged 1 \
  --features nesting=1 \
  --cores 8 \
  --memory 49152 \
  --swap 4096 \
  --rootfs local-lvm:64 \
  --net0 name=eth0,bridge=vmbr0,ip=dhcp \
  --onboot 1 \
  --start 0

# Proxmox native unprivileged GPU device passthrough (gid=44 = video group inside LXC)
cat >> "/etc/pve/lxc/${CTID}.conf" <<'EOF'
dev0: /dev/nvidia0,gid=44
dev1: /dev/nvidia1,gid=44
dev2: /dev/nvidiactl,gid=44
dev3: /dev/nvidia-uvm,gid=44
dev4: /dev/nvidia-uvm-tools,gid=44
EOF
```

### 3.1 Bind-Mount External Storage for Models & Conversation Cache (`backup=0`)

Keeping `models/`, `packs/`, `mtp/`, and `cache/` outside the LXC rootfs keeps Proxmox LXC backups small (~8–10 GB) and preserves weights across container rebuilds. Inside an unprivileged Proxmox LXC, `uid=1000` (`strata`) maps to **`101000:101000`** on the host:

```bash
# Mount a dedicated disk persistently on the host (replace /dev/sda1 as appropriate)
UUID=$(blkid -s UUID -o value /dev/sda1)
mkdir -p /mnt/strata-storage
echo "UUID=${UUID} /mnt/strata-storage btrfs defaults,noatime,nofail 0 0" >> /etc/fstab
mount /mnt/strata-storage

mkdir -p /mnt/strata-storage/strata-data/{models,packs,mtp,cache}
chown -R 101000:101000 /mnt/strata-storage/strata-data
chmod 700 /mnt/strata-storage/strata-data

pct set $CTID \
  -mp0 /mnt/strata-storage/strata-data/models,mp=/home/strata/.strata/models \
  -mp1 /mnt/strata-storage/strata-data/packs,mp=/home/strata/.strata/packs \
  -mp2 /mnt/strata-storage/strata-data/mtp,mp=/home/strata/.strata/mtp \
  -mp3 /mnt/strata-storage/strata-data/cache,mp=/home/strata/.strata/cache

pct start $CTID
pct push $CTID /root/NVIDIA-Linux-x86_64-580.196.11.run /root/NVIDIA-Linux-x86_64-580.196.11.run
```

---

## 4. Inside the LXC: User-Space Driver, CUDA 12.9 & `strata` User

```bash
pct enter 100

apt-get update && apt-get full-upgrade -y
apt-get install -y --no-install-recommends \
  ca-certificates curl git cmake ninja-build build-essential ccache pkg-config \
  python3 python3-venv python3-dev libcurl4-openssl-dev openssh-server

# Matching NVIDIA user-space libraries (no kernel modules)
chmod +x /root/NVIDIA-Linux-x86_64-580.196.11.run
sh /root/NVIDIA-Linux-x86_64-580.196.11.run \
  --silent --no-kernel-modules --no-opengl-files --no-x-check
rm -f /root/NVIDIA-Linux-x86_64-580.196.11.run
nvidia-smi

# CUDA 12.9 Toolkit (for Pascal sm_61 compilation)
curl -4 -fsSL -o /root/cuda-keyring_1.1-1_all.deb \
  https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i /root/cuda-keyring_1.1-1_all.deb && rm -f /root/cuda-keyring_1.1-1_all.deb
apt-get update && apt-get install -y --no-install-recommends cuda-toolkit-12-9

# Dedicated unprivileged user (zero sudo from here on)
useradd -m -s /bin/bash -G video,render strata
loginctl enable-linger strata
install -d -m 700 -o strata -g strata /home/strata/.strata

for rc in /home/strata/.profile /home/strata/.bashrc; do
  echo 'export PATH="/usr/local/cuda-12.9/bin:$HOME/.local/bin:$PATH"' >> "$rc"
  chown strata:strata "$rc"
done
```

---

## 5. Clone, Compile & Interactive Setup (as `strata`, Zero `sudo`)

```bash
su - strata
git clone https://github.com/lorenzoaspesi/Strata.git ~/.strata/src
~/.strata/src/deploy/install.sh
strata-ctl setup
```

`deploy/install.sh` auto-detects your GPU compute capability (`61-real;61-virtual` for Pascal), installs `cmake>=3.28` inside `~/.strata/venv` if the distro CMake is older, compiles `strata`, `strata-q4lite`, and `strata-inkling` natively, and installs `~/.config/systemd/user/strata.service`.

`strata-ctl setup` then walks you through:
- Listen host/port and hashed API key (`sha256:...` only)
- Non-Latin script token ban & sampling defaults
- Persistent disk conversation cache (`~/.strata/cache`, e.g. `256 GiB`)
- Auto-detected model/pack/MTP profiles and enabling `strata.service`
