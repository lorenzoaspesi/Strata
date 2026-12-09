#!/usr/bin/env bash
# Linux-only, compile-only, zero-sudo installer for the Strata fork.
# Installs everything into $STRATA_HOME (default: ~/.strata), plus:
#   - ~/.config/systemd/user/strata@.service
#   - ~/.local/bin/strata-ctl
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
STRATA_HOME="${STRATA_HOME:-$HOME/.strata}"
CUDA_ARCH="${STRATA_CUDA_ARCH:-}"
DOCKER_IMAGE="${STRATA_DOCKER_IMAGE:-}"
TARGETS="${STRATA_TARGETS:-strata,strata-q4lite,strata-inkling}"
SKIP_BUILD=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --home DIR            Self-contained Strata home (default: ~/.strata)
  --cuda-arch ARCH      CMake CUDA arch (e.g. "61-real;61-virtual", "86", "native")
  --docker IMAGE        Build inside Docker image (e.g. strata-cuda12-builder:12.9.1)
  --targets LIST        Comma-separated targets (default: strata,strata-q4lite,strata-inkling)
  --skip-build          Skip C++ engine compilation (venv + systemd + strata-ctl only)
  -h, --help            Show this help

Zero sudo is ever used. Run as a dedicated user (e.g. 'strata') with chmod 700 ~strata.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --home) STRATA_HOME="$2"; shift 2 ;;
        --cuda-arch) CUDA_ARCH="$2"; shift 2 ;;
        --docker) DOCKER_IMAGE="$2"; shift 2 ;;
        --targets) TARGETS="$2"; shift 2 ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[strata-install] unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

if [[ "$(uname -s)" != "Linux" ]]; then
    echo "[strata-install] ERROR: Linux-only installer." >&2
    exit 1
fi

# ---- 1. Prerequisite check (never invokes sudo or apt) ----
missing=()
command -v git >/dev/null 2>&1 || missing+=(git)
command -v python3 >/dev/null 2>&1 || missing+=(python3)
if ! python3 -c 'import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    missing+=(python3-venv)
fi
if [[ "$SKIP_BUILD" -eq 0 ]]; then
    if [[ -n "$DOCKER_IMAGE" ]]; then
        command -v docker >/dev/null 2>&1 || missing+=(docker)
    else
        command -v cmake >/dev/null 2>&1 || missing+=(cmake)
        command -v g++ >/dev/null 2>&1 || command -v c++ >/dev/null 2>&1 || missing+=(g++)
        command -v nvcc >/dev/null 2>&1 || missing+=(nvidia-cuda-toolkit)
    fi
fi
if [[ ${#missing[@]} -gt 0 ]]; then
    echo "[strata-install] ERROR: missing prerequisites: ${missing[*]}" >&2
    echo "[strata-install] Install them once via your distro package manager, then re-run (no sudo here)." >&2
    exit 1
fi

# ---- 2. Create self-contained ~/.strata directory tree ----
mkdir -p "$STRATA_HOME"/{bin,build,config,models,packs,mtp,cache,logs}
chmod 700 "$STRATA_HOME" "$STRATA_HOME/config"

if [[ ! -e "$STRATA_HOME/src" ]]; then
    ln -s "$REPO_DIR" "$STRATA_HOME/src"
fi

# ---- 3. Python venv (only terminal/requirements.txt) ----
if [[ ! -x "$STRATA_HOME/venv/bin/python" ]]; then
    echo "[strata-install] Creating venv at $STRATA_HOME/venv ..."
    python3 -m venv "$STRATA_HOME/venv"
fi
echo "[strata-install] Installing Python dependencies ..."
"$STRATA_HOME/venv/bin/pip" install --quiet --upgrade pip
"$STRATA_HOME/venv/bin/pip" install --quiet -r "$REPO_DIR/terminal/requirements.txt"

# ---- 4. Auto-detect GPU compute capability & compile native binaries ----
detect_cuda_arch() {
    if [[ -n "$CUDA_ARCH" ]]; then
        echo "$CUDA_ARCH"
        return
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
        local caps
        caps="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' .' | sort -u | paste -sd';' - || true)"
        if [[ -n "$caps" ]]; then
            # For Pascal (61), emit both real & virtual PTX
            if [[ "$caps" == "61" ]]; then
                echo "61-real;61-virtual"
            else
                echo "$caps"
            fi
            return
        fi
    fi
    echo "native"
}

run_cmake_build() {
    local bdir="$1"
    local geom="$2"
    local target="$3"
    local out_name="$4"
    local arch="$5"
    local sm60_flag="OFF"
    if [[ "$arch" == *60* || "$arch" == *61* ]]; then
        sm60_flag="ON"
    fi
    local gen_flags=()
    if command -v ninja >/dev/null 2>&1 && [[ -z "$DOCKER_IMAGE" ]]; then
        gen_flags=(-G Ninja)
    fi
    local geom_flag=()
    if [[ -n "$geom" ]]; then
        geom_flag=("-DSTRATA_GEOMETRY=$geom")
    fi

    echo "[strata-install] Building $out_name (arch=$arch, geom=${geom:-default}, sm60=$sm60_flag) ..."
    if [[ -n "$DOCKER_IMAGE" ]]; then
        docker run --rm --user "$(id -u):$(id -g)" \
            -e CCACHE_DIR=/src/.ccache \
            -v "$REPO_DIR:/src" \
            -v "$STRATA_HOME/build:/build" \
            "$DOCKER_IMAGE" bash -c "
                set -euo pipefail
                cmake -S /src/engine -B /build/$bdir -G Ninja \
                    -DCMAKE_BUILD_TYPE=Release \
                    -DSTRATA_EXPERIMENTAL_SM60=$sm60_flag \
                    -DSTRATA_NATIVE_EXPERTS=ON \
                    -DSTRATA_PORTABLE=ON \
                    -DSTRATA_Q6K_EXPERTS=ON \
                    -DCMAKE_CUDA_ARCHITECTURES='$arch' \
                    ${geom_flag[*]}
                cmake --build /build/$bdir --target $target -j\$(nproc)
            "
    else
        cmake -S "$REPO_DIR/engine" -B "$STRATA_HOME/build/$bdir" "${gen_flags[@]}" \
            -DCMAKE_BUILD_TYPE=Release \
            -DSTRATA_EXPERIMENTAL_SM60="$sm60_flag" \
            -DSTRATA_NATIVE_EXPERTS=ON \
            -DSTRATA_PORTABLE=ON \
            -DSTRATA_Q6K_EXPERTS=ON \
            -DCMAKE_CUDA_ARCHITECTURES="$arch" \
            "${geom_flag[@]}"
        cmake --build "$STRATA_HOME/build/$bdir" --target "$target" -j"$(nproc)"
    fi
    if [[ -f "$STRATA_HOME/build/$bdir/$target" ]]; then
        install -m 755 "$STRATA_HOME/build/$bdir/$target" "$STRATA_HOME/bin/$out_name"
    elif [[ -f "$STRATA_HOME/build/$bdir/src/inkling2/$target" ]]; then
        install -m 755 "$STRATA_HOME/build/$bdir/src/inkling2/$target" "$STRATA_HOME/bin/$out_name"
    else
        echo "[strata-install] ERROR: built binary '$target' not found in $STRATA_HOME/build/$bdir" >&2
        exit 1
    fi
}

if [[ "$SKIP_BUILD" -eq 0 ]]; then
    ARCH="$(detect_cuda_arch)"
    IFS=',' read -ra TLIST <<< "$TARGETS"
    for t in "${TLIST[@]}"; do
        case "$t" in
            strata)        run_cmake_build "default" ""        "strata"         "strata"         "$ARCH" ;;
            strata-q4lite) run_cmake_build "q4lite"  "q4_lite" "strata"         "strata-q4lite"  "$ARCH" ;;
            strata-inkling)run_cmake_build "default" ""        "strata-inkling" "strata-inkling" "$ARCH" ;;
            *) echo "[strata-install] WARNING: unknown target '$t' (skipped)" >&2 ;;
        esac
    done
fi

# ---- 5. Install systemd --user template unit & strata-ctl ----
mkdir -p "$HOME/.config/systemd/user" "$HOME/.local/bin"
sed "s|%STRATA_HOME%|$STRATA_HOME|g" "$SCRIPT_DIR/strata@.service" \
    > "$HOME/.config/systemd/user/strata@.service"
chmod 755 "$SCRIPT_DIR/strata-ctl"
ln -sf "$SCRIPT_DIR/strata-ctl" "$HOME/.local/bin/strata-ctl"

if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload 2>/dev/null || true
fi

# Initialize empty settings.json if absent
if [[ ! -f "$STRATA_HOME/config/settings.json" ]]; then
    cat > "$STRATA_HOME/config/settings.json" <<'EOF'
{
  "host": "127.0.0.1",
  "port": 18931,
  "ban_cjk": false,
  "api_key_hashes": []
}
EOF
    chmod 600 "$STRATA_HOME/config/settings.json"
fi

echo ""
echo "[strata-install] Done! Everything lives in $STRATA_HOME"
echo "  Next steps:"
echo "    1. Generate an API key:    strata-ctl keygen"
echo "    2. Import models:          strata-ctl import-models /path/to/models"
echo "    3. Import/create profile:  strata-ctl import-config $SCRIPT_DIR/templates/qwen4-35b-gyro-m-256k.json"
echo "    4. Start service:          strata-ctl start qwen4-35b-gyro-m-256k"
