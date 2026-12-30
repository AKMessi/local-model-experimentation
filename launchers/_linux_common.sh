#!/usr/bin/env bash
# Shared helper for Linux dual-Vulkan launchers (RX 6400 4GB headless + Vega 8 iGPU HDMI).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN_DIR="$ROOT_DIR/build-linux/bin"
SERVER_BIN="$BIN_DIR/llama-server"
CLI_BIN="$BIN_DIR/llama-cli"

NVME_MOUNT="/run/media/$USER/364A43C44A43801B"
SATA_MOUNT="/run/media/$USER/New Volume"

ensure_mounts() {
    if [ ! -d "$NVME_MOUNT" ] && [ -b /dev/nvme0n1p3 ]; then
        echo "[launcher] Mounting NVMe Engram partition read-only..."
        udisksctl mount --options ro -b /dev/nvme0n1p3 >/dev/null || true
    fi
    if [ ! -d "$SATA_MOUNT" ] && [ -b /dev/sda3 ]; then
        echo "[launcher] Mounting SATA models partition read-only..."
        udisksctl mount --options ro -b /dev/sda3 >/dev/null || true
    fi
}

detect_vulkan_pair() {
    local list_out
    list_out="$("$CLI_BIN" --list-devices 2>&1)"
    RX_DEV="$(echo "$list_out" | awk '/6400|NAVI24/ {sub(":", "", $1); print $1; exit}')"
    VEGA_DEV="$(echo "$list_out" | awk '/Vega|RAVEN/ {sub(":", "", $1); print $1; exit}')"
    if [ -z "${RX_DEV:-}" ] || [ -z "${VEGA_DEV:-}" ]; then
        echo "ERROR: Could not detect both RX 6400 and Vega 8 in --list-devices:" >&2
        echo "$list_out" >&2
        exit 1
    fi
    echo "[launcher] Detected Vulkan devices: RX6400=$RX_DEV, Vega8=$VEGA_DEV"
}

start_rx_keepalive() {
    # Prevent Linux amdgpu runtime PM (5s BOCO/D3cold autosuspend on headless dGPUs)
    # from evicting RX 6400's 3.6+ GiB GDDR6 into system RAM during model load or idle gaps.
    # Auto-exits as soon as the parent launcher/server PID exits (zero sudo, zero orphans).
    local target_pid="$$"
    python3 -c '
import glob, os, sys, time
pid = int(sys.argv[1])
rx_render = None
for r in sorted(glob.glob("/sys/class/drm/renderD*")):
    vp = f"{r}/device/mem_info_vram_total"
    if os.path.exists(vp) and int(open(vp).read()) > 3 * 1024**3:
        rx_render = "/dev/dri/" + os.path.basename(r)
        break
if not rx_render:
    sys.exit(0)
while True:
    try:
        os.kill(pid, 0)
    except OSError:
        break
    try:
        fd = os.open(rx_render, os.O_RDWR)
        os.close(fd)
    except OSError:
        pass
    time.sleep(2)
' "$target_pid" >/dev/null 2>&1 &
}

exec_in_safe_scope() {
    start_rx_keepalive
    # Isolate llama.cpp in background.slice with ManagedOOMMemoryPressure=kill
    # so desktop/IDE sessions are never targeted if host memory gets tight.
    if command -v systemd-run >/dev/null 2>&1; then
        exec systemd-run --user --scope --quiet \
            -p Slice=background.slice \
            -p ManagedOOMMemoryPressure=kill \
            -p ManagedOOMSwap=kill \
            -- "$@"
    else
        exec "$@"
    fi
}
