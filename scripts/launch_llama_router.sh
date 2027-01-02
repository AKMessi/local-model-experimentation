#!/usr/bin/env bash
# Unified llama.cpp Router Server for Vanilla Pi (/llama & /model hot-swapping!)
# Serves all 8 optimized RX 6400 / Vega 8 / Dual-GPU presets on http://127.0.0.1:9931
# Automatically unloads previous model on switch (--models-max 1) to prevent VRAM OOM.
set -euo pipefail

ROOT="/home/akmessi/.t3/worktrees/local-model-experimentation/handoff-fd74fab0a3f946ca89d11438227a9741"
BIN="$ROOT/build-linux/bin/llama-server"
PRESET="$ROOT/scripts/llama_models_preset.ini"
PORT="${1:-9931}"

# Safety guard: prevent OOM by refusing to stack a second llama-server on top of an existing one (13 GiB RAM host)
if pgrep -x llama-server >/dev/null 2>&1; then
    echo "WARNING: Another llama-server is already running!"
    pgrep -af llama-server || true
    echo "Close the other llama-server first (or press Ctrl+C) to avoid running out of 13 GiB system RAM."
    read -rp "Press Enter ONLY if you want to kill existing llama-server(s) and start the router, or Ctrl+C to cancel..."
    pkill -x llama-server || true
    sleep 1
fi

# Keep headless RX 6400 awake (prevents D3cold PCIe sleep when HDMI is on Vega 8)
(while true; do cat /sys/class/drm/card1/device/power_state >/dev/null 2>&1 || true; sleep 2; done) &
KA_PID=$!
trap 'kill "$KA_PID" 2>/dev/null || true' EXIT

echo "Starting custom optimized llama-server Router -> http://127.0.0.1:${PORT}"
echo "In another terminal, run: pi   (use /model or /llama to hot-swap models!)"
exec "$BIN" \
  --models-preset "$PRESET" \
  --models-max 1 \
  --host 127.0.0.1 --port "$PORT"
