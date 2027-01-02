#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/akmessi/.t3/worktrees/local-model-experimentation/handoff-fd74fab0a3f946ca89d11438227a9741"
BIN="$ROOT/build-linux/bin/llama-server"
MODEL="/run/media/akmessi/New Volume/models/ling-3.0/Ling-3.0-tiny-IQ3_XXS.gguf"
DRAFT="/run/media/akmessi/New Volume/models/ling-3.0/Ling-3.0-tiny-UBTree-dflash-q8_0.gguf"
PORT="${1:-8080}"

if [ ! -f "$MODEL" ] || [ ! -f "$DRAFT" ]; then
    echo "ERROR: Ling-3.0 or UBTree-DFlash GGUF not found under /run/media/akmessi/New Volume/models/ling-3.0/"
    read -rp "Press Enter to close..."
    exit 1
fi

# Keep headless RX 6400 awake (prevents D3cold sleep when HDMI is on Vega 8)
(while true; do cat /sys/class/drm/card1/device/power_state >/dev/null 2>&1 || true; sleep 2; done) &
KA_PID=$!
trap 'kill "$KA_PID" 2>/dev/null || true' EXIT

# Open browser once server is healthy
(for _ in $(seq 1 60); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        xdg-open "http://127.0.0.1:$PORT" >/dev/null 2>&1 || true
        break
    fi
    sleep 0.5
done) &

echo "Starting Ling-3.0-tiny + UBTree-DFlash (n_max=3) on RX 6400 (Vulkan1) -> http://127.0.0.1:$PORT"
exec "$BIN" \
    -m "$MODEL" \
    -md "$DRAFT" \
    -dev Vulkan1 -devd Vulkan1 -ngl 99 -ngld 99 -fa on -np 1 \
    -c 8192 -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 -b 2048 -ub 512 \
    --spec-type draft-dflash --spec-draft-n-max 3 --spec-draft-n-min 1 \
    --host 127.0.0.1 --port "$PORT"
