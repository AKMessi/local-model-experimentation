#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/akmessi/.t3/worktrees/local-model-experimentation/handoff-fd74fab0a3f946ca89d11438227a9741"
BIN="$ROOT/build-linux/bin/llama-server"
MODEL="/home/akmessi/local-models/gemma4-e2b/gemma-4-E2B-it-UD-Q4_K_XL.gguf"
DRAFT="/home/akmessi/local-models/gemma4-e2b/mtp-gemma-4-E2B-it-Q8_0.gguf"
PORT="${1:-8080}"

(while true; do cat /sys/class/drm/card1/device/power_state >/dev/null 2>&1 || true; sleep 2; done) &
KA_PID=$!
trap 'kill "$KA_PID" 2>/dev/null || true' EXIT

(for _ in $(seq 1 60); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        xdg-open "http://127.0.0.1:$PORT" >/dev/null 2>&1 || true
        break
    fi
    sleep 0.5
done) &

echo "Starting Gemma-4-E2B-it + MTP Q8_0 (n_max=2, 16K ctx) on RX 6400 (Vulkan1) -> http://127.0.0.1:$PORT"
exec "$BIN" \
    -m "$MODEL" \
    -md "$DRAFT" \
    -dev Vulkan1 -devd Vulkan1 -ngl 99 -ngld 99 -fa on -np 1 \
    -c 16384 -b 2048 -ub 512 \
    --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 1 \
    --host 127.0.0.1 --port "$PORT"
