#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/akmessi/.t3/worktrees/local-model-experimentation/handoff-fd74fab0a3f946ca89d11438227a9741"
BIN="$ROOT/build-linux/bin/llama-server"
MODEL="/home/akmessi/local-models/bienenelfe-mini/Bienenelfe-Mini-IQ4_XS.gguf"
PORT="${1:-8081}"

if [ ! -f "$MODEL" ]; then
    echo "ERROR: Model not found at: $MODEL"
    read -rp "Press Enter to close..."
    exit 1
fi

# Open browser once server is healthy
(for _ in $(seq 1 60); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        xdg-open "http://127.0.0.1:$PORT" >/dev/null 2>&1 || true
        break
    fi
    sleep 0.5
done) &

echo "Starting Bienenelfe-Mini-IQ4_XS (11.9B, 4-bit) on Vega 8 iGPU (Vulkan0) -> http://127.0.0.1:$PORT"
exec "$BIN" \
    -m "$MODEL" \
    -dev Vulkan0 -ngl 99 -fa on -np 1 \
    -c 8192 -b 2048 -ub 512 \
    --host 127.0.0.1 --port "$PORT"
