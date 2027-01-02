#!/usr/bin/env bash
# Qwen3.5-4B (Q4_K_M) + DFlash2 (Q4_K_M) on AMD RX 6400 (Vulkan1)
# Verified: 37.4-57.3 tok/s (+46% to +61% vs 35.6 tok/s base), 3,682 / 4,080 MiB VRAM, 0 GTT spill
# (Fits 100% in 4 GB VRAM thanks to our -425 MiB DFlash2 graph_reserve fix!)
set -euo pipefail

LLAMA_SERVER="/home/akmessi/.t3/worktrees/local-model-experimentation/handoff-fd74fab0a3f946ca89d11438227a9741/build-linux/bin/llama-server"
MODEL="/home/akmessi/local-models/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf"
DRAFT="/home/akmessi/local-models/qwen35-4b/qwen3.5-4b-dflash2-Q4_K_M.gguf"
PORT="${1:-8080}"

# Keep headless RX 6400 awake (prevents D3cold PCIe sleep)
(while true; do cat /sys/class/drm/card1/device/power_state >/dev/null 2>&1 || true; sleep 2; done) &
KEEPALIVE_PID=$!
trap 'kill "$KEEPALIVE_PID" 2>/dev/null || true' EXIT

echo "Starting Qwen3.5-4B + DFlash2 on RX 6400 (Vulkan1) -> http://127.0.0.1:${PORT}"
exec "$LLAMA_SERVER" \
  -m "$MODEL" \
  -md "$DRAFT" \
  -dev Vulkan1 -devd Vulkan1 \
  -ngl 99 -ngld 99 \
  -c 16384 -fa on \
  -ctk q8_0 -ctv q8_0 \
  -ctkd q8_0 -ctvd q8_0 \
  -b 2048 -ub 512 -np 1 \
  --spec-type draft-dflash2 \
  --spec-draft-n-max 3 \
  --spec-draft-p-min 0 \
  --temp 0.6 --top-p 0.95 --top-k 20 --presence-penalty 1.5 \
  --host 127.0.0.1 --port "$PORT"
