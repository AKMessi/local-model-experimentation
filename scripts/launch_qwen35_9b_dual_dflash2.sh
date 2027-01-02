#!/usr/bin/env bash
# Qwen3.5-9B (Q4_K_M, 5.29 GiB) + DFlash2 (Q4_K_M, 827 MiB) — Dual-GPU (RX 6400 + Vega 8)
# Verified: 11.80 tok/s (code) / 13.00 tok/s (thinking) — +96% vs Vega 8 alone (6.62 tok/s), 4.6x vs RX 6400 alone (2.84 tok/s)
# Memory: RX 6400 = 3,771 / 4,080 MiB (0 spill), Vega 8 = ~3,550 / 8,357 MiB
set -euo pipefail

LLAMA_SERVER="/home/akmessi/.t3/worktrees/local-model-experimentation/handoff-fd74fab0a3f946ca89d11438227a9741/build-linux/bin/llama-server"
MODEL="/home/akmessi/local-models/qwen35-9b/Qwen3.5-9B-Q4_K_M.gguf"
DRAFT="/home/akmessi/local-models/qwen35-9b/qwen3.5-9b-dflash2-Q4_K_M.gguf"
PORT="${1:-8080}"

# Keep headless RX 6400 awake (prevents D3cold PCIe sleep)
(while true; do cat /sys/class/drm/card1/device/power_state >/dev/null 2>&1 || true; sleep 2; done) &
KEEPALIVE_PID=$!
trap 'kill "$KEEPALIVE_PID" 2>/dev/null || true' EXIT

echo "Starting Qwen3.5-9B + DFlash2 on Dual-GPU (RX 6400 + Vega 8) -> http://127.0.0.1:${PORT}"
exec "$LLAMA_SERVER" \
  -m "$MODEL" \
  -md "$DRAFT" \
  -dev Vulkan1,Vulkan0 -ts 3.8,1.2 \
  -devd Vulkan0 \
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
