#!/usr/bin/env bash
# LFM2.5-24B-A2B (UD-IQ2_M, 7.02 GiB) on AMD Vega 8 (Vulkan0, 8.16 GiB free)
# Verified: 21.50 tok/s (+39.3% over stock 15.43 tok/s via 16-lane IQ2_XXS + IQ3_XXS + IQ4_XS MoE kernels)
set -euo pipefail

LLAMA_SERVER="/home/akmessi/.t3/worktrees/local-model-experimentation/handoff-fd74fab0a3f946ca89d11438227a9741/build-linux/bin/llama-server"
MODEL="/home/akmessi/local-models/lfm25-24b-a2b/LFM2.5-24B-A2B-UD-IQ2_M.gguf"
PORT="${1:-8080}"

echo "Starting LFM2.5-24B-A2B on Vega 8 (Vulkan0) -> http://127.0.0.1:${PORT}"
exec "$LLAMA_SERVER" \
  -m "$MODEL" \
  -dev Vulkan0 -ngl 99 \
  -c 8192 -fa on \
  -ctk q8_0 -ctv q8_0 \
  -b 2048 -ub 512 -np 1 \
  --host 127.0.0.1 --port "$PORT"
