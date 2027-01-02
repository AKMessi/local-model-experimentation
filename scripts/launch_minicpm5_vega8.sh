#!/usr/bin/env bash
# MiniCPM5-15B-A2.5B (Q3_K_M, 7.00 GiB) on AMD Vega 8 (Vulkan0, 8.16 GiB free)
# Verified: 15.29 tok/s (+26.3% over stock 12.11 tok/s via 16-lane DATA_A_Q3_K MoE + barrier-free mul_mat_vec_q3_k)
set -euo pipefail

LLAMA_SERVER="/home/akmessi/.t3/worktrees/local-model-experimentation/handoff-fd74fab0a3f946ca89d11438227a9741/build-linux/bin/llama-server"
MODEL="/home/akmessi/local-models/minicpm5-15b-a2.5b/MiniCPM5-15B-A2.5B-Q3_K_M.gguf"
PORT="${1:-8080}"

echo "Starting MiniCPM5-15B-A2.5B on Vega 8 (Vulkan0) -> http://127.0.0.1:${PORT}"
exec "$LLAMA_SERVER" \
  -m "$MODEL" \
  -dev Vulkan0 -ngl 99 \
  -c 8192 -fa on \
  -ctk q8_0 -ctv q8_0 \
  -b 2048 -ub 512 -np 1 \
  --host 127.0.0.1 --port "$PORT"
