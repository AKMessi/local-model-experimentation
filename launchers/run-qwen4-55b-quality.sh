#!/usr/bin/env bash
# Higher-Precision 55.5B Server (Linux 100% Dual-Vulkan GPU):
#   Qwen4-35B-A3B UD-IQ2_XXS (55.5B total: 35B MoE + 20.5B IQ4_NL NVMe Engram)
#   Verified on Ubuntu 26.04 Mesa RADV:
#     - 8K-16K (-ts 12,28): 11.28-11.65 tok/s decode, 61.84-62.5 tok/s prefill, 5.3-5.7 GiB free RAM
set -euo pipefail
source "$(dirname "$0")/_linux_common.sh"

ensure_mounts
detect_vulkan_pair

CTX="${CTX:-8192}"
PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
LOAD_MODE="${LOAD_MODE:-dio}"

MODEL="$SATA_MOUNT/models/qwen4-35b-a3b/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
ENGRAM="$NVME_MOUNT/models/qwen4-engram/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"

echo "[launcher] Starting Qwen4-55.5B UD-IQ2_XXS (100% GPU, -ts 12,28, -c $CTX, -lm $LOAD_MODE) on http://$HOST:$PORT"
exec_in_safe_scope "$SERVER_BIN" \
    --host "$HOST" --port "$PORT" \
    -m "$MODEL" \
    --ple "$ENGRAM" \
    -lzm on \
    -lm "$LOAD_MODE" \
    -ngl 99 \
    -c "$CTX" \
    -np 1 \
    -b 256 -ub 256 \
    -t 4 \
    -fa on \
    -ctk q8_0 -ctv q8_0 \
    -fit off \
    --cache-ram 0 \
    --no-warmup \
    -dev "${RX_DEV},${VEGA_DEV}" \
    -ts 12,28 \
    -ot "per_layer_token_embd=CPU,blk\.40\.=CPU,^output\.weight$=${RX_DEV}" \
    "$@"
