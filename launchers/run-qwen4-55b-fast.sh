#!/usr/bin/env bash
# Everyday Speed & 32K Long-Context Champion (Linux 100% Dual-Vulkan GPU):
#   Qwen4-35B-A3B UD-IQ1_M (55.5B total: 35B MoE + 20.5B IQ4_NL NVMe Engram)
#   Verified on Ubuntu 26.04 Mesa RADV (RX 6400 headless + Vega 8 HDMI):
#     - 8K (-c 8192, -ts 13,27): 12.20 tok/s decode, 75.76 tok/s prefill, 6.56 GiB free RAM
#     - 32K (-c 32768, -ts 12,28): 11.89 tok/s decode, 74.25 tok/s prefill, 6.00 GiB free RAM
#   Usage:
#     ./launchers/run-qwen4-55b-fast.sh           # Default: 16K ctx, port 8080
#     CTX=32768 PORT=8080 ./launchers/run-qwen4-55b-fast.sh
set -euo pipefail
source "$(dirname "$0")/_linux_common.sh"

ensure_mounts
detect_vulkan_pair

CTX="${CTX:-8192}"
PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
LOAD_MODE="${LOAD_MODE:-dio}"

# 13 RX layers fit spill-free at 8K; 12 RX layers stay 100% spill-free up to 32K!
if [ "$CTX" -le 8192 ]; then
    TS="13,27"
else
    TS="12,28"
fi

MODEL="$SATA_MOUNT/models/qwen4-35b-a3b/UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf"
ENGRAM="$NVME_MOUNT/models/qwen4-engram/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"

echo "[launcher] Starting Qwen4-55.5B UD-IQ1_M (100% GPU, -ts $TS, -c $CTX, -lm $LOAD_MODE) on http://$HOST:$PORT"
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
    -ts "$TS" \
    -ot "per_layer_token_embd=CPU,blk\.40\.=CPU,^output\.weight$=${RX_DEV}" \
    "$@"
