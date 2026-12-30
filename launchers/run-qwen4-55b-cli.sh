#!/usr/bin/env bash
# Interactive CLI for Everyday 55.5B Champion (Linux 100% Dual-Vulkan GPU):
#   Qwen4-35B-A3B UD-IQ1_M (55.5B total: 35B MoE + 20.5B IQ4_NL NVMe Engram)
#   12.20 tok/s decode, 75.76 tok/s prefill, 16K ctx default (CTX=32768 supported!)
set -euo pipefail
source "$(dirname "$0")/_linux_common.sh"

ensure_mounts
detect_vulkan_pair

CTX="${CTX:-8192}"
LOAD_MODE="${LOAD_MODE:-dio}"
if [ "$CTX" -le 8192 ]; then
    TS="13,27"
else
    TS="12,28"
fi

MODEL="$SATA_MOUNT/models/qwen4-35b-a3b/UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf"
ENGRAM="$NVME_MOUNT/models/qwen4-engram/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"

echo "[launcher] Launching Qwen4-55.5B UD-IQ1_M CLI (100% GPU, -ts $TS, -c $CTX, -lm $LOAD_MODE)"
exec_in_safe_scope "$CLI_BIN" \
    -m "$MODEL" \
    --ple "$ENGRAM" \
    -lzm on \
    -lm "$LOAD_MODE" \
    -ngl 99 \
    -c "$CTX" \
    -b 256 -ub 256 \
    -t 4 \
    -fa on \
    -ctk q8_0 -ctv q8_0 \
    -fit off \
    -dev "${RX_DEV},${VEGA_DEV}" \
    -ts "$TS" \
    -ot "per_layer_token_embd=CPU,blk\.40\.=CPU,^output\.weight$=${RX_DEV}" \
    "$@"
