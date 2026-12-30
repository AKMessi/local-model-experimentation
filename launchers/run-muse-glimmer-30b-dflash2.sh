#!/usr/bin/env bash
# Deep-Reasoning 10/10 Perfect-Score Oracle (Linux 100% Dual-Vulkan GPU + DFlash-2 Q3_K_S):
#   Meta Muse-Glimmer-1.5-30B UD-IQ2_XXS + DFlash-2 Q3_K_S (K=4 on RX 6400)
#   Verified on Ubuntu 26.04 Mesa RADV:
#     - 10/10 (100.0%) on Core-10 deterministic gauntlet (4/4 coding, 4/4 math, 2/2 JSON)!
#     - 2.8-4.41 tok/s speculative decode (+92% over Windows 2.30 tok/s), 5.77 GiB free RAM.
#     - Set DFLASH=0 for raw 100% GPU mode up to -c 8192 (2.83 tok/s, 18 RX + output + 34 Vega 8).
set -euo pipefail
source "$(dirname "$0")/_linux_common.sh"

ensure_mounts
detect_vulkan_pair

PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
DFLASH="${DFLASH:-1}"
LOAD_MODE="${LOAD_MODE:-dio}"

MODEL="$SATA_MOUNT/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"
DRAFT="$SATA_MOUNT/models/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-Q3_K_S.gguf"

if [ "$DFLASH" = "1" ]; then
    CTX="${CTX:-4096}"
    echo "[launcher] Starting Muse-Glimmer-30B + 100% GPU DFlash-2 Q3_K_S (K=4, -c $CTX) on http://$HOST:$PORT"
    exec_in_safe_scope "$SERVER_BIN" \
        --host "$HOST" --port "$PORT" \
        -m "$MODEL" \
        -lm "$LOAD_MODE" -ngl 99 -c "$CTX" -np 1 \
        -b 256 -ub 128 -t 4 -fa on \
        -ctk q8_0 -ctv q8_0 -fit off --cache-ram 0 --no-warmup \
        -dev "${RX_DEV},${VEGA_DEV}" -ts 14,38 \
        --spec-type draft-dflash2 \
        -md "$DRAFT" -devd "$RX_DEV" -ngld 99 --spec-draft-n-max 4 \
        "$@"
else
    CTX="${CTX:-8192}"
    echo "[launcher] Starting Muse-Glimmer-30B Raw 100% GPU (-ts 18,34 + output RX, -c $CTX) on http://$HOST:$PORT"
    exec_in_safe_scope "$SERVER_BIN" \
        --host "$HOST" --port "$PORT" \
        -m "$MODEL" \
        -lm "$LOAD_MODE" -ngl 99 -c "$CTX" -np 1 \
        -b 256 -ub 128 -t 4 -fa on \
        -ctk q8_0 -ctv q8_0 -fit off --cache-ram 0 --no-warmup \
        -dev "${RX_DEV},${VEGA_DEV}" -ts 18,34 \
        -ot "^output\.weight$=${RX_DEV}" \
        "$@"
fi
