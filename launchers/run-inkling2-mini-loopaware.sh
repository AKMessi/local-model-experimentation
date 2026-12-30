#!/usr/bin/env bash
# Track C Looped Transformer MoE Server (Linux Dual-Vulkan + Patched inkling2_loop layer_reuse):
#   Inkling-2-Mini UD-IQ3_XXS (26.4B, 24 physical layers -> 48 effective layers via 3x middle loop)
#   Modes:
#     MODE=loopaware (default): LLAMA_LOOP_CORE_FIRST=1 (8 looped core layers blk.6..13 = 24/48 passes on RX 6400,
#       only 1x blk.0 MoE experts on CPU) -> 5.8-6.2 GiB free RAM, supports up to -c 12288, 26.5 tok/s pp / 5.4 tok/s tg.
#     MODE=100gpu: 100% GPU 9 RX + 15 Vega 8 (7 splits, -c 4096 max on 13.6 GiB RAM) -> 5.93 tok/s tg.
set -euo pipefail
source "$(dirname "$0")/_linux_common.sh"

detect_vulkan_pair

MODE="${MODE:-loopaware}"
PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
LOAD_MODE="${LOAD_MODE:-dio}"
MODEL="$ROOT_DIR/models-linux/inkling-2-mini/Inkling-2-Mini-UD-IQ3_XXS.gguf"

if [ "$MODE" = "100gpu" ]; then
    CTX="${CTX:-4096}"
    echo "[launcher] Starting Inkling-2-Mini (100% GPU, 9 RX + 15 Vega 8, -c $CTX) on http://$HOST:$PORT"
    exec_in_safe_scope env LLAMA_LOOP_CORE_FIRST=0 "$SERVER_BIN" \
        --host "$HOST" --port "$PORT" \
        -m "$MODEL" \
        -lm "$LOAD_MODE" -ngl 99 -c "$CTX" -np 1 \
        -b 256 -ub 128 -t 4 -fa on \
        -ctk q8_0 -ctv q8_0 -fit off --cache-ram 0 --no-warmup \
        -dev "${RX_DEV},${VEGA_DEV}" -ts 9,16 \
        "$@"
else
    CTX="${CTX:-8192}"
    echo "[launcher] Starting Inkling-2-Mini (LLAMA_LOOP_CORE_FIRST=1, 8 core RX + blk.0 MoE CPU, -c $CTX) on http://$HOST:$PORT"
    exec_in_safe_scope env LLAMA_LOOP_CORE_FIRST=1 "$SERVER_BIN" \
        --host "$HOST" --port "$PORT" \
        -m "$MODEL" \
        -lm "$LOAD_MODE" -ngl 99 -c "$CTX" -np 1 \
        -b 256 -ub 128 -t 4 -fa on \
        -ctk q8_0 -ctv q8_0 -fit off --cache-ram 0 --no-warmup \
        -dev "${RX_DEV},${VEGA_DEV}" -ts 8,17 \
        -ot 'blk\.0\.ffn_.*_exps\.=CPU' \
        "$@"
fi
