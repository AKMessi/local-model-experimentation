"""
Linux 12-Task Head-to-Head Auto-Graded Quality x Wall-Clock Evaluation Gauntlet.
Exact parity with Windows Phase 4 (--reasoning-budget 768 / 512, temperature=0.6, max_tokens_eval=1536;
Muse-Glimmer uses --reasoning-effort low --reasoning-budget 384) so Windows vs Linux speedups and
cross-architecture quality (Qwen4-55.5B vs Inkling-2-Mini 26.4B-Looped vs Muse-Glimmer-30B + DFlash-2)
are 100% apples-to-apples comparable.
"""

import argparse
from pathlib import Path

from harness import RESULTS_DIR, ROOT, run_experiment
from sweep_linux import (
    DFLASH2_Q3,
    MODEL_MUSE,
    MODEL_Q4_IQ1M,
    MODEL_Q4_IQ2XXS,
    SERVER_BIN,
    detect_vulkan_devices,
    muse_base,
    qwen4_base,
)

MODEL_INKLING = str(ROOT / "models-linux/inkling-2-mini/Inkling-2-Mini-UD-IQ3_XXS.gguf")
OUT_EVAL = RESULTS_DIR / "linux_eval_gauntlet.jsonl"


def run_inkling_eval(rx: str, vega: str):
    # Core-10 at -c 8192 on 100% GPU 9rx+15v8 (5.93 t/s, 7 splits)
    run_experiment(
        "lx_eval_inkling_iq3xxs_core10",
        SERVER_BIN,
        [
            "-m", MODEL_INKLING,
            "-lm", "mmap", "-ngl", "99", "-c", "8192", "-np", "1",
            "-b", "256", "-ub", "128", "-t", "4", "-fa", "on",
            "-ctk", "q8_0", "-ctv", "q8_0", "-fit", "off", "--cache-ram", "0", "--no-warmup",
            "--reasoning-budget", "768",
            "-dev", f"{rx},{vega}", "-ts", "9,16",
        ],
        {"LLAMA_LOOP_CORE_FIRST": "0"},
        mode="eval",
        max_tokens_eval=1536,
        temperature=0.6,
        task_filter="!longctx_",
        out_jsonl=OUT_EVAL,
    )
    # 10.6K Long-Context (2 tasks) at -c 12288 on Loop-Aware 8-Core + blk.0 MoE CPU (26.5 t/s pp, 6.2 GiB FreeRAM!)
    run_experiment(
        "lx_eval_inkling_iq3xxs_longctx10k",
        SERVER_BIN,
        [
            "-m", MODEL_INKLING,
            "-lm", "mmap", "-ngl", "99", "-c", "12288", "-np", "1",
            "-b", "256", "-ub", "128", "-t", "4", "-fa", "on",
            "-ctk", "q8_0", "-ctv", "q8_0", "-fit", "off", "--cache-ram", "0", "--no-warmup",
            "--reasoning-budget", "512",
            "-dev", f"{rx},{vega}", "-ts", "8,17",
            "-ot", "blk\\.0\\.ffn_.*_exps\\.=CPU",
        ],
        {"LLAMA_LOOP_CORE_FIRST": "1"},
        mode="eval",
        max_tokens_eval=1536,
        temperature=0.6,
        task_filter="longctx_",
        out_jsonl=OUT_EVAL,
    )


def run_qwen4_iq1m_eval(rx: str, vega: str, ub: int = 256):
    # All 12 tasks in one clean pass at -c 16384 using 12 RX + ^output$ + 28 V8 (proven ZERO RX spill even at 32K: 11.89 t/s tg, 74.25 t/s pp, 6.0+ GiB FreeRAM!)
    run_experiment(
        "lx_eval_qwen4_iq1m_100gpu_all12",
        SERVER_BIN,
        qwen4_base(MODEL_Q4_IQ1M, ctx=16384, load_mode="mmap", ub=ub) + [
            "--no-warmup",
            "--reasoning-budget", "768",
            "-dev", f"{rx},{vega}", "-ts", "12,28",
            "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,^output\\.weight$={rx}",
        ],
        {},
        mode="eval",
        max_tokens_eval=1536,
        temperature=0.6,
        out_jsonl=OUT_EVAL,
    )


def run_qwen4_iq2xxs_eval(rx: str, vega: str, ub: int = 256):
    # All 12 tasks in one clean pass at -c 16384 (100% GPU: 12 RX + ^output$ + 28 V8, 5.3 GiB FreeRAM, 11.28 t/s tg, 61.84 t/s pp!)
    run_experiment(
        "lx_eval_qwen4_iq2xxs_100gpu_all12",
        SERVER_BIN,
        qwen4_base(MODEL_Q4_IQ2XXS, ctx=16384, load_mode="mmap", ub=ub) + [
            "--no-warmup",
            "--reasoning-budget", "768",
            "-dev", f"{rx},{vega}", "-ts", "12,28",
            "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,^output\\.weight$={rx}",
        ],
        {},
        mode="eval",
        max_tokens_eval=1536,
        temperature=0.6,
        out_jsonl=OUT_EVAL,
    )


def run_muse_eval(rx: str, vega: str, dflash_k: int = 4):
    # Core-10 at -c 4096 on 100%-GPU Muse-Glimmer-30B + DFlash-2 Q3_K_S K=4 (all Core-10 prompts <500t + <=1536t = <2100t, proven 5.7 GiB FreeRAM!)
    extra = [
        "--no-warmup",
        "--reasoning-effort", "low",
        "--reasoning-budget", "384",
    ]
    if dflash_k > 0:
        tag = f"lx_eval_muse30b_dflash2_q3_k{dflash_k}_core10"
        extra += [
            "-dev", f"{rx},{vega}", "-ts", "14,38",
            "--spec-type", "draft-dflash2",
            "-md", DFLASH2_Q3,
            "-devd", rx,
            "-ngld", "99",
            "--spec-draft-n-max", str(dflash_k),
        ]
    else:
        tag = "lx_eval_muse30b_raw_100gpu_core10"
        extra += [
            "-dev", f"{rx},{vega}", "-ts", "18,34",
            "-ot", f"^output\\.weight$={rx}",
        ]
    run_experiment(
        tag,
        SERVER_BIN,
        muse_base(ctx=4096) + extra,
        {},
        mode="eval",
        max_tokens_eval=1536,
        temperature=0.6,
        task_filter="!longctx_",
        out_jsonl=OUT_EVAL,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        choices=["inkling", "qwen4_iq1m", "qwen4_iq2xxs", "muse", "all"],
        default="all",
    )
    p.add_argument("--ub", type=int, default=256)
    p.add_argument("--muse-k", type=int, default=4)
    args = p.parse_args()
    rx, vega = detect_vulkan_devices()
    if args.stage in ("inkling", "all"):
        run_inkling_eval(rx, vega)
    if args.stage in ("qwen4_iq1m", "all"):
        run_qwen4_iq1m_eval(rx, vega, ub=args.ub)
    if args.stage in ("qwen4_iq2xxs", "all"):
        run_qwen4_iq2xxs_eval(rx, vega, ub=args.ub)
    if args.stage in ("muse", "all"):
        run_muse_eval(rx, vega, dflash_k=args.muse_k)


if __name__ == "__main__":
    main()
