"""
Linux Hardware Ceiling Extensions:
  1. Muse-Glimmer-1.5-30B + 100%-GPU DFlash-2 Q3_K_S (14 RX + 38 Vega 8):
     Already hit 3.78 t/s (K=2, 100% acc) and 4.41 t/s (K=4, 92.6% acc) on filled_1k!
     Push to K=6 and K=8 (and test -c 8192) to see if 30B dense breaks 5.0+ tok/s!
  2. Qwen4-35B-A3B UD-IQ1_M 100%-GPU (13 RX + ^output$ + 27 Vega 8, 4 splits):
     - Push microbatch -ub 256 and -ub 512 (already 56.87 t/s pp @ ub=128 — can we hit 70+ t/s pp?)
     - Push 100%-GPU long context: -c 16384 and -c 32768 (verify zero GTT spill & flat GDN/QSA speed!)
  3. Qwen4-35B-A3B UD-IQ2_XXS 100%-GPU (12 RX + ^output$ + 28 Vega 8):
     - Test -ub 256 and -c 16384 (100% GPU higher-precision long-context ceiling!)
"""

import argparse

from harness import RESULTS_DIR, ROOT, run_experiment
from sweep_linux import (
    DFLASH2_Q3,
    MODEL_Q4_IQ1M,
    MODEL_Q4_IQ2XXS,
    SERVER_BIN,
    detect_vulkan_devices,
    muse_base,
    qwen4_base,
)

OUT_CEIL = RESULTS_DIR / "linux_ceilings.jsonl"


def run_muse_ceilings(rx: str, vega: str):
    # Muse-Glimmer-30B + DFlash-2 Q3_K_S on RX 6400 (14 RX + 38 Vega 8): K=6 and K=8!
    for nmax in [6, 8]:
        run_experiment(
            f"lx_mg30b_100gpu_dflash2_q3_rx_k{nmax}",
            SERVER_BIN,
            muse_base(ctx=4096) + [
                "--no-warmup",
                "-dev", f"{rx},{vega}", "-ts", "14,38",
                "--spec-type", "draft-dflash2",
                "-md", DFLASH2_Q3,
                "-devd", rx,
                "-ngld", "99",
                "--spec-draft-n-max", str(nmax),
            ],
            {},
            mode="perf",
            out_jsonl=OUT_CEIL,
        )

    # Also test Muse-Glimmer-30B + DFlash-2 Q3_K_S K=4 at -c 8192 (needed for Core-10 eval!)
    run_experiment(
        "lx_mg30b_100gpu_dflash2_q3_rx_k4_c8k",
        SERVER_BIN,
        muse_base(ctx=8192) + [
            "--no-warmup",
            "-dev", f"{rx},{vega}", "-ts", "14,38",
            "--spec-type", "draft-dflash2",
            "-md", DFLASH2_Q3,
            "-devd", rx,
            "-ngld", "99",
            "--spec-draft-n-max", "4",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_CEIL,
    )


def run_qwen4_ceilings(rx: str, vega: str):
    # 1. Qwen4 UD-IQ1_M 100% GPU: -b 512 -ub 512 (b256_ub256 already hit 75.76 t/s pp / 12.20 t/s tg!)
    args = qwen4_base(MODEL_Q4_IQ1M, ctx=8192, load_mode="mmap", ub=512)
    idx = args.index("-b")
    args[idx + 1] = "512"
    run_experiment(
        "lx_q4_iq1m_100gpu_13rx_out_27v8_b512_ub512",
        SERVER_BIN,
        args + [
            "--no-warmup",
            "-dev", f"{rx},{vega}", "-ts", "13,27",
            "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,^output\\.weight$={rx}",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_CEIL,
    )

    # 2. Qwen4 UD-IQ1_M 100% GPU Long Context: -c 16384 (13 RX + ^output$ + 27 V8) and -c 32768 (12 RX + ^output$ + 28 V8)
    run_experiment(
        "lx_q4_iq1m_100gpu_13rx_out_27v8_c16k",
        SERVER_BIN,
        qwen4_base(MODEL_Q4_IQ1M, ctx=16384, load_mode="mmap", ub=256) + [
            "--no-warmup",
            "-dev", f"{rx},{vega}", "-ts", "13,27",
            "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,^output\\.weight$={rx}",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_CEIL,
    )

    run_experiment(
        "lx_q4_iq1m_100gpu_12rx_out_28v8_c32k",
        SERVER_BIN,
        qwen4_base(MODEL_Q4_IQ1M, ctx=32768, load_mode="mmap", ub=256) + [
            "--no-warmup",
            "-dev", f"{rx},{vega}", "-ts", "12,28",
            "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,^output\\.weight$={rx}",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_CEIL,
    )

    # 3. Qwen4 UD-IQ2_XXS 100% GPU: -c 16384 with -ub 256 (12 RX + ^output$ + 28 V8 — proven 5.67 GiB FreeRAM, only +85 MiB KV for 16K!)
    run_experiment(
        "lx_q4_iq2xxs_100gpu_12rx_out_28v8_c16k",
        SERVER_BIN,
        qwen4_base(MODEL_Q4_IQ2XXS, ctx=16384, load_mode="mmap", ub=256) + [
            "-dev", f"{rx},{vega}", "-ts", "12,28",
            "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,^output\\.weight$={rx}",
            "--no-warmup",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_CEIL,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["muse", "qwen4", "all"], default="all")
    args = p.parse_args()
    rx, vega = detect_vulkan_devices()
    if args.stage in ("muse", "all"):
        run_muse_ceilings(rx, vega)
    if args.stage in ("qwen4", "all"):
        run_qwen4_ceilings(rx, vega)


if __name__ == "__main__":
    main()
