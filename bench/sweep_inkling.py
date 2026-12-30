"""
Track C Breakthrough Experiment: Inkling-2-Mini (26.4B Looped Transformer MoE, UD-IQ3_XXS) + DSpark Q8_0.
Memory-safe Linux Vega 8 GTT law discovered empirically:
  - Vega 8 usable swap-free ceiling: model buffer <= 7,140 MiB (50% ttm.pages_limit = 6,690 MiB GTT + 1,535 MiB UMA).
    At 7,136 MiB (naive_contig_9rx), server ran smoothly with 4,884 MiB FreeRAM and 0 swap!
    At 7,281+ MiB, Vega 8 GTT crossed into swap thrashing during warmup.
  - RX 6400 usable zero-spill ceiling: model + DSpark <= 3,800 MiB (total <= 4,080 MiB).

Configs (ALL strictly <= 7,100 MiB Vega 8 and <= 3,800 MiB RX 6400!):
  1. [Already measured] Naive Contiguous 100% GPU (9 RX: blk.0..8 = 15/48 eff passes, 3,727 MiB RX, 7,136 MiB V8) -> 5.90/5.93/5.71 t/s
  2. Loop-Aware 8-Core + blk.0 MoE CPU (LLAMA_LOOP_CORE_FIRST=1, 8 RX: blk.6..13 = 24/48 eff passes!, 3,582 MiB RX, 6,926 MiB V8)
     (All 48 attention/KV/conv layers stay 100% on GPU; only 1x blk.0 FFN experts on CPU -> ~1 ms/tok!)
  3. Loop-Aware 7-Core + blk.0 + output 100% GPU (0 CPU layers! blk.6..12 + blk.0 + output = 3,794 MiB RX = 22/48 eff passes + lm_head; V8 = 7,069 MiB!)
  4. Loop-Aware 7-Core + DSpark Q8_0 (480.5 MiB on RX 6400!) K=2, 4, 6, 8:
     RX = blk.6..12 (3,114 MiB, 21/48 eff passes) + DSpark Q8_0 (481 MiB) = 3,595 MiB;
     V8 = 7,749 - 750 (1x blk.0,1 MoE on CPU, all attention/KV 100% GPU!) = ~7,000 MiB!
  5. Naive Contiguous 7-Core + DSpark Q8_0 K=4 (exact matched-VRAM control for DSpark!)
"""

import argparse
from pathlib import Path

from harness import RESULTS_DIR, ROOT, run_experiment
from sweep_linux import SERVER_BIN, detect_vulkan_devices

MODEL_INKLING = ROOT / "models-linux/inkling-2-mini/Inkling-2-Mini-UD-IQ3_XXS.gguf"
DSPARK_Q8 = ROOT / "models-linux/inkling-2-mini/dspark-Inkling-2-Mini-Q8_0.gguf"
OUT_INKLING = RESULTS_DIR / "linux_inkling.jsonl"


def inkling_base(ctx: int = 4096) -> list[str]:
    return [
        "-m", str(MODEL_INKLING),
        "-lm", "mmap",
        "-ngl", "99",
        "-c", str(ctx),
        "-np", "1",
        "-b", "256",
        "-ub", "128",
        "-t", "4",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-fit", "off",
        "--cache-ram", "0",
        "--no-warmup",
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["ab_core", "dspark", "ctx8k", "all"], default="all")
    args = p.parse_args()

    if not MODEL_INKLING.exists() or MODEL_INKLING.stat().st_size < 10_000_000_000:
        raise RuntimeError(f"Inkling model not ready yet: {MODEL_INKLING}")

    rx, vega = detect_vulkan_devices()

    if args.stage in ("all", "ab_core"):
        # A. Loop-Aware 8-Core (blk.6..13 on RX = 24/48 eff passes @ 128 GB/s!, 3,582 MiB RX)
        #    + ONLY 1x blk.0 MoE experts on CPU (~355 MiB) -> Vega 8 = 6,926 MiB (100% swap-free, ALL 48 KV/attn on GPU!)
        run_experiment(
            "lx_inkling_iq3xxs_loopaware_8rx_blk0moe_cpu",
            SERVER_BIN,
            inkling_base(ctx=4096) + [
                "-dev", f"{rx},{vega}", "-ts", "8,17",
                "-ot", "blk\\.0\\.ffn_.*_exps\\.=CPU",
            ],
            {"LLAMA_LOOP_CORE_FIRST": "1"},
            mode="perf",
            out_jsonl=OUT_INKLING,
        )

        # B. Exact matched control for A: Naive Contiguous 8-Layer (blk.0..7 on RX = 12/48 eff passes)
        #    Wait: blk.8..23 + output on V8 = 7,564 MiB -> offload 1x blk.18 MoE (~390 MiB) to CPU -> V8 = 7,174 MiB
        #    Even cleaner: Naive 9-Layer + blk.0 MoE CPU = blk.1..8 on RX (15/48 passes, 3,372 MiB RX), V8 = 7,136 MiB!
        #    And we already have 100% GPU Naive 9-Layer (5.90/5.93/5.71 t/s)!
        #    Now test Loop-Aware 100% GPU (0 CPU!): 7 core (blk.6..12 = 21/48) + blk.0 (1/48) + output on RX = 3,794 MiB RX, V8 = 7,069 MiB!
        run_experiment(
            "lx_inkling_iq3xxs_loopaware_7core_blk0_out_rx_100gpu",
            SERVER_BIN,
            inkling_base(ctx=4096) + [
                "-dev", f"{rx},{vega}", "-ts", "7,18",
                "-ot", f"^blk\\.0\\.={rx},^output\\.weight$={rx}",
            ],
            {"LLAMA_LOOP_CORE_FIRST": "1"},
            mode="perf",
            out_jsonl=OUT_INKLING,
        )

    if args.stage in ("all", "dspark") and DSPARK_Q8.exists():
        # C. Loop-Aware 6-Core (blk.6..11 = 2,686 MiB, 18/48 eff passes!) + DSpark Q8_0 (481 MiB + 355 MiB comp) = 3,522 MiB RX (ZERO SPILL!)
        #    4x 1-pass prelude MoE experts on CPU (blk.0..3 = 1,520 MiB, only 4/48 passes; ALL 48 attn/KV 100% GPU!)
        #    -> Vega 8 model = 6,657 MiB (+ 197 DSpark comp + 200 KV/comp = ~7,054 MiB -> >5.5 GiB FreeRAM, 100% swap-free!)
        for nmax in [2, 4, 6]:
            run_experiment(
                f"lx_inkling_iq3xxs_loopaware6_dspark_k{nmax}",
                SERVER_BIN,
                inkling_base(ctx=4096) + [
                    "-dev", f"{rx},{vega}", "-ts", "6,19",
                    "-ot", "blk\\.(?:0|1|2|3)\\.ffn_.*_exps\\.=CPU",
                    "--spec-type", "draft-dspark",
                    "-md", str(DSPARK_Q8),
                    "-devd", rx,
                    "-ngld", "99",
                    "--spec-draft-n-max", str(nmax),
                ],
                {"LLAMA_LOOP_CORE_FIRST": "1"},
                mode="perf",
                out_jsonl=OUT_INKLING,
            )

        # D. Naive Contiguous 6-Layer (blk.0..5 = 2,445 MiB, only 6/48 eff passes!) + DSpark Q8_0 K=4 (3x less RX work — exact A/B!)
        #    4x 1-pass exit MoE experts on CPU (blk.18..21 = ~1,680 MiB) -> Vega 8 model = ~6,738 MiB (100% swap-free!)
        run_experiment(
            "lx_inkling_iq3xxs_naive6_dspark_k4",
            SERVER_BIN,
            inkling_base(ctx=4096) + [
                "-dev", f"{rx},{vega}", "-ts", "6,19",
                "-ot", "blk\\.(?:18|19|20|21)\\.ffn_.*_exps\\.=CPU",
                "--spec-type", "draft-dspark",
                "-md", str(DSPARK_Q8),
                "-devd", rx,
                "-ngld", "99",
                "--spec-draft-n-max", "4",
            ],
            {"LLAMA_LOOP_CORE_FIRST": "0"},
            mode="perf",
            out_jsonl=OUT_INKLING,
        )

    if args.stage in ("all", "ctx8k"):
        # E. Verify -c 8192 on our Loop-Aware 8-Core champion (V8 = 6,926 MiB + ~140 MiB KV = ~7,066 MiB, 100% swap-free!)
        run_experiment(
            "lx_inkling_iq3xxs_loopaware_8rx_blk0moe_cpu_c8k",
            SERVER_BIN,
            inkling_base(ctx=8192) + [
                "-dev", f"{rx},{vega}", "-ts", "8,17",
                "-ot", "blk\\.0\\.ffn_.*_exps\\.=CPU",
            ],
            {"LLAMA_LOOP_CORE_FIRST": "1"},
            mode="perf",
            out_jsonl=OUT_INKLING,
        )


if __name__ == "__main__":
    main()
