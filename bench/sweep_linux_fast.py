"""
Linux Mesa RADV Low-Split 100% GPU Breakthrough Sprint v2:
  - Fixed MTP placement: keep blk.40 on Vega 8 (its native assigned device under -ts 13,27)
    so MTP draft + target have ZERO cross-GPU KV/weight ping-pong!
  - Full 4-split 100% GPU DFlash (219 MiB on RX 6400)
  - Full 4-split 100% GPU UD-IQ2_XXS (11.55 GiB, ZERO CPU layers!) + MTP K=1/K=2
  - RADV 66-split fix probe: GGML_VK_ALLOW_GRAPHICS_QUEUE=1 and GGML_VK_DISABLE_ASYNC=1
"""

import argparse
import json
from harness import RESULTS_DIR, run_experiment
from sweep_linux import (
    DFLASH_Q4,
    MODEL_Q4_IQ1M,
    MODEL_Q4_IQ2XXS,
    SERVER_BIN,
    detect_vulkan_devices,
    layer_regex,
    qwen4_base,
)

OUT_FAST = RESULTS_DIR / "linux_qwen4_fast.jsonl"


def done_names() -> set[str]:
    if not OUT_FAST.exists():
        return set()
    s = set()
    for line in OUT_FAST.read_text().splitlines():
        try:
            r = json.loads(line)
            if r.get("status") == "ok":
                s.add(r["name"])
        except Exception:
            pass
    return s


def maybe_run(name: str, *args, **kwargs):
    if name in done_names():
        print(f"SKIP (already ok): {name}", flush=True)
        return
    run_experiment(name, *args, **kwargs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["all", "iq1m", "iq2xxs", "radv_fix"], default="all")
    args = p.parse_args()
    rx, vega = detect_vulkan_devices()

    if args.part in ("all", "iq1m"):
        # 1. Fixed MTP: blk.40 stays natively on Vega 8 (ZERO ping-pong splits!), RX keeps full 13 layers + ^output.weight$!
        #    Use -lm mmap when Vega 8 >= 6.8 GiB to avoid -lm dio's 1.8 GiB staging RAM spike.
        for nmax in [1, 2]:
            maybe_run(
                f"lx_q4_iq1m_contig_13rx_out_mtpv8_k{nmax}",
                SERVER_BIN,
                qwen4_base(MODEL_Q4_IQ1M, load_mode="mmap") + [
                    "-dev", f"{rx},{vega}", "-ts", "13,27",
                    "-ot", f"per_layer_token_embd=CPU,^output\\.weight$={rx}",
                    "--spec-type", "draft-mtp",
                    "--spec-draft-n-max", str(nmax),
                ],
                {},
                mode="perf",
                out_jsonl=OUT_FAST,
            )

        # 2. 4-split 100% GPU + External 219 MiB DFlash on RX 6400 (K=2, K=4)
        for nmax in [2, 4]:
            maybe_run(
                f"lx_q4_iq1m_contig_12rx_out_dflash_k{nmax}",
                SERVER_BIN,
                qwen4_base(MODEL_Q4_IQ1M, load_mode="mmap") + [
                    "-dev", f"{rx},{vega}", "-ts", "12,28",
                    "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,^output\\.weight$={rx}",
                    "--spec-type", "draft-dflash",
                    "-md", DFLASH_Q4,
                    "-devd", rx,
                    "-ngld", "99",
                    "--spec-draft-n-max", str(nmax),
                ],
                {},
                mode="perf",
                out_jsonl=OUT_FAST,
            )

    if args.part in ("all", "iq2xxs"):
        # 3. Higher-Precision UD-IQ2_XXS (11.55 GiB) 4-split 100% GPU (ZERO CPU layers!)
        maybe_run(
            "lx_q4_iq2xxs_contig_12rx_out_28v8",
            SERVER_BIN,
            qwen4_base(MODEL_Q4_IQ2XXS, load_mode="mmap") + [
                "-dev", f"{rx},{vega}", "-ts", "12,28",
                "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,^output\\.weight$={rx}",
            ],
            {},
            mode="perf",
            out_jsonl=OUT_FAST,
        )

        # 4. Higher-Precision UD-IQ2_XXS 4-split 100% GPU + MTP K=1 (blk.40 on Vega 8, ZERO ping-pong!)
        maybe_run(
            "lx_q4_iq2xxs_contig_12rx_out_mtpv8_k1",
            SERVER_BIN,
            qwen4_base(MODEL_Q4_IQ2XXS, load_mode="mmap") + [
                "-dev", f"{rx},{vega}", "-ts", "12,28",
                "-ot", f"per_layer_token_embd=CPU,^output\\.weight$={rx}",
                "--spec-type", "draft-mtp",
                "--spec-draft-n-max", "1",
            ],
            {},
            mode="perf",
            out_jsonl=OUT_FAST,
        )

    if args.part in ("all", "radv_fix"):
        # 5. Test if GGML_VK_ALLOW_GRAPHICS_QUEUE=1 or GGML_VK_DISABLE_ASYNC=1 fixes RADV's 66-split penalty!
        for tag, env in [
            ("gfxqueue", {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}),
            ("noasync", {"GGML_VK_DISABLE_ASYNC": "1"}),
        ]:
            maybe_run(
                f"lx_radv_hotspine_8rx_{tag}",
                SERVER_BIN,
                qwen4_base(MODEL_Q4_IQ1M, load_mode="mmap") + [
                    "-dev", f"{rx},{vega}", "-ts", "1,0",
                    "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,blk\\.{layer_regex(0, 31)}\\.ffn_.*_exps\\.={vega}",
                ],
                env,
                mode="perf",
                out_jsonl=OUT_FAST,
            )


if __name__ == "__main__":
    main()
