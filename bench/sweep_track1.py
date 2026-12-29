"""
Track 1 Automated Experimental Sweep: Meta Muse-Glimmer-1.5-30B (UD-IQ2_XXS) + DFlash-2
Tests:
  1. Raw Dual-Vulkan layer split sweep (isolating the WDDM cliff on RX 6400)
  2. DFlash-2 placement topologies (Dedicated RX 6400 Drafter vs Split vs Vega 8 Drafter)
  3. Re-quantized compact DFlash-2 (Q4_K_M 1.75 GiB -> IQ3_XXS / Q3_K_S ~1.0 GiB)
  4. DFlash-2 block size & sampling sweep (K = 4, 6, 8, 12, 16)
  5. Full 12-task Quality x Wall-Clock Evaluation on top configurations
"""

import argparse
import subprocess
import sys
from pathlib import Path

from harness import RESULTS_DIR, run_experiment

MODEL = r"F:\models\muse-glimmer-1.5\Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"
DFLASH_Q4 = r"F:\models\muse-glimmer-1.5\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
DFLASH_DIR = Path(r"F:\models\muse-glimmer-1.5")
OUT_JSONL = RESULTS_DIR / "track1_muse_glimmer.jsonl"


def requantize_drafter(quant_bin: str, qtype: str) -> Path | None:
    out_path = DFLASH_DIR / f"dflash-Muse-Glimmer-1.5-30B-{qtype}.gguf"
    if out_path.exists() and out_path.stat().st_size > 100_000_000:
        print(f"Re-quantized drafter already exists: {out_path}")
        return out_path
    print(f"\n=== Re-quantizing DFlash-2 drafter to {qtype} ===")
    cmd = [quant_bin, DFLASH_Q4, str(out_path), qtype]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"Re-quantize {qtype} failed (rc={proc.returncode}):\n{(proc.stderr or proc.stdout)[-800:]}")
        out_path.unlink(missing_ok=True)
        return None
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"SUCCESS: {out_path.name} ({sz_mb:.1f} MiB)")
    return out_path


def run_stage_1a(server_bin: str):
    """Raw 30B dense split sweep without speculation."""
    common = ["-m", MODEL, "-ngl", "99", "-c", "8192", "-np", "1", "-b", "256", "-ub", "128", "-t", "4", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "mmap", "-fit", "off", "--cache-ram", "0"]
    configs = [
        ("t1_raw_vega8_only", ["-dev", "Vulkan1"]),
        ("t1_raw_dual_ts44_8", ["-dev", "Vulkan1,Vulkan0", "-ts", "44,8"]),
        ("t1_raw_dual_ts42_10", ["-dev", "Vulkan1,Vulkan0", "-ts", "42,10"]),
        ("t1_raw_dual_ts40_12", ["-dev", "Vulkan1,Vulkan0", "-ts", "40,12"]),
    ]
    for name, extra in configs:
        run_experiment(name, server_bin, common + extra, {}, mode="perf", out_jsonl=OUT_JSONL)


def run_stage_1b(server_bin: str, quant_bin: str):
    """DFlash-2 placement, re-quantization, and block-size sweep."""
    common = ["-m", MODEL, "-ngl", "99", "-c", "8192", "-np", "1", "-b", "256", "-ub", "128", "-t", "4", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "mmap", "-fit", "off", "--cache-ram", "0"]

    # 1. Dedicated RX 6400 Drafter (100% of RX 6400 to DFlash-2 Q4_K_M, target on Vega 8)
    for k in [8, 12, 16]:
        run_experiment(
            f"t1_dflash2_q4_rx0_target_vega1_k{k}",
            server_bin,
            common + [
                "-dev", "Vulkan1",
                "--spec-type", "draft-dflash2",
                "-md", DFLASH_Q4,
                "-devd", "Vulkan0",
                "-ngld", "99",
                "--spec-draft-n-max", str(k),
            ],
            {},
            mode="perf",
            out_jsonl=OUT_JSONL,
        )

    # 2. Both target split & drafter on Vega 8 (compare PCIe transfer cost)
    run_experiment(
        "t1_dflash2_q4_vega1_target_ts42_10_k8",
        server_bin,
        common + [
            "-dev", "Vulkan1,Vulkan0", "-ts", "42,10",
            "--spec-type", "draft-dflash2",
            "-md", DFLASH_Q4,
            "-devd", "Vulkan1",
            "-ngld", "99",
            "--spec-draft-n-max", "8",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_JSONL,
    )

    # 3. Re-quantize DFlash-2 drafter to Q3_K_S / Q2_K so RX 6400 can hold BOTH drafter AND hot target layers!
    for qtype in ["Q3_K_S", "Q2_K"]:
        qpath = requantize_drafter(quant_bin, qtype)
        if qpath:
            for ts_label, ts_val in [("vega1_only", None), ("ts47_5", "47,5"), ("ts45_7", "45,7")]:
                dev_args = ["-dev", "Vulkan1"] if ts_val is None else ["-dev", "Vulkan1,Vulkan0", "-ts", ts_val]
                run_experiment(
                    f"t1_dflash2_{qtype.lower()}_rx0_{ts_label}_k8",
                    server_bin,
                    common + dev_args + [
                        "--spec-type", "draft-dflash2",
                        "-md", str(qpath),
                        "-devd", "Vulkan0",
                        "-ngld", "99",
                        "--spec-draft-n-max", "8",
                    ],
                    {},
                    mode="perf",
                    out_jsonl=OUT_JSONL,
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server-bin", default="llama-server")
    p.add_argument("--quant-bin", default="llama-quantize")
    p.add_argument("--stage", choices=["1a", "1b", "all"], default="all")
    args = p.parse_args()
    if args.stage in ("1a", "all"):
        run_stage_1a(args.server_bin)
    if args.stage in ("1b", "all"):
        run_stage_1b(args.server_bin, args.quant_bin)


if __name__ == "__main__":
    main()
