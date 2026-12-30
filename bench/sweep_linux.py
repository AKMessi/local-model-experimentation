"""
Linux Mesa RADV Ceiling-Breaker Experiment Suite.
Hardware: RX 6400 (4.0 GiB unobstructed GDDR6, 128 GB/s, headless)
        + Vega 8 iGPU (HDMI connected, ~8.5 GiB Vulkan UMA+GTT, 40 GB/s)
        + Ryzen 3 3200G + 10 GiB free DDR4 RAM + C: NVMe (ntfs3 ro).

Auto-detects Vulkan device indices for RX 6400 vs Vega 8 at runtime so
Linux RADV device ordering (Vega8=Vulkan0, RX6400=Vulkan1) is always exact.
"""

import argparse
import re
import subprocess
from pathlib import Path

from harness import RESULTS_DIR, ROOT, run_experiment

BIN_DIR = ROOT / "build-linux" / "bin"
SERVER_BIN = str(BIN_DIR / "llama-server")
CLI_BIN = str(BIN_DIR / "llama-cli")

NVME_ROOT = Path("/run/media/akmessi/364A43C44A43801B")
SATA_MODELS = Path("/run/media/akmessi/New Volume/models")

MODEL_Q4_IQ1M = str(SATA_MODELS / "qwen4-35b-a3b/UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf")
MODEL_Q4_IQ2XXS = str(SATA_MODELS / "qwen4-35b-a3b/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
ENGRAM_NVME = str(NVME_ROOT / "models/qwen4-engram/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file")
DFLASH_Q4 = str(SATA_MODELS / "qwen4-35b-a3b/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf")

MODEL_MUSE = str(SATA_MODELS / "muse-glimmer-1.5/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf")
DFLASH2_Q4 = str(SATA_MODELS / "muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
DFLASH2_Q3 = str(SATA_MODELS / "muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-Q3_K_S.gguf")

MODEL_NANBEIGE = str(SATA_MODELS / "Nanbeige4.3-3B-Q4_K_M.gguf")

OUT_QWEN4 = RESULTS_DIR / "linux_qwen4.jsonl"
OUT_MUSE = RESULTS_DIR / "linux_muse.jsonl"
OUT_TUNE = RESULTS_DIR / "linux_tuning.jsonl"


def detect_vulkan_devices() -> tuple[str, str]:
    """Return (rx6400_dev, vega8_dev) such as ('Vulkan1', 'Vulkan0')."""
    out = subprocess.check_output([CLI_BIN, "--list-devices"], text=True, stderr=subprocess.STDOUT)
    rx = None
    vega = None
    for line in out.splitlines():
        m = re.match(r"\s*(Vulkan\d+):\s*(.+)", line)
        if not m:
            continue
        dev, desc = m.group(1), m.group(2)
        if "6400" in desc or "NAVI24" in desc.upper():
            rx = dev
        elif "Vega" in desc or "RAVEN" in desc.upper():
            vega = dev
    if not rx or not vega:
        raise RuntimeError(f"Could not detect both RX 6400 and Vega 8 in --list-devices:\n{out}")
    print(f"Detected Vulkan devices: RX6400={rx}, Vega8={vega}", flush=True)
    return rx, vega


def qwen4_base(model_path: str, ctx: int = 8192, load_mode: str = "mmap", ub: int = 128) -> list[str]:
    return [
        "-m", model_path,
        "--ple", ENGRAM_NVME,
        "-lzm", "on",
        "-lm", load_mode,
        "-ngl", "99",
        "-c", str(ctx),
        "-np", "1",
        "-b", "256",
        "-ub", str(ub),
        "-t", "4",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-fit", "off",
        "--cache-ram", "0",
    ]


def muse_base(ctx: int = 8192, ub: int = 128) -> list[str]:
    return [
        "-m", MODEL_MUSE,
        "-lm", "mmap",
        "-ngl", "99",
        "-c", str(ctx),
        "-np", "1",
        "-b", "256",
        "-ub", str(ub),
        "-t", "4",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-fit", "off",
        "--cache-ram", "0",
    ]


def layer_regex(lo: int, hi: int) -> str:
    """Compact exact integer range regex for block indices [lo..hi] inclusive."""
    nums = "|".join(str(i) for i in range(lo, hi + 1))
    return f"(?:{nums})"


def run_qwen4_100gpu(rx: str, vega: str):
    """Push Qwen4-35B-A3B (55.5B) to 100% GPU (0 CPU layers, 0 GTT spill) + MTP/DFlash on Linux RADV."""
    # Exact Linux RX 6400 zero-GTT-spill rule: keep Vulkan1 model + KV + compute <= 3,880 MiB!

    # 1. Qwen4 UD-IQ1_M 100% GPU Hot-Spine ZERO-SPILL:
    #    RX 6400: 100% Spine (1,641 MiB) + 9 MoE layers (1,922 MiB) + 201 MiB KV/RS/comp = ~3,810 MiB (ZERO SPILL!)
    #    Vega 8:  31 MoE layers (6,622 MiB)
    run_experiment(
        "lx_q4_iq1m_100gpu_hotspine_9rx_31v8",
        SERVER_BIN,
        qwen4_base(MODEL_Q4_IQ1M) + [
            "-dev", f"{rx},{vega}", "-ts", "1,0",
            "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,blk\\.{layer_regex(0, 30)}\\.ffn_.*_exps\\.={vega}",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_QWEN4,
    )

    # 2. Qwen4 UD-IQ1_M 100% GPU Hot-Spine 8rx + 32v8 (extra 214 MiB VRAM margin)
    run_experiment(
        "lx_q4_iq1m_100gpu_hotspine_8rx_32v8",
        SERVER_BIN,
        qwen4_base(MODEL_Q4_IQ1M) + [
            "-dev", f"{rx},{vega}", "-ts", "1,0",
            "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,blk\\.{layer_regex(0, 31)}\\.ffn_.*_exps\\.={vega}",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_QWEN4,
    )

    # 3. Qwen4 UD-IQ1_M 100% GPU Contiguous ZERO-SPILL with output.weight on RX 6400:
    #    13 full layers + output.weight (~3,668 MiB RX 6400) + 27 full layers Vega 8 (only 3-4 splits!)
    run_experiment(
        "lx_q4_iq1m_100gpu_contig_13rx_out_27v8",
        SERVER_BIN,
        qwen4_base(MODEL_Q4_IQ1M) + [
            "-dev", f"{rx},{vega}", "-ts", "13,27",
            "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,output\\.weight={rx}",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_QWEN4,
    )

    # 4. DirectIO (-lm dio) ablation on ZERO-SPILL Hot-Spine (ntfs3 O_DIRECT NVMe Engram!)
    run_experiment(
        "lx_q4_iq1m_100gpu_hotspine_9rx_dio",
        SERVER_BIN,
        qwen4_base(MODEL_Q4_IQ1M, load_mode="dio") + [
            "-dev", f"{rx},{vega}", "-ts", "1,0",
            "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,blk\\.{layer_regex(0, 30)}\\.ffn_.*_exps\\.={vega}",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_QWEN4,
    )

    # 5. THE BIG ONE: 100% GPU Hot-Spine + Built-in MTP (blk.40 = 464 MiB on RX 6400!) K=1, K=2, K=3!
    #    RX 6400: 1,641 spine + 464 blk.40 + 6*213.6 MoE + 201 KV/RS/comp = ~3,630 MiB (ZERO GTT SPILL!)
    #    Vega 8:  34*213.6 MoE = 7,262 MiB (fits easily in 8,284 MiB!)
    for nmax in [1, 2, 3]:
        run_experiment(
            f"lx_q4_iq1m_100gpu_hotspine_mtp_k{nmax}",
            SERVER_BIN,
            qwen4_base(MODEL_Q4_IQ1M) + [
                "-dev", f"{rx},{vega}", "-ts", "1,0",
                "-ot", f"per_layer_token_embd=CPU,blk\\.{layer_regex(0, 33)}\\.ffn_.*_exps\\.={vega}",
                "--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(nmax),
            ],
            {},
            mode="perf",
            out_jsonl=OUT_QWEN4,
        )

    # 6. Contiguous Low-Split + Built-in MTP (K=1, K=2) ZERO-SPILL!
    #    RX 6400: 11 full layers + blk.40 + output (~3,650 MiB), Vega 8: 29 full layers (~7,040 MiB)
    for nmax in [1, 2]:
        run_experiment(
            f"lx_q4_iq1m_100gpu_contig_mtp_k{nmax}",
            SERVER_BIN,
            qwen4_base(MODEL_Q4_IQ1M) + [
                "-dev", f"{rx},{vega}", "-ts", "11,29",
                "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.={rx},output\\.weight={rx}",
                "--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(nmax),
            ],
            {},
            mode="perf",
            out_jsonl=OUT_QWEN4,
        )

    # 7. 100% GPU Hot-Spine + External 219 MiB DFlash on RX 6400 (K=2, K=4) ZERO-SPILL!
    #    RX 6400: 1,641 spine + 219 DFlash + 7*213.6 MoE + 220 KV/comp = ~3,620 MiB
    for nmax in [2, 4]:
        run_experiment(
            f"lx_q4_iq1m_100gpu_hotspine_dflash_k{nmax}",
            SERVER_BIN,
            qwen4_base(MODEL_Q4_IQ1M) + [
                "-dev", f"{rx},{vega}", "-ts", "1,0",
                "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,blk\\.{layer_regex(0, 32)}\\.ffn_.*_exps\\.={vega}",
                "--spec-type", "draft-dflash",
                "-md", DFLASH_Q4,
                "-devd", rx,
                "-ngld", "99",
                "--spec-draft-n-max", str(nmax),
            ],
            {},
            mode="perf",
            out_jsonl=OUT_QWEN4,
        )

    # 8. Higher-Precision UD-IQ2_XXS (11.55 GiB) 100% GPU (0 CPU layers, 0 GTT spill!)
    #    Hot-Spine: 1,779 spine + 7*232.4 MoE + 201 KV/comp = ~3,650 MiB on RX 6400, 33*232.4 = 7,669 MiB on Vega 8!
    run_experiment(
        "lx_q4_iq2xxs_100gpu_hotspine_7rx_33v8",
        SERVER_BIN,
        qwen4_base(MODEL_Q4_IQ2XXS) + [
            "-dev", f"{rx},{vega}", "-ts", "1,0",
            "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,blk\\.{layer_regex(0, 32)}\\.ffn_.*_exps\\.={vega}",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_QWEN4,
    )

    # 9. UD-IQ2_XXS 100% GPU Contiguous ZERO-SPILL: 12 full layers + output on RX 6400, 28 on Vega 8
    run_experiment(
        "lx_q4_iq2xxs_100gpu_contig_12rx_out_28v8",
        SERVER_BIN,
        qwen4_base(MODEL_Q4_IQ2XXS) + [
            "-dev", f"{rx},{vega}", "-ts", "12,28",
            "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,output\\.weight={rx}",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_QWEN4,
    )

    # 10. UD-IQ2_XXS 100% GPU + Built-in MTP (K=1, K=2) ZERO-SPILL!
    #     RX 6400: 1,779 spine + 464 blk.40 + 6*232.4 = 3,637 MiB + 201 = ~3,838 MiB; Vega 8: 34*232.4 = 7,902 MiB!
    for nmax in [1, 2]:
        run_experiment(
            f"lx_q4_iq2xxs_100gpu_hotspine_mtp_k{nmax}",
            SERVER_BIN,
            qwen4_base(MODEL_Q4_IQ2XXS) + [
                "-dev", f"{rx},{vega}", "-ts", "1,0",
                "-ot", f"per_layer_token_embd=CPU,blk\\.{layer_regex(0, 33)}\\.ffn_.*_exps\\.={vega}",
                "--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(nmax),
            ],
            {},
            mode="perf",
            out_jsonl=OUT_QWEN4,
        )


def run_muse_linux(rx: str, vega: str):
    """Push Muse-Glimmer-1.5-30B (90% Core-10 Dense Oracle) + 100% GPU DFlash-2 on Linux RADV,
    plus the 2 RADV 66-split fix probes (GGML_VK_ALLOW_GRAPHICS_QUEUE / GGML_VK_DISABLE_ASYNC)."""
    # 0. RADV 66-split fix probes on Qwen4 Hot-Spine (fast, V8=6.7 GiB safe!)
    for tag, env in [
        ("gfxqueue", {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}),
        ("noasync", {"GGML_VK_DISABLE_ASYNC": "1"}),
    ]:
        run_experiment(
            f"lx_radv_hotspine_8rx_{tag}",
            SERVER_BIN,
            qwen4_base(MODEL_Q4_IQ1M, load_mode="mmap") + [
                "-dev", f"{rx},{vega}", "-ts", "1,0",
                "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,blk\\.{layer_regex(0, 31)}\\.ffn_.*_exps\\.={vega}",
            ],
            env,
            mode="perf",
            out_jsonl=RESULTS_DIR / "linux_qwen4_fast.jsonl",
        )

    # 1. Raw 100% GPU: 20 layers RX 6400 (~3.51 GiB, ZERO GTT spill) + 32 layers Vega 8 (~6.17 GiB)
    run_experiment(
        "lx_mg30b_100gpu_20rx_32v8",
        SERVER_BIN,
        muse_base() + ["-dev", f"{rx},{vega}", "-ts", "20,32"],
        {},
        mode="perf",
        out_jsonl=OUT_MUSE,
    )

    # 2. Raw 100% GPU with anchored ^output.weight$ on RX 6400: 18 layers + output (~3.71 GiB RX 6400) + 34 layers Vega 8 (~5.97 GiB)
    run_experiment(
        "lx_mg30b_100gpu_18rx_out_34v8",
        SERVER_BIN,
        muse_base() + [
            "-dev", f"{rx},{vega}", "-ts", "18,34",
            "-ot", f"^output\\.weight$={rx}",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_MUSE,
    )

    # 3. 100% GPU DFlash-2 Q3_K_S (1,137 MiB on RX 6400 + 14 target layers RX 6400 = ~3.59 GiB, 38 Vega 8 = ~7.22 GiB)
    for nmax in [2, 4]:
        run_experiment(
            f"lx_mg30b_100gpu_dflash2_q3_rx_k{nmax}",
            SERVER_BIN,
            muse_base(ctx=4096) + [
                "-dev", f"{rx},{vega}", "-ts", "14,38",
                "--spec-type", "draft-dflash2",
                "-md", DFLASH2_Q3,
                "-devd", rx,
                "-ngld", "99",
                "--spec-draft-n-max", str(nmax),
            ],
            {},
            mode="perf",
            out_jsonl=OUT_MUSE,
        )

    # 4. 100% GPU DFlash-2 Q4_K_M (1,784 MiB on RX 6400 + 11 target layers RX 6400 = ~3.71 GiB, 41 Vega 8 = ~7.75 GiB, -c 4096 safe!)
    for nmax in [2, 3, 4]:
        run_experiment(
            f"lx_mg30b_100gpu_dflash2_q4_rx_k{nmax}",
            SERVER_BIN,
            muse_base(ctx=4096) + [
                "-dev", f"{rx},{vega}", "-ts", "11,41",
                "--spec-type", "draft-dflash2",
                "-md", DFLASH2_Q4,
                "-devd", rx,
                "-ngld", "99",
                "--spec-draft-n-max", str(nmax),
            ],
            {},
            mode="perf",
            out_jsonl=OUT_MUSE,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["qwen4_100gpu", "muse_linux", "all"], default="all")
    args = p.parse_args()
    rx, vega = detect_vulkan_devices()
    if args.stage in ("qwen4_100gpu", "all"):
        run_qwen4_100gpu(rx, vega)
    if args.stage in ("muse_linux", "all"):
        run_muse_linux(rx, vega)


if __name__ == "__main__":
    main()
