"""
Track 2 Automated Experimental Sweep: Qwen4-35B-A3B (Dec 28 UD3.5) + C: NVMe Engram + Dual-Vulkan MoE + MTP/DFlash
All topologies strictly engineered for empirically verified hardware limits:
  - Vulkan0 (RX 6400):  <= 2,400 MiB (below Windows WDDM silent PCIe spill cliff)
  - Vulkan1 (Vega 8):   <= 7,450 MiB (below 7,880 MiB hard Vulkan OOM ceiling)
  - C: NVMe Engram:     --ple + -lzm on (10.73 GiB streamed lazily, 0 MiB RAM/VRAM)
"""

import argparse
from pathlib import Path

from harness import RESULTS_DIR, run_experiment

MODEL_IQ1M = r"F:\models\qwen4-35b-a3b\UD-IQ1_M\Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf"
MODEL_IQ2XXS = r"F:\models\qwen4-35b-a3b\UD-IQ2_XXS\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
ENGRAM_NVME = r"C:\models\qwen4-engram\engram\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
DFLASH_Q4 = r"F:\models\qwen4-35b-a3b\MTP\dflash-Qwen4-35B-A3B-Q4_K_M.gguf"
OUT_JSONL = RESULTS_DIR / "track2_qwen4.jsonl"

# Exact regex overrides for Qwen4-35B-A3B (40 layers blk.0..39 + blk.40 MTP)
# UD-IQ1_M: 213.6 MiB/layer routed experts, 1,641.3 MiB total hot spine
OT_IQ1M_34V1_4CPU_2V0 = (
    r"per_layer_token_embd=CPU,blk\.40\.=CPU,"
    r"blk\.(?:[0-9]|[12][0-9]|3[0-3])\.ffn_.*_exps\.=Vulkan1,"
    r"blk\.3[4-7]\.ffn_.*_exps\.=CPU"
)
OT_IQ1M_34V1_6CPU = (
    r"per_layer_token_embd=CPU,blk\.40\.=CPU,"
    r"blk\.(?:[0-9]|[12][0-9]|3[0-3])\.ffn_.*_exps\.=Vulkan1,"
    r"blk\.3[4-9]\.ffn_.*_exps\.=CPU"
)
OT_IQ1M_33V1_7CPU_MTP_V0 = (
    r"per_layer_token_embd=CPU,"
    r"blk\.(?:[0-9]|[12][0-9]|3[0-2])\.ffn_.*_exps\.=Vulkan1,"
    r"blk\.3[3-9]\.ffn_.*_exps\.=CPU"
)
OT_IQ1M_VEGA1_27V1_13CPU = (
    r"per_layer_token_embd=CPU,blk\.40\.=CPU,"
    r"blk\.(?:2[7-9]|3[0-9])\.ffn_.*_exps\.=CPU"
)
# UD-IQ2_XXS: 232.4 MiB/layer routed experts, 1,778.7 MiB total hot spine
OT_IQ2XXS_31V1_9CPU = (
    r"per_layer_token_embd=CPU,blk\.40\.=CPU,"
    r"blk\.(?:[0-9]|[12][0-9]|30)\.ffn_.*_exps\.=Vulkan1,"
    r"blk\.3[1-9]\.ffn_.*_exps\.=CPU"
)


def base_args(model_path: str, ctx: int = 8192, load_mode: str = "mmap") -> list[str]:
    return [
        "-m", model_path,
        "--ple", ENGRAM_NVME,
        "-lzm", "on",
        "-lm", load_mode,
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
    ]


def run_stage_2a(server_bin: str):
    """4-Tier Placement Topology Shootout on Qwen4-35B-A3B UD-IQ1_M."""
    # 1. Pure RX 6400 + stock CPU MoE cache baseline (what standard llama.cpp users run)
    run_experiment(
        "t2_iq1m_stock_rx0_cmoe_cache550_cs03",
        server_bin,
        base_args(MODEL_IQ1M) + [
            "-dev", "Vulkan0",
            "-cmoe",
            "--moe-cache-mib", "550",
            "--moe-cache-cpu-share", "0.3",
            "-ot", r"per_layer_token_embd=CPU,blk\.40\.=CPU",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_JSONL,
    )

    # 2. Pure Vega 8 baseline (1,641 MiB spine + 27 MoE layers = 7,408 MiB on Vega 8, 13 MoE layers CPU)
    run_experiment(
        "t2_iq1m_vega1_only_27v1_13cpu",
        server_bin,
        base_args(MODEL_IQ1M) + [
            "-dev", "Vulkan1",
            "-ot", OT_IQ1M_VEGA1_27V1_13CPU,
        ],
        {},
        mode="perf",
        out_jsonl=OUT_JSONL,
    )

    # 3. 4-Tier Hot-Spine Static Split: 100% Spine + 2 MoE layers on RX6400 (2.18 GiB),
    #    34 MoE layers on Vega 8 (7.26 GiB), 4 MoE layers on CPU (854 MiB), Engram on C: NVMe!
    run_experiment(
        "t2_iq1m_hotspine_34v1_2v0_4cpu",
        server_bin,
        base_args(MODEL_IQ1M) + [
            "-dev", "Vulkan0,Vulkan1", "-ts", "1,0",
            "-ot", OT_IQ1M_34V1_4CPU_2V0,
        ],
        {},
        mode="perf",
        out_jsonl=OUT_JSONL,
    )

    # 4. 4-Tier Hot-Spine + Targeted RX 6400 MoE Cache on the 6 CPU layers (39% slot coverage!)
    run_experiment(
        "t2_iq1m_hotspine_34v1_6cpu_cache500",
        server_bin,
        base_args(MODEL_IQ1M) + [
            "-dev", "Vulkan0,Vulkan1", "-ts", "1,0",
            "-ot", OT_IQ1M_34V1_6CPU,
            "--moe-cache-mib", "500",
            "--moe-cache-cpu-share", "0.25",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_JSONL,
    )

    # 5. Contiguous Dual-Vulkan Layer Split (-dev Vulkan0,Vulkan1 -ts 9,26 + 5 layers CPU)
    #    Compare against Hot-Spine to measure per-layer sync vs RX 6400 utilization
    run_experiment(
        "t2_iq1m_contig_v0_8_v1_27_cpu5",
        server_bin,
        base_args(MODEL_IQ1M) + [
            "-dev", "Vulkan0,Vulkan1", "-ts", "8,27",
            "-ot", r"per_layer_token_embd=CPU,blk\.40\.=CPU,blk\.3[5-9]\.=CPU",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_JSONL,
    )


def run_stage_2b(server_bin: str):
    """Speculative Acceleration Shootout: External 219 MiB DFlash vs Built-in 464 MiB MTP."""
    # External 219 MiB DFlash on RX 6400 + Hot-Spine (34 Vega8 + 6 CPU + 300 MiB RX6400 cache)
    # RX 6400 total: 1,641 spine + 219 DFlash + 300 cache + 110 KV = 2,270 MiB (ZERO SPILL!)
    for nmax in [4, 6, 8]:
        run_experiment(
            f"t2_iq1m_hotspine_dflash_n{nmax}",
            server_bin,
            base_args(MODEL_IQ1M) + [
                "-dev", "Vulkan0,Vulkan1", "-ts", "1,0",
                "-ot", OT_IQ1M_34V1_6CPU,
                "--moe-cache-mib", "300",
                "--moe-cache-cpu-share", "0.25",
                "--spec-type", "draft-dflash",
                "-md", DFLASH_Q4,
                "-devd", "Vulkan0",
                "-ngld", "99",
                "--spec-draft-n-max", str(nmax),
            ],
            {},
            mode="perf",
            out_jsonl=OUT_JSONL,
        )

    # Also test DFlash without MoE cache (34 Vega8 + 1 RX6400 + 5 CPU) to isolate sync overhead
    run_experiment(
        "t2_iq1m_hotspine_nocache_dflash_n6",
        server_bin,
        base_args(MODEL_IQ1M) + [
            "-dev", "Vulkan0,Vulkan1", "-ts", "1,0",
            "-ot", (
                r"per_layer_token_embd=CPU,blk\.40\.=CPU,"
                r"blk\.(?:[0-9]|[12][0-9]|3[0-3])\.ffn_.*_exps\.=Vulkan1,"
                r"blk\.3[4-8]\.ffn_.*_exps\.=CPU"
            ),
            "--spec-type", "draft-dflash",
            "-md", DFLASH_Q4,
            "-devd", "Vulkan0",
            "-ngld", "99",
            "--spec-draft-n-max", "6",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_JSONL,
    )

    # Built-in MTP (464 MiB blk.40 on RX 6400 -> 1,641 + 464 + 110 = 2,215 MiB, ZERO SPILL!)
    for nmax in [1, 2, 3]:
        run_experiment(
            f"t2_iq1m_hotspine_mtp_n{nmax}",
            server_bin,
            base_args(MODEL_IQ1M) + [
                "-dev", "Vulkan0,Vulkan1", "-ts", "1,0",
                "-ot", OT_IQ1M_33V1_7CPU_MTP_V0,
                "--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(nmax),
            ],
            {},
            mode="perf",
            out_jsonl=OUT_JSONL,
        )


def run_stage_2c(server_bin: str):
    """Engram DirectIO vs mmap ablation + Stretch UD-IQ2_XXS (11.55 GiB)."""
    # DirectIO ablation on Hot-Spine
    run_experiment(
        "t2_iq1m_hotspine_34v1_2v0_4cpu_dio",
        server_bin,
        base_args(MODEL_IQ1M, load_mode="dio") + [
            "-dev", "Vulkan0,Vulkan1", "-ts", "1,0",
            "-ot", OT_IQ1M_34V1_4CPU_2V0,
        ],
        {},
        mode="perf",
        out_jsonl=OUT_JSONL,
    )

    # Stretch UD-IQ2_XXS (11.55 GiB): 1,779 MiB spine + 400 MiB cache on RX6400 (2,289 MiB),
    # 31 MoE layers on Vega 8 (7,204 MiB), 9 MoE layers on CPU (2,092 MiB), Engram on C: NVMe!
    run_experiment(
        "t2_iq2xxs_hotspine_31v1_9cpu_cache400",
        server_bin,
        base_args(MODEL_IQ2XXS) + [
            "-dev", "Vulkan0,Vulkan1", "-ts", "1,0",
            "-ot", OT_IQ2XXS_31V1_9CPU,
            "--moe-cache-mib", "400",
            "--moe-cache-cpu-share", "0.25",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_JSONL,
    )

    # Stretch UD-IQ2_XXS + DFlash (219 MiB on RX6400) + 200 MiB cache (1,779 + 219 + 200 + 110 = 2,308 MiB!)
    run_experiment(
        "t2_iq2xxs_hotspine_31v1_9cpu_cache200_dflash_n6",
        server_bin,
        base_args(MODEL_IQ2XXS) + [
            "-dev", "Vulkan0,Vulkan1", "-ts", "1,0",
            "-ot", OT_IQ2XXS_31V1_9CPU,
            "--moe-cache-mib", "200",
            "--moe-cache-cpu-share", "0.25",
            "--spec-type", "draft-dflash",
            "-md", DFLASH_Q4,
            "-devd", "Vulkan0",
            "-ngld", "99",
            "--spec-draft-n-max", "6",
        ],
        {},
        mode="perf",
        out_jsonl=OUT_JSONL,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server-bin", default=r"E:\coding\local model experimentation\build-master\bin\llama-server.exe")
    p.add_argument("--stage", choices=["2a", "2b", "2c", "all"], default="all")
    args = p.parse_args()
    if args.stage in ("2a", "all"):
        run_stage_2a(args.server_bin)
    if args.stage in ("2b", "all"):
        run_stage_2b(args.server_bin)
    if args.stage in ("2c", "all"):
        run_stage_2c(args.server_bin)


if __name__ == "__main__":
    main()
