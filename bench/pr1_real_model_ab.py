"""
Clean, uninstrumented, apples-to-apples real-model before/after benchmark for PR #36197
(vulkan : skip weight reads for -1 expert IDs in mul_mat_vec).

Swaps build-linux/bin/libggml-vulkan.so.1.3.0 between:
  - libggml-vulkan.so.stock   (clean upstream master 3234c40)
  - libggml-vulkan.so.pr36197 (clean upstream master 3234c40 + PR #36197 shaders ONLY)
while keeping build-linux/bin/libllama.so strictly unmodified stock master.

Runs alternating order (rep 0: stock -> pr36197, rep 1: pr36197 -> stock) across:
  1. Qwen4-35B-A3B UD-IQ1_M  (RX 6400, -cmoe --moe-cache-mib 1500 --moe-cache-cpu-share 0.5) [skip active]
  2. Qwen4-35B-A3B UD-IQ1_M  (Vega 8,  -cmoe --moe-cache-mib 2000 --moe-cache-cpu-share 0.5) [skip active]
  3. Inkling-2-Mini UD-IQ3_XXS (RX 6400, -cmoe --moe-cache-mib 1500 --moe-cache-cpu-share 0.5) [skip active]
  4. Qwen4-35B-A3B UD-IQ1_M  (100% Dual-GPU, no MoE cache) [MoE no-skip regression control]
  5. Nanbeige4.3-3B Q4_K_M   (RX 6400, dense)              [Dense no-skip regression control]
"""

import argparse
import hashlib
import json
import shutil
import statistics
from pathlib import Path

from harness import RESULTS_DIR, ROOT, run_experiment
from sweep_linux import (
    ENGRAM_NVME,
    MODEL_NANBEIGE,
    MODEL_Q4_IQ1M,
    MODEL_Q4_IQ2XXS,
    SERVER_BIN,
    detect_vulkan_devices,
)

BIN_DIR = ROOT / "build-linux" / "bin"
VK_SO = BIN_DIR / "libggml-vulkan.so.1.3.0"
VK_STOCK = BIN_DIR / "libggml-vulkan.so.stock"
VK_PR = BIN_DIR / "libggml-vulkan.so.pr36197"
LLAMA_SO = BIN_DIR / "libllama.so.1.2.0"
LLAMA_STOCK = BIN_DIR / "libllama.so.stock"
MODEL_INKLING = ROOT / "models-linux/inkling-2-mini/Inkling-2-Mini-UD-IQ3_XXS.gguf"
OUT_JSONL = RESULTS_DIR / "pr36197_real_model_ab.jsonl"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def install_variant(variant: str):
    src = VK_STOCK if variant == "stock" else VK_PR
    if not src.exists():
        raise FileNotFoundError(f"Missing {src}")
    shutil.copy2(src, VK_SO)
    assert sha256(VK_SO) == sha256(src), "libggml-vulkan.so swap verification failed"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()

    # Guarantee pure stock libllama.so (no CRF/IGPU patches) during PR #36197 A/B
    shutil.copy2(LLAMA_STOCK, LLAMA_SO)
    print(f"Verified stock libllama.so={sha256(LLAMA_SO)} | stock_vk={sha256(VK_STOCK)} | pr36197_vk={sha256(VK_PR)}", flush=True)

    install_variant("stock")
    rx, vega = detect_vulkan_devices()

    cases = [
        # 1. Qwen4-35B-A3B UD-IQ1_M on RX 6400 with -1 skips (mul_mat_vec_iq1_m.comp)
        (
            "qwen4_iq1m_rx6400_cache1500_cs05",
            [
                "-m", MODEL_Q4_IQ1M, "--ple", ENGRAM_NVME, "-lzm", "on", "-lm", "mmap",
                "-ngl", "99", "-c", "4096", "-np", "1", "-b", "256", "-ub", "128", "-t", "4",
                "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-fit", "off", "--cache-ram", "0",
                "-dev", rx, "-cmoe",
                "-ot", r"per_layer_token_embd=CPU,blk\.40\.=CPU",
                "--moe-cache-mib", "1500", "--moe-cache-cpu-share", "0.5",
            ],
        ),
        # 2. Qwen4-35B-A3B UD-IQ2_XXS on RX 6400 with -1 skips (mul_mat_vec_iq2_xxs.comp)
        (
            "qwen4_iq2xxs_rx6400_cache1500_cs05",
            [
                "-m", MODEL_Q4_IQ2XXS, "--ple", ENGRAM_NVME, "-lzm", "on", "-lm", "mmap",
                "-ngl", "99", "-c", "4096", "-np", "1", "-b", "256", "-ub", "128", "-t", "4",
                "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-fit", "off", "--cache-ram", "0",
                "-dev", rx, "-cmoe",
                "-ot", r"per_layer_token_embd=CPU,blk\.40\.=CPU",
                "--moe-cache-mib", "1500", "--moe-cache-cpu-share", "0.5",
            ],
        ),
    ]

    # 3. Second distinct MoE model family: Inkling-2-Mini UD-IQ3_XXS (mul_mat_vec_iq3_xxs.comp)
    if MODEL_INKLING.exists() and MODEL_INKLING.stat().st_size > 10_000_000_000:
        cases.append((
            "inkling2_iq3xxs_rx6400_cache1500_cs05",
            [
                "-m", str(MODEL_INKLING), "-lm", "mmap",
                "-ngl", "99", "-c", "4096", "-np", "1", "-b", "256", "-ub", "128", "-t", "4",
                "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-fit", "off", "--cache-ram", "0",
                "-dev", rx, "-cmoe",
                "--moe-cache-mib", "1500", "--moe-cache-cpu-share", "0.5",
            ],
        ))

    # 4. MoE no-skip regression control (100% GPU Qwen4 UD-IQ1_M, no MoE cache)
    cases.append((
        "qwen4_iq1m_noskip_100gpu",
        [
            "-m", MODEL_Q4_IQ1M, "--ple", ENGRAM_NVME, "-lzm", "on", "-lm", "dio",
            "-ngl", "99", "-c", "4096", "-np", "1", "-b", "256", "-ub", "128", "-t", "4",
            "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-fit", "off", "--cache-ram", "0",
            "-dev", f"{rx},{vega}", "-ts", "13,27",
            "-ot", f"per_layer_token_embd=CPU,blk\\.40\\.=CPU,^output\\.weight$={rx}",
        ],
    ))

    # 5. Dense no-skip regression control (Nanbeige4.3-3B Q4_K_M on RX 6400)
    cases.append((
        "nanbeige43_3b_q4km_dense_rx6400",
        [
            "-m", MODEL_NANBEIGE, "-lm", "mmap",
            "-ngl", "99", "-c", "4096", "-np", "1", "-b", "256", "-ub", "128", "-t", "4",
            "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-fit", "off", "--cache-ram", "0",
            "-dev", rx,
        ],
    ))

    existing = {}
    if OUT_JSONL.exists():
        for line in OUT_JSONL.read_text().splitlines():
            try:
                r = json.loads(line)
                if r.get("status") == "ok":
                    existing[r["name"]] = r
            except Exception:
                pass

    summary = {}
    for case_name, sargs in cases:
        summary[case_name] = {"stock": [], "pr36197": []}
        for rep in range(args.repeats):
            order = ["stock", "pr36197"] if rep % 2 == 0 else ["pr36197", "stock"]
            for variant in order:
                run_name = f"pr1ab_{case_name}_{variant}_r{rep}"
                if run_name in existing:
                    print(f"SKIP (already ok): {run_name}", flush=True)
                    rec = existing[run_name]
                else:
                    install_variant(variant)
                    rec = run_experiment(
                        run_name,
                        SERVER_BIN,
                        sargs,
                        {},
                        mode="perf",
                        out_jsonl=OUT_JSONL,
                    )
                pr = rec.get("probes", {})
                if rec.get("status") == "ok":
                    summary[case_name][variant].append({
                        "code_tg": pr.get("code_short", {}).get("gen_tok_s"),
                        "prose_tg": pr.get("prose_short", {}).get("gen_tok_s"),
                        "1k_pp": pr.get("filled_1k", {}).get("prompt_tok_s"),
                        "1k_tg": pr.get("filled_1k", {}).get("gen_tok_s"),
                    })

    install_variant("pr36197")

    print("\n================ PR #36197 REAL-MODEL A/B SUMMARY ================", flush=True)
    for case_name, data in summary.items():
        s_runs = data["stock"]
        p_runs = data["pr36197"]
        if not s_runs or not p_runs:
            print(f"{case_name:38s} | INCOMPLETE", flush=True)
            continue
        def avg(runs, k):
            vals = [x[k] for x in runs if x[k] is not None]
            return statistics.mean(vals) if vals else 0.0
        for metric in ("code_tg", "prose_tg", "1k_tg", "1k_pp"):
            sv, pv = avg(s_runs, metric), avg(p_runs, metric)
            delta = (pv - sv) / sv * 100.0 if sv > 0 else 0.0
            print(f"  {case_name:38s} | {metric:8s} | stock={sv:6.2f} -> pr={pv:6.2f} ({delta:+6.2f}%)", flush=True)


if __name__ == "__main__":
    main()
