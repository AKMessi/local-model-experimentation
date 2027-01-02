# The Hidden Cliffs of Consumer LLM Inference

**Four-Tier Heterogeneous Offloading, Frequency-Gated MoE Caching, and Speculative Dispatch Laws for 30B–55.5B Models on 4 GB Dual-GPU Silicon**

[![alphaXiv](https://img.shields.io/badge/alphaXiv-2612.consumer--llm--inference-b31b1b.svg)](https://www.alphaxiv.org/abs/2612.consumer-llm-inference)
[![DOI](https://img.shields.io/badge/DOI-10.83249%2Fr55a--j372-007ec6.svg)](https://doi.org/10.83249/r55a-j372)
[![llama.cpp PR #36197](https://img.shields.io/badge/llama.cpp-PR%20%2336197%20(LGTM)-2ea44f.svg)](https://github.com/ggml-org/llama.cpp/pull/36197)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0002--5198--3732-a6ce39.svg)](https://orcid.org/0009-0002-5198-3732)
[![License: CC BY 4.0](https://img.shields.io/badge/Paper%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**Author:** [Aaryan Kakad](https://www.alphaxiv.org/@aaryan-kakad) (`Independent Researcher`)  
**Published Preprint:** [alphaXiv (`2612.consumer-llm-inference`)](https://www.alphaxiv.org/abs/2612.consumer-llm-inference) · [Direct PDF](https://www.alphaxiv.org/abs/2612.consumer-llm-inference.pdf) · [DOI `10.83249/r55a-j372`](https://doi.org/10.83249/r55a-j372)  
**Local Mirror:** [`paper/dist/Hidden_Cliffs_Consumer_LLM_Inference_Kakad_2026.pdf`](paper/dist/Hidden_Cliffs_Consumer_LLM_Inference_Kakad_2026.pdf) · [`hidden_cliffs_arxiv_source.tar.gz`](paper/dist/hidden_cliffs_arxiv_source.tar.gz)

---

## Overview

This repository contains the complete experimental artifacts, C++/GLSL patches, immutable raw benchmark logs, 14-entry lab journal, production launchers, and camera-ready LaTeX manuscript for deploying **30B–55.5B frontier LLMs** interactively on a commodity **4 GB discrete GPU + integrated APU + 16 GiB DDR4-3200 + NVMe SSD** desktop (AMD Ryzen 3 3200G / Vega 8 + Radeon RX 6400 4 GB) across **Windows 11 (AMDVLK)** and **Ubuntu 26.04 LTS (Mesa RADV)**.

![Four-Tier Heterogeneous Architecture: Windows 11 vs. Ubuntu 26.04 Mesa RADV](paper/figures/fig1_architecture.png)

---

## Headline Three-Tier Local Frontier (12-Task Auto-Graded Gauntlet)

| Tier / Model | Architecture | OS & Placement | Decode Speed | 10.6K Repo Prefill | Core-10 | All-12 | Notes |
|---|---|---|---|---|---|---|---|
| **Baseline:** `Nanbeige4.3-3B-Q4_K_M` | 3B Dense Full-Attn | Win 11 Dual-GPU | `10.5 tok/s` | `4.45 tok/s` (T/O) | `6/10` | `6/12` | Quadratic $O(N^2)$ collapse at 9.2K |
| **Tier 1 (Speed & 32K):** `Qwen4-35B-A3B` (`UD-IQ1_M`) | 55.5B (35B MoE + 20.5B NVMe Engram) | Ubuntu 100% GPU (`-ub 256`) | **`12.20 tok/s`** (`11.89` @ 32K) | **`76.0 tok/s`** ($17\times$ vs 3B) | `7/10` (Win) / `5/10*` (Lx) | **`2/2` 10.6K PASS** | $4.05\times$ faster 10.6K repo than Windows; `6.0 GiB` free RAM @ 32K |
| **Tier 2 (Looped MoE):** `Inkling-2-Mini` (`UD-IQ3_XXS`) | 26.4B $3\times$-Looped MoE (24→48L) | Ubuntu `LLAMA_LOOP_CORE_FIRST=1` | `5.6 tok/s` (`5.93` 100% GPU) | `16.4 tok/s` | **`7/10`** | **`8/12`** | Upstream `layer_reuse` fix + $24/48$ fast-VRAM passes (`2.32×` faster wall) |
| **Tier 3 (Oracle):** `Muse-Glimmer-1.5-30B` + `DFlash-2` (`Q3_K_S`) | 30B Dense + Block Diffusion | Ubuntu 100% GPU ($K=4$, $B=5$) | **`2.8–4.41 tok/s`** (`+92%` vs Win) | `20.5 tok/s` (1.3K) | **`10/10 (100%)`** | `10/10` (`-c 4K`) | `4/4` coding, `4/4` math, `2/2` JSON; obeys Vulkan $B \le 8$ law |

![Three-Tier Accuracy vs Speed Frontier and 10.6K Multi-File Repo Scaling](paper/figures/fig5_pareto_gauntlet.png)

---

## Part 2 Update (Jan 2027) — 4 New Vulkan/VRAM Patches (`pr4`–`pr7`) & 9-Model Rig Matrix

Following the Dec 2026 preprint, we pushed the same **$100 4 GB AMD RX 6400 + 2019 Ryzen 3 3200G (Vega 8 iGPU, 16 GB DDR4)** desktop across 8 additional 2026–2027 dense & MoE architectures with **4 new standalone upstream-ready `llama.cpp` patches** (all passing `test-backend-ops` on both wave64 Vega 8 and wave32 RDNA2 RX 6400) plus a unified `llama-server` router, live telemetry HUD ([`scripts/demo_hud.sh`](scripts/demo_hud.sh)), and offline Vanilla `Pi` coding agent setup:

![9-Model Benchmark Chart: 8B MoE @ 93 tok/s up to 55.5B @ 12 tok/s](results/benchmark_chart_100usd_rig.png)

| Model | Size / Quant | Placement | Before (Stock / Base) | After (Patched + Tuned) | Gain | Notes |
|---|---|---|---|---|---|---|
| **`Ling-3.0-tiny`** | 7.9B MoE (`IQ3_XXS`) | RX 6400 (`Vulkan1`) | `73.4 tok/s` | **`93.4 tok/s`** (`86.8` live) | **`+27.3%`** | 16-lane `IQ3_XXS` MoE + `ROWS=4` + `KSPLIT` (`3,337 MiB`) |
| **`Gemma-4-E2B-it + MTP`** | 4.65B (`UD-Q4_K_XL`) | RX 6400 (`Vulkan1`) | `54.9 tok/s` | **`87.2 tok/s`** peak (`79.2` avg) | **`+58.8%`** | Lazy PLE + MTP (`1,789 MiB` VRAM, `2,588` pp/s) |
| **`Qwen3.5-4B + DFlash2`** | 4.21B (`Q4_K_M`, 16K) | RX 6400 (`Vulkan1`) | `35.6 tok/s` | **`57.3 tok/s`** (`48–52` code) | **`+61.0%`** | `-425 MiB` `dflash2` fix (`3,746 MiB`), offline `Pi` agent |
| **`Nemotron Bolt-E4B + DFlash`** | 7.52B (`UD-Q4_K_XL`) | RX 6400 (`Vulkan1`) | `29.9` base (`8.7` iGPU) | **`46.9 tok/s`** avg (`52.5` peak) | **`+56.9%`** / **`5.4×`** | `-561.5 MiB` `dflash` fix fits 4.7 GB + drafter in `4,010 MiB` |
| **`Bienenelfe-Mini`** | 11.9B MoE (`IQ4_XS`) | Vega 8 (`Vulkan0`) | `37.3 tok/s` | **`42.8 tok/s`** | **`+14.9%`** | 16-lane `IQ4_XS` MoE + fused logit-bias `topk_moe` |
| **`LFM2.5-24B-A2B`** | 24.0B MoE (`UD-IQ2_M`) | Vega 8 (`Vulkan0`) | `15.4 tok/s` | **`21.5 tok/s`** (`18.3` live) | **`+39.3%`** | 16-lane `IQ2_XXS` MoE + grouped `topk_moe` (`RX 6400` 0%) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE (`Q3_K_M`) | Vega 8 (`Vulkan0`) | `12.1 tok/s` | **`15.3 tok/s`** | **`+26.3%`** | 16-lane `Q3_K` MoE + barrier-free register-unpacked `Q3_K` |
| **`Qwen3.5-9B + DFlash2`** | 8.95B (`Q4_K_M`, 16K) | Dual-GPU (`V1+V0`) | `6.6` iGPU (`2.8` spill) | **`13.0 tok/s`** (`15.4` peak) | **`+96.4%`** / **`4.6×`** | Both GPUs firing together (`78.2%` acceptance) |
| **`Qwen4-35B-A3B`** | 55.5B (`35B + 20.5B NVMe`) | Dual-GPU + NVMe | `4.7` GTT spill | **`12.2 tok/s`** (`11.9` @ 32K) | **`2.6×`** | `76 tok/s` 10.6K repo prefill, `6 GiB` free RAM @ 32K |

---

## Core Systems Contributions & Patches

| Patch File | Scope | Key Result |
|---|---|---|
| [`patches/pr1_vulkan_mul_mat_vec_skip.patch`](patches/pr1_vulkan_mul_mat_vec_skip.patch) | Upstream [`PR #36197`](https://github.com/ggml-org/llama.cpp/pull/36197): uniform early exit for `expert == -1` across all 17 non-fused Vulkan `mul_mat_vec*.comp` shaders | **`3,706/3,706`** correctness pass; **`1.24×–3.08×`** skipped-slot kernel speedups; **`0.996×–1.029×`** real-model parity (`LGTM` by `jeffbolznv`) |
| [`patches/breakthrough_engine.patch`](patches/breakthrough_engine.patch) | CRF-Gated MoE Cache Promotion (`LLAMA_MOE_CACHE_PROMO_MIN_CRF=12.0`) + Dual-Vulkan `IGPU_BACKING=1` + `MMV_SKIP_EXPERT` | **`15.0×–18.6×`** less PCIe 3.0 x4 upload (`12.1 → 0.65 MiB/tok`), **`95.17%`** cold misses blocked, **`61.16%`** GDDR6 hit rate from `160 MiB`, **`+10.0%`** decode |
| [`patches/pr3_inkling2_loop_layer_reuse.patch`](patches/pr3_inkling2_loop_layer_reuse.patch) | 1-line upstream fix in `src/models/inkling2-loop.cpp` registering `layer_reuse.push_back(p)` | Fixes $2\times$ `-ts` distortion and misplaced Pass 2/3 KV/conv caches; unlocks 7-split 100%-GPU execution (`5.93 tok/s`) |
| [`patches/linux_loop_aware_engine.patch`](patches/linux_loop_aware_engine.patch) | Loop-Aware Heterogeneous Placement (`LLAMA_LOOP_CORE_FIRST=1`) + `layer_reuse` fix | Doubles fast-VRAM passes (`24/48` vs `12–15/48`), **`+9.3%`** prefill vs 100%-GPU naive, **`2.32×`** wall speedup vs 1-CPU naive, scales to `-c 12288` |
| [`patches/pr4_dflash_n_outputs_vram_fix.patch`](patches/pr4_dflash_n_outputs_vram_fix.patch) | Slice `cur` to `block_size * n_blocks` before `build_logits` in `dflash.cpp` & `dflash2.cpp` + `llama-context.cpp` | Saves **`-561.5 MiB`** (DFlash) and **`-425.0 MiB`** (DFlash2) compute VRAM — fits 4.7 GB `Bolt-E4B` & 16K `Qwen3.5-4B` inside 4 GB zero-spill |
| [`patches/pr5_vulkan_moe_iq3_xxs_rows4_ksplit.patch`](patches/pr5_vulkan_moe_iq3_xxs_rows4_ksplit.patch) | 4 dedicated 16-lane Vulkan MoE kernels (`IQ2_XXS`, `IQ3_XXS`, `IQ4_XS`, `Q3_K`) + `ROWS=4` + adaptive `KSPLIT` | **`781/781`** MoE ops pass on wave32 & wave64; **`+27.3%`** on `Ling-3.0-tiny`, **`+39.3%`** on `LFM2.5-24B`, **`+14.9%`** on `Bienenelfe-Mini` |
| [`patches/pr6_vulkan_topk_moe_grouped_and_bienenelfe1.patch`](patches/pr6_vulkan_topk_moe_grouped_and_bienenelfe1.patch) | Fused 25-op grouped `topk_moe` + 50-layer pre-sigmoid logit-bias `topk_moe` | **`694/694`** `TOPK_MOE` tests pass on both GPUs; eliminates per-layer routing launch overhead |
| [`patches/pr7_vulkan_q3_k_barrier_free.patch`](patches/pr7_vulkan_q3_k_barrier_free.patch) | Barrier-free, shared-memory-free register-unpacked `mul_mat_vec_q3_k.comp` + 2× 16-bit `qs` loads | **`163/163`** `q3_K` tests pass on both GPUs; **`+25.7%`** faster on `Q3_K` down-projections (`MiniCPM5-15B` **`+26.3%`** total) |

---

## Quick-Start Production Launchers

All Linux launchers dynamically map `RX 6400` and `Vega 8` via `llama-cli --list-devices` and isolate `llama-server` inside `systemd-run --user --scope -p Slice=background.slice` so kernel-GTT memory pressure never interrupts the desktop:

```bash
# Tier 1: 55.5B Qwen4-35B-A3B (100% Dual-Vulkan GPU + 20.5B NVMe Engram, 16K/32K ctx)
CTX=32768 ./launchers/run-qwen4-55b-fast.sh

# Tier 2: 26.4B Inkling-2-Mini (LLAMA_LOOP_CORE_FIRST=1, 24/48 fast-VRAM passes)
./launchers/run-inkling2-mini-loopaware.sh

# Tier 3: 30B Dense Muse-Glimmer-1.5 + 100%-GPU DFlash-2 Q3_K_S (K=4, 10/10 Core-10)
./launchers/run-muse-glimmer-30b-dflash2.sh
```

Windows 11 launchers (`launchers/Run-*.cmd`) ship pre-configured with `LLAMA_MOE_CACHE_PROMO_MIN_CRF=12.0` and zero-WDDM-spill splits.

---

## Repository Layout

- **`paper/`** — Complete 15-page LaTeX paper (`main.tex`, `references.bib`, `sections/sec1_intro.tex`–`sec8_appendix.tex`), Matplotlib vector figure generator (`generate_figures.py`), compiled PDF (`dist/Hidden_Cliffs_Consumer_LLM_Inference_Kakad_2026.pdf`), and standalone arXiv/alphaXiv source bundle (`dist/hidden_cliffs_arxiv_source.tar.gz`).
- **`JOURNAL.md`** — Full 14-entry chronological engineering & benchmark log across Windows 11 and Ubuntu 26.04.
- **`patches/`** — All 8 clean git diffs against upstream `llama.cpp` (`pr1`, `pr3`–`pr7`, `breakthrough_engine`, `linux_loop_aware_engine`).
- **`scripts/`** — Unified `llama-server` multi-model router preset (`llama_models_preset.ini`), per-model launchers, and live dual-GPU telemetry HUD (`demo_hud.sh`).
- **`launchers/`** — Ready-to-run Linux (`.sh`) and Windows (`.cmd`) production launchers for all 3 tiers.
- **`bench/`** — Cross-platform benchmark harness (`harness.py`), 12-task deterministic auto-grader (`eval_tasks.py`), and sweep scripts (`sweep_linux*.py`, `sweep_inkling.py`, `pr1_real_model_ab.py`, `run_linux_gauntlet.py`).
- **`results/`** — 14 immutable JSONL benchmark datasets, full `-lv 4` server logs, PR `#36197` alternating A/B proof ([`results/pr1_jeffbolznv_reply.md`](results/pr1_jeffbolznv_reply.md)), and interactive HTML charts.

---

## Reproducing the Figures & Paper

```bash
# 1. Regenerate all 5 publication-grade vector figures (PDF + PNG)
python3 paper/generate_figures.py

# 2. Compile the 15-page PDF (using Tectonic or XeLaTeX + BibTeX)
cd paper && tectonic main.tex
```

---

## Citation

If you find these measurements, systems laws, or C++/Vulkan patches useful, please cite:

```bibtex
@misc{kakad2026consumerllminference,
  author       = {Aaryan Kakad},
  title        = {The Hidden Cliffs of Consumer LLM Inference: Four-Tier Heterogeneous Offloading, Frequency-Gated MoE Caching, and Speculative Dispatch Laws for 30B--55.5B Models on 4 GB Dual-GPU Silicon},
  year         = {2026},
  month        = dec,
  howpublished = {alphaXiv preprint},
  doi          = {10.83249/r55a-j372},
  url          = {https://www.alphaxiv.org/abs/2612.consumer-llm-inference}
}
```
