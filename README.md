# The Hidden Cliffs of Consumer LLM Inference

**Four-Tier Heterogeneous Offloading, Frequency-Gated MoE Caching, and Speculative Dispatch Laws for 30B–55.5B Models on 4 GB Dual-GPU Silicon**

**Author:** Aaryan Kakad (`Independent Researcher`, `kakadaaryan10@gmail.com`)  
**Paper PDF (15 pages):** [`paper/dist/Hidden_Cliffs_Consumer_LLM_Inference_Kakad_2026.pdf`](paper/dist/Hidden_Cliffs_Consumer_LLM_Inference_Kakad_2026.pdf)  
**arXiv / alphaXiv LaTeX Source Bundle:** [`paper/dist/hidden_cliffs_arxiv_source.tar.gz`](paper/dist/hidden_cliffs_arxiv_source.tar.gz)  
**Upstream `llama.cpp` PR (`LGTM` approved):** [`ggml-org/llama.cpp#36197`](https://github.com/ggml-org/llama.cpp/pull/36197)

---

## Overview

This repository contains the complete experimental artifacts, C++/GLSL patches, immutable raw benchmark logs, lab journal, production launchers, and publication-grade LaTeX manuscript for deploying **30B–55.5B frontier LLMs** interactively on a commodity **4 GB discrete GPU + integrated APU + 16 GiB DDR4-3200 + NVMe SSD** desktop (AMD Ryzen 3 3200G / Vega 8 + Radeon RX 6400 4 GB) across **Windows 11 (AMDVLK)** and **Ubuntu 26.04 LTS (Mesa RADV)**.

### Headline Three-Tier Local Frontier (12-Task Auto-Graded Gauntlet)

| Tier / Model | Architecture | OS & Placement | Decode Speed | 10.6K Repo Prefill | Core-10 | All-12 | Notes |
|---|---|---|---|---|---|---|---|
| **Baseline:** `Nanbeige4.3-3B-Q4_K_M` | 3B Dense Full-Attn | Win 11 Dual-GPU | `10.5 tok/s` | `4.45 tok/s` (T/O) | `6/10` | `6/12` | Quadratic $O(N^2)$ collapse at 9.2K |
| **Tier 1 (Speed & 32K):** `Qwen4-35B-A3B` (`UD-IQ1_M`) | 55.5B (35B MoE + 20.5B NVMe Engram) | Ubuntu 100% GPU (`-ub 256`) | **`12.20 tok/s`** (`11.89` @ 32K) | **`76.0 tok/s`** ($17\times$ vs 3B) | `7/10` (Win) / `5/10*` (Lx) | **`2/2` 10.6K PASS** | $4.05\times$ faster 10.6K repo than Windows; `6.0 GiB` free RAM @ 32K |
| **Tier 2 (Looped MoE):** `Inkling-2-Mini` (`UD-IQ3_XXS`) | 26.4B $3\times$-Looped MoE (24→48L) | Ubuntu `LLAMA_LOOP_CORE_FIRST=1` | `5.6 tok/s` (`5.93` 100% GPU) | `16.4 tok/s` | **`7/10`** | **`8/12`** | Upstream `layer_reuse` fix + $24/48$ fast-VRAM passes (`2.32×` faster wall) |
| **Tier 3 (Oracle):** `Muse-Glimmer-1.5-30B` + `DFlash-2` (`Q3_K_S`) | 30B Dense + Block Diffusion | Ubuntu 100% GPU ($K=4$, $B=5$) | **`2.8–4.41 tok/s`** (`+92%` vs Win) | `20.5 tok/s` (1.3K) | **`10/10 (100%)`** | `10/10` (`-c 4K`) | `4/4` coding, `4/4` math, `2/2` JSON; obeys Vulkan $B \le 8$ law |

---

## Core Systems Contributions & Patches

| Patch File | Scope | Key Result |
|---|---|---|
| [`patches/pr1_vulkan_mul_mat_vec_skip.patch`](patches/pr1_vulkan_mul_mat_vec_skip.patch) | Upstream [`PR #36197`](https://github.com/ggml-org/llama.cpp/pull/36197): uniform early exit for `expert == -1` across all 17 non-fused Vulkan `mul_mat_vec*.comp` shaders | **`3,706/3,706`** correctness pass; **`1.24×–3.08×`** skipped-slot kernel speedups; **`0.996×–1.029×`** real-model parity (`LGTM` by `jeffbolznv`) |
| [`patches/breakthrough_engine.patch`](patches/breakthrough_engine.patch) | CRF-Gated MoE Cache Promotion (`LLAMA_MOE_CACHE_PROMO_MIN_CRF=12.0`) + Dual-Vulkan `IGPU_BACKING=1` + `MMV_SKIP_EXPERT` | **`15.0×–18.6×`** less PCIe 3.0 x4 upload (`12.1 → 0.65 MiB/tok`), **`95.17%`** cold misses blocked, **`61.16%`** GDDR6 hit rate from `160 MiB`, **`+10.0%`** decode |
| [`patches/pr3_inkling2_loop_layer_reuse.patch`](patches/pr3_inkling2_loop_layer_reuse.patch) | 1-line upstream fix in `src/models/inkling2-loop.cpp` registering `layer_reuse.push_back(p)` | Fixes $2\times$ `-ts` distortion and misplaced Pass 2/3 KV/conv caches; unlocks 7-split 100%-GPU execution (`5.93 tok/s`) |
| [`patches/linux_loop_aware_engine.patch`](patches/linux_loop_aware_engine.patch) | Loop-Aware Heterogeneous Placement (`LLAMA_LOOP_CORE_FIRST=1`) + `layer_reuse` fix | Doubles fast-VRAM passes (`24/48` vs `12–15/48`), **`+9.3%`** prefill vs 100%-GPU naive, **`2.32×`** wall speedup vs 1-CPU naive, scales to `-c 12288` |

---

## Repository Layout

- **`paper/`** — Complete LaTeX paper (`main.tex`, `references.bib`, `sections/sec1_intro.tex`–`sec8_appendix.tex`), reproducible Matplotlib vector figure generator (`generate_figures.py`), compiled PDF (`dist/Hidden_Cliffs_Consumer_LLM_Inference_Kakad_2026.pdf`), standalone arXiv/alphaXiv tarball (`dist/hidden_cliffs_arxiv_source.tar.gz`), and [`ALPHAXIV_PUBLISH_GUIDE.md`](paper/ALPHAXIV_PUBLISH_GUIDE.md).
- **`JOURNAL.md`** — Full 14-entry chronological engineering & benchmark log across Windows 11 and Ubuntu 26.04.
- **`patches/`** — All 4 clean git diffs against upstream `llama.cpp`.
- **`launchers/`** — Ready-to-run Linux (`.sh`, cgroup-isolated via `systemd-run background.slice`) and Windows (`.cmd`) production launchers for all 3 tiers.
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
