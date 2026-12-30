# alphaXiv & arXiv Publishing Guide — *The Hidden Cliffs of Consumer LLM Inference*

This guide contains everything needed to publish your 15-page paper cleanly on **alphaXiv** (`https://www.alphaxiv.org/@aaryan-kakad`) and optionally cross-list on **arXiv.org**, with zero formatting or metadata mistakes.

---

## 1. Ready-to-Upload Files

- **Compiled Camera-Ready PDF (15 pages, 460 KB, vector figures):**
  `paper/dist/Hidden_Cliffs_Consumer_LLM_Inference_Kakad_2026.pdf`
- **Self-Contained LaTeX Source Bundle (270 KB, includes `main.bbl` + all `.tex` + vector `.pdf` figures, verified standalone compile):**
  `paper/dist/hidden_cliffs_arxiv_source.tar.gz`
- **Source Manuscript & Figure Generator:**
  `paper/main.tex`, `paper/references.bib`, `paper/sections/sec1_intro.tex`–`sec8_appendix.tex`, `paper/generate_figures.py`

---

## 2. Exact Copy-Paste Submission Metadata

### Title
```text
The Hidden Cliffs of Consumer LLM Inference: Four-Tier Heterogeneous Offloading, Frequency-Gated MoE Caching, and Speculative Dispatch Laws for 30B–55.5B Models on 4 GB Dual-GPU Silicon
```

### Authors & Affiliation
- **Author:** `Aaryan Kakad`
- **Affiliation:** `Independent Researcher`
- **Contact Email (only if submission form requires one; omitted from PDF):** `aaryankakad1@gmail.com`

### Categories / Subject Areas
- **Primary Category:** `cs.LG` (Machine Learning) — or `cs.DC` (Distributed, Parallel, and Cluster Computing) if submitting as a pure systems track paper. (`cs.LG` gives maximum discovery on alphaXiv; add `cs.DC`, `cs.AR`, and `cs.PF` as secondary tags.)
- **Secondary Categories:** `cs.DC` (Distributed, Parallel, and Cluster Computing), `cs.AR` (Hardware Architecture), `cs.PF` (Performance)

### Plain-Text Abstract (Copy-Paste Ready — Zero LaTeX Macros)
```text
Deploying frontier 30B–55.5B language models locally on entry-level consumer PCs—such as a 4 GB discrete GPU (AMD RX 6400 over PCIe 3.0 x4) paired with an integrated APU (Ryzen 3 3200G / Vega 8, 16 GiB DDR4-3200) and an NVMe SSD—is widely assumed to be infeasible beyond 3B–8B dense models. Through a controlled, cross-OS systems investigation spanning Windows 11 (AMDVLK) and Ubuntu 26.04 (Mesa RADV) across four model architectures (Qwen4-35B-A3B 55.5B hybrid MoE + 20.5B NVMe Engram, Muse-Glimmer-1.5-30B dense + DFlash-2, Inkling-2-Mini 26.4B 3x-looped MoE + DSpark, and a 3B dense control), we uncover five undocumented hardware, driver, and runtime cliffs and eliminate them with concrete C++/Vulkan engine interventions.

First, we expose an OS-driven placement inversion: Windows WDDM silently demotes RX 6400 allocations past ~2.1 GiB (causing 5x–8.4x collapses despite VK_EXT_memory_budget reporting 3.44 GiB free), whereas moving display output to Vega 8 under Linux Mesa RADV reclaims 4,077 MiB (99.5%) of GDDR6 while imposing a ~2.0 ms/split cross-GPU penalty that shifts optimal placement from 82-split Hot-Spine (Windows) to 4-split Contiguous 100%-GPU execution (Linux). Second, we contribute three engine fixes to llama.cpp: (i) MMV_SKIP_EXPERT across 17 non-fused Vulkan mul_mat_vec shaders (PR #36197, approved LGTM), yielding 1.24x–3.08x skipped-slot kernel speedups with zero dense regression (0.996x–1.029x); (ii) CRF-gated MoE cache promotion (tau = 12.0), blocking 95.17% of cold misses, cutting PCIe 3.0 x4 uploads by 15.0x–18.6x (12.1 -> 0.65 MiB/tok across 52,500 lookups), sustaining a 61.16% GDDR6 hit rate from 160 MiB, and lifting 55.5B decode by +10.0%; and (iii) a 1-line upstream multi-GPU layer_reuse bug fix for inkling2_loop plus Loop-Aware Placement (LLAMA_LOOP_CORE_FIRST=1), doubling fast-VRAM effective passes (24/48 vs. 12–15/48) and yielding +9.3% prefill over 100%-GPU naive splitting and 2.32x wall-clock speedups under 1-CPU budgets. Third, we quantify two speculative decoding physics laws on consumer Vulkan silicon: MoE Expert-Union Bandwidth Amplification explains why speculative verification boosts 30B dense decoding by +92% (2.30 -> 4.41 tok/s) yet loses on both 256-expert and 128-expert MoEs even at 96.9% acceptance, while crossing batch size B = 8 -> 9 (K = 6 -> 8) triggers a 2.42x Vulkan mat-vec-to-GEMM dispatch cliff (4.28 -> 1.77 tok/s at 92.5% acceptance).

On a deterministic 12-task auto-graded coding, math, JSON, and 10.6K-token multi-file repository gauntlet, our stack establishes a three-tier local frontier: (1) 55.5B Qwen4-35B-A3B runs 100% on GPU at 12.20 tok/s decode, 75.8–76.0 tok/s prefill (4.05x faster than Windows, 17x faster than the 3B baseline's quadratic collapse), 2/2 PASS on 10.6K repository tasks, and 32K context at 11.89 tok/s; (2) 26.4B looped Inkling-2-Mini scores 8/12 (7/10 Core-10) at 5.6 tok/s; and (3) 30B dense Muse-Glimmer-1.5 + 100%-GPU DFlash-2 (K=4) achieves a perfect 10/10 (100.0%) on Core-10 at 2.8–4.41 tok/s.
```

### Associated Code & Published Links
- **Published alphaXiv Page:** `https://www.alphaxiv.org/abs/2612.consumer-llm-inference`
- **Official DataCite DOI:** `https://doi.org/10.83249/r55a-j372` (`10.83249/r55a-j372`)
- **Direct PDF:** `https://www.alphaxiv.org/abs/2612.consumer-llm-inference.pdf`
- **GitHub Repository (all patches, scripts, launchers, raw JSONL logs):** `https://github.com/AKMessi/local-model-experimentation`
- **Upstream `llama.cpp` PR (`LGTM` approved):** `https://github.com/ggml-org/llama.cpp/pull/36197`
- **Author Profile:** `https://www.alphaxiv.org/@aaryan-kakad` · **ORCID:** `https://orcid.org/0009-0002-5198-3732`

---

## 3. Step-by-Step Publishing Checklist on alphaXiv

1. **Push the Latest Repository State First (Important!):**
   Your paper's title block and Appendix Table 10 cite `https://github.com/AKMessi/local-model-experimentation` for all 4 patches (`patches/*.patch`), 14 raw JSONL logs (`results/*.jsonl`), Linux/Windows launchers (`launchers/`), and `JOURNAL.md`. Before clicking Submit on alphaXiv, make sure those commits are pushed to your public GitHub repository so reviewers and readers clicking the URL immediately find every referenced file!
2. **Sign in to alphaXiv (`https://www.alphaxiv.org`):**
   Go to your profile (`@aaryan-kakad`) and open **Submit / Publish Paper** (alphaXiv's native direct preprint publishing requires no arXiv endorsement).
3. **Choose the Correct Track (Important Policy Note):**
   alphaXiv screens submissions for track alignment:
   - **Human-written Track:** Permits AI assistance for coding, drafting, editing, figures, and literature lookup, *provided you personally review, verify, edit, and take full intellectual ownership* of the text, claims, and experimental results. Read through all 15 pages of the PDF and adjust any phrasing you want in your own voice before submitting on this track.
   - **AI Track:** Intended for papers autonomously executed and authored by AI agents.
   Pick the track that accurately matches how you finalize and own the submission so it sails cleanly through alphaXiv's baseline moderation check.
4. **Upload the PDF & Paste Metadata:**
   - Upload `paper/dist/Hidden_Cliffs_Consumer_LLM_Inference_Kakad_2026.pdf` (15 pages, all fonts embedded, clickable links, vector PDF figures).
   - Paste the exact **Title**, **Plain-Text Abstract**, **Primary/Secondary Categories** (`cs.LG`, `cs.DC`, `cs.AR`, `cs.PF`), and **GitHub Repo URL** from Section 2 above.
5. **Verify Preview & Publish:**
   Verify all 5 vector figures (`Fig. 1`–`Fig. 5`), 10 tables (`Table 1`–`Table 10`), and 12 numbered references render cleanly in alphaXiv's viewer, then submit!
6. **(Optional) Cross-List to arXiv.org:**
   If you also submit to arXiv.org, upload `paper/dist/hidden_cliffs_arxiv_source.tar.gz` (it already bundles `main.bbl`, all `sections/*.tex`, and vector `figures/*.pdf`, and has been verified to compile cleanly in an isolated directory).
