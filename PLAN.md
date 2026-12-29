# Project Plan: Pushing Frontier Local LLMs on RX 6400 + Vega 8 + Ryzen 3 3200G + NVMe

## 1. Empirical Hardware & Software Audit (Verified)

Your machine has a **4-tier heterogeneous memory and compute hierarchy** that standard local-LLM guides completely misconfigure:

| Tier | Hardware | Usable Capacity | Effective Bandwidth | Role in Our Architecture |
| :--- | :--- | ---: | ---: | :--- |
| **Tier 0** | **RX 6400 (`Vulkan0`, RDNA 2)** | **~3.2–3.4 GiB** *(~3.85 GiB if display moves to iGPU)* | **~105–120 GB/s** (128 GB/s GDDR6 + 16 MB Infinity Cache) | Always-active "hot spine" (Attention / Gated DeltaNet / SWA, shared experts, KV cache, DFlash/DFlash-2/MTP drafter, hot-expert cache) |
| **Tier 1** | **Vega 8 iGPU (`Vulkan1`, GCN 5)** | **~7.5–8.2 GiB** *(8,920 MiB Vulkan pool: 1.75 GiB UMA + 6.71 GiB shared DDR4-3200)* | **~35–42 GB/s** (**2.1× faster gen / 4.1× faster prefill than CPU** per your own `Nanbeige` & `SenseNova` benchmarks) | Bulk layers / sparse routed MoE experts — **bypassing the weak Zen+ CPU completely** |
| **Tier 2** | **Ryzen 3 3200G (`CPU`, 4c/4t Zen+)** | Remaining free DDR4 | **~10–15 GB/s** (half-rate 128-bit AVX2) | **Zero heavy GEMV.** O(1) lookup tables (`token_embd`, Engram index lookup) + orchestration only |
| **Tier 3** | **`C:` NVMe (`EVMNV/256GB`) & `F:` SATA SSD (`EVM25/512GB`)** | **24.5 GB free (`C:`)** + **61.2 GB free (`F:`)** | NVMe high 4K IOPS (`C:`) + bulk SSD (`F:`) | `C:` NVMe = zero-RAM on-demand **20.5B Engram** (`--ple -lzm on -lm dio`); `F:` SSD = model backbones & drafters *(avoid spinning HDD `D:`)* |

**Hard Silicon Budget (Zero-Thrash):**
- **~10.8–11.5 GiB** pure dual-GPU accelerated memory (`Vulkan0 + Vulkan1`, with browser tabs closed) — expandable to **~11.8–12.1 GiB** with zero-cost VRAM hygiene.
- **Critical Cliff (already proven in your `BENCHMARKS.md`):** Spilling even ~100 MiB from RX 6400 into Windows Shared GPU Memory over PCIe 3.0 x4 collapses decode by 5×–10×. We lock `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` + explicit placement (`-fit off`).
- **Pre-installed Runtime Advantage:** Your WinGet `llama.cpp 1.1.1-dev (build 13095)` already compiles in `ggml-vulkan.dll`, `qwen4`, `engram`/`--ple`/`-lzm`, `muse`/`glimmer`, `flint`, `gemma4`, `inkling`, `dflash`, `dflash2`, `dspark`, `mtp`, `--moe-cache-mib`, and `-lm dio`. Local datasets (`MATH-500`, `ai2_arc`, `gsm8k`, `wikitext`) and toolchains (`cmake`, `ninja`, `gcc/g++`, `python 3.11`, `uv`, `cargo`) are already on disk.

---

## 2. The Core Decision: Four-Contender Frontier Tournament (Dec 2026)

Instead of settling for 3B–9B dense models (your current `Nanbeige4.2/4.3-3B` and `SenseNova-Loop-9B` baselines), we target **26B–55.5B frontier December 2026 models** that exploit **four distinct architectural breakthroughs** uniquely matched to this PC:

| Rank / Track | Model & Quant (Exact HF Size) | Active / Total Params | Speculative Booster | Key Benchmarks (Base) | Why It Could Win on THIS Rig | Key Risk to Test |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Track 1 — The Bandwidth-Wall Hack (Max Raw Intelligence)** | **`Meta Muse-Glimmer-1.5-30B`** (`UD-IQ2_XXS` = **10.00 GiB**) | 30B / 30B Dense *(13/52 full attn → 13 KiB/tok KV, 1M ctx, vision+video)* | **`DFlash-2`** (`1.75 GiB` Q4_K_M → **re-quantize to ~1.1 GiB**!) | **AA Index: 34**, **Terminal-Bench 4.1: 34.9%**, **DeepSWE v1.1: 74.1%**, **AutomationBench: 65.0%** | **Strongest model <95B.** Uses **68% fewer thinking tokens/task** than Qwen4. DFlash-2 verifies a whole block in **1 dense weight pass**, exploiting the **5.2×–8.8× batched compute headroom** empirically proven on your Vega 8 + RX 6400 (~4.5 raw → **~12–18 eff. tok/s**, wall-clock like 40+ tok/s!). | 2-bit quality drop on dense 30B; fitting target + quantized DFlash-2 inside ~11.2 GiB. |
| **Track 2 — The 4-Tier 55.5B Monster (All-Around + 1M Context)** | **`Qwen4-35B-A3B`** *(Dec 28 UD3.5)* (`UD-IQ1_M` = **10.68 GiB** or `UD-IQ2_XXS` = **11.55 GiB** backbone) | **3B active / 55.5B total** *(35B MoE + **20.5B NVMe Engram**, 75% Gated DeltaNet, 1M ctx, vision+video)* | **Built-in MTP** (0.49 GiB, 77% acc.) **or `DFlash`** (**0.22 GiB**!) | **AA Index: 25**, **GPQA ~87%**, **MMLU-Pro ~85–87%**, **DeepSWE: 61.8%**, **TB 4.1: 21.2%** | Uses **all 4 hardware tiers simultaneously**: RX 6400 (GDN/QSA/shared exp/DFlash), Vega 8 (256 routed experts → ~1 GB read/tok → **~18–28+ tok/s**), CPU (index only), **`C:` NVMe** (10.73 GiB Engram at **0 MB RAM**, <0.1 ms/tok!). Mix-n-match **Q5_1 Engram** for free on NVMe! | `UD-IQ1_M` / `UD-IQ2_XXS` reasoning/tool-call degradation; Vulkan `-ot` sync overhead. |
| **Track 3 — Pure Coding Speed Demon (Ultra-Sparse 40B)** | **`Recursive Flint 1.1`** (`UD-IQ2_XXS` = **11.09 GiB** or `UD-IQ1_M` = **10.62 GiB**) | **2.5B active / 39.8B total** *(top-6/256 experts, 35/49 layers 513-tok SWA, 256K ctx)* | N-gram / prompt-lookup (code edits) | **SWE-bench Verified: 76.6%**, **SWE-bench Pro v2: 91.5%**, **TB 2.1: 64.5%**, **IFEval: 96.2%** | Lowest active weight read of any 40B model (**~0.85 GB/token** → **~25–35+ tok/s** across RX 6400 + Vega 8). Built specifically for coding agents with ≤0.4% tool-call errors. | Text-only; 2-bit coding precision vs 3-bit Gemma 4 / 2-bit Glimmer. |
| **Track 4 — Zero-Compromise True 3-Bit Safety Net** | **`Gemma 4 26B-A4B-it`** (`UD-IQ3_S` = **10.51 GiB** — **TRUE 3-BIT!**) | **3.8B active / 25.2B total** *(128 experts, 1024-tok SWA, 256K ctx, vision)* | **`DFlash`** (**0.25 GiB** Q4_K_M) or **MTP** (0.43 GiB) | **MMLU-Pro: 82.6%**, **GPQA: 82.3%**, **AIME 2026: 88.3%**, **LiveCodeBench: 77.1%** | **Zero 2-bit quantization cliff.** Entire 3-bit model + 250 MB DFlash = **10.76 GiB** → 100% resident inside RX 6400 + Vega 8 with roomy KV cache. | Lower agentic SWE-bench than Flint/Glimmer/Qwen4; slightly more active params (3.8B). |

*(Control Baselines: Your existing `Nanbeige4.3-3B-Q4_K_M` + `SenseNova-Loop-9B-Q4_K_M`, so we empirically prove our winning frontier setup beats them on real task accuracy, not just parameter count.)*

---

## 3. Five Genuine Systems-Engineering Innovations to Build & Benchmark

### Innovation 1: Zero-Cost VRAM & Vulkan Hygiene (+500–700 MiB Tier-0 GDDR6)
- **Disable the 12 Vulkan overlay layers** detected in `vulkaninfo` (`GalaxyOverlay`, `OBS`, `Overwolf`, `RTSS`, `EOS`, `Steam`) in our launcher environment so Vulkan pipelines compile cleanly with zero hook overhead.
- **Optional Hardware Hack:** Plugging the display into the **motherboard HDMI/DP (Vega 8)** instead of the RX 6400 frees ~600 MiB of desktop/DWM VRAM on the RX 6400 (`3.3 GiB → ~3.85–3.95 GiB` uncontested GDDR6!).
- **Strict Multi-Drive Storage Tiering:** Backbones + drafters on `F:` SATA SSD; Qwen4's `10.73 GiB` Engram shard on `C:` NVMe via `--ple C:\engram\... -lzm on -lm dio`.

### Innovation 2: Dual-Vulkan "Hot-Spine / Cold-Experts" Topology (Replacing CPU Offload with Vega 8)
- Standard MoE offloading pushes experts to `CPU` (`-cmoe`), which dies at ~10–15 GB/s on a 4-core Zen+ Ryzen 3 3200G.
- We systematically sweep **three dual-GPU placement topologies** on `Vulkan0` (RX 6400) + `Vulkan1` (Vega 8):
  1. **Hot-Spine `-ot` Split:** Pin 100% of attention/GDN/SWA + shared experts + routers + output + KV cache + drafter on `Vulkan0`; map routed experts `blk\.\d+\.ffn_.*_exps\.=Vulkan1`.
  2. **Contiguous Layer Split (`-sm layer -ts`):** Compare directly against Hot-Spine to measure whether Vulkan cross-device graph syncs per layer outweigh GDDR6 attention residency.
  3. **Hybrid `--moe-cache-mib` + Vega 8:** Benchmark `llama.cpp`'s built-in GPU LRU expert cache (`--moe-cache-mib`).

### Innovation 3: Dense 30B Bandwidth-Wall Bypass via Re-Quantized `DFlash-2`
- Re-quantize `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.75 GiB) down to `IQ4_XS` / `Q3_K_M` (~1.05–1.20 GiB) using `llama-quantize`, pin it to `Vulkan0` (RX 6400), and sweep draft block sizes `K ∈ {4, 6, 8, 12}` against `Muse-Glimmer-1.5-30B UD-IQ2_XXS` (10.00 GiB split across `Vulkan0 + Vulkan1`).
- Converts memory-bandwidth-starved dense decoding into compute-amortized block verification.

### Innovation 4: Custom `llama.cpp` C++ Engine Mod (Phase 3 — Moonshot!)
Just like your custom `SenseNova-Loop` patch unlocked a 3.5× speedup (`1.90 → 6.60 tok/s`), if Phase 2 profiling shows either **Vulkan graph-sync bubbles** or **MoE quantization/cache bottlenecks**, we build **one of two novel C++ extensions** on top of `llama.cpp`:
- **Option 4A — Dual-Vulkan Tiered MoE LRU Cache:** Patch `--moe-cache-mib` so `Vulkan0` (RX 6400) caches hot experts while **cache misses execute on `Vulkan1` (Vega 8 @ 40 GB/s)** instead of falling back to the 12 GB/s Zen+ CPU.
- **Option 4B — Profile-Guided Hot-Expert GGUF Surgery (Zero-Stall Static Mixed-Precision Tiering):**
  - Experts in a 128/256-expert MoE are permutation-invariant and follow a Zipf activation curve (~25% of experts handle ~65% of token passes).
  - Profile expert routing frequencies on coding + reasoning prompts → write a Python GGUF repacker + small `llama.cpp` graph split that divides each layer's `ffn_*_exps` into:
    - **`hot_exps` (top ~20–25% most frequent experts)** → kept at **IQ4_XS / Q4_K precision** and pinned permanently to **RX 6400 GDDR6 (`Vulkan0`)**!
    - **`cold_exps` (tail 75–80% experts)** → compressed to **IQ1_M / IQ2_XXS** on **Vega 8 (`Vulkan1`)**!
  - Result: **4-bit accuracy on ~65% of active tokens, zero runtime PCIe cache-miss uploads, and 100% of RX 6400 GDDR6 spent on highest-value compute** — at the same ~10.5 GiB total footprint!

### Innovation 5: Rigorous Quality × Wall-Clock Speed Evaluation Harness (No Blind `tok/s` Chasing)
Build a reproducible Python benchmark suite in `E:\coding\local model experimentation\bench\` that evaluates every candidate + your existing `Nanbeige4.3-3B` / `SenseNova-Loop-9B` baselines on:
1. **Executable Coding & Debugging** (10 multi-step Python/C++ problems verified by unit tests, pass@1)
2. **Hard Math & Science Reasoning** (20 stratified problems sampled from your already-cached `MATH-500` & `ai2_arc` HuggingFace datasets)
3. **Agentic Tool-Calling & Strict JSON** (schema validity + zero repetition-loop rate — explicitly catches 2-bit/1-bit collapse!)
4. **Long-Context Recall & Speed at 8K–16K Filled Context** (prefill tok/s, decode tok/s, needle/code retrieval)
5. **Wall-Clock Time-to-Correct-Answer** (`(prefill_s + gen_tokens / gen_tok_s)` weighted by pass rate — the only metric that actually matters!)

---

## 4. Phased Execution Roadmap

### Phase 0: System Baseline & Micro-Benchmarks (~15 min, Zero Downloads)
- Measure raw `Vulkan0`, `Vulkan1`, `C:` NVMe random-4K IOPS, and baseline `Nanbeige4.3-3B` / `SenseNova-Loop-9B` scores on our eval harness.
- Verify clean-Vulkan launcher environment (disabling the 12 overlay layers) and check exact free VRAM/RAM with browser closed.

### Phase 1: Shootout Round 1 — Pick 2 Lead Contenders (~45 min)
- Pull our top 2 contenders (recommended opening pair: **Track 1 `Muse-Glimmer-1.5-30B UD-IQ2_XXS` + `DFlash-2`** vs **Track 2 `Qwen4-35B-A3B UD-IQ1_M/UD-IQ2_XXS` + NVMe Engram + `DFlash`/MTP**, or swap in **Track 3 `Flint 1.1`** / **Track 4 `Gemma 4 26B-A4B UD-IQ3_S`** depending on your priority!).
- Store backbones on `F:\models\`, Qwen4 Engram on `C:\engram\`.

### Phase 2: Placement, Speculation & KV-Cache Sweep (~60 min)
- Sweep `Vulkan0`/`Vulkan1` tensor splits (`-ts`, `-ot` Hot-Spine, `--moe-cache-mib`), `-fa on/off`, `-ub` microbatch, KV cache (`f16` vs `q8_0`), and speculative modes (`DFlash-2` block size, `DFlash`, native `MTP`, re-quantized drafters).
- Run the full 5-axis quality + wall-clock harness on the top tuned configs.

### Phase 3: Custom `llama.cpp` Engine Innovation (Optional Moonshot, ~2–3 hrs)
- Based on the exact bottleneck discovered in Phase 2, build and benchmark **Option 4A (Dual-Vulkan MoE LRU Cache)** or **Option 4B (Profile-Guided Hot-Expert GGUF Repacking & Mixed-Precision Tiering)** from source using your installed `cmake` + `ninja` + `gcc`/Vulkan toolchain.

### Phase 4: Production Packaging
- Generate clean, verified `.cmd` interactive CLI + OpenAI-compatible `llama-server` launchers (matching your `D:\models\nanbeige` & `D:\models\sensenova` workflow) + final `BENCHMARKS.md` with charts and reproducible raw JSONL logs.
