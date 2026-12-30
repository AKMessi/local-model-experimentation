@jeffbolznv Tested before/after on real models by swapping only `libggml-vulkan.so` on clean `master` (`3234c40`, stock `libllama.so`) on Ubuntu 26.04 / Mesa RADV `26.0.8` across both **AMD Radeon RX 6400** (RDNA 2, `Vulkan1`) and **AMD Radeon Vega 8** (GCN 5, `Vulkan0`).

### 1. Real-Model `llama-bench` (`-ngl 99 -fa 1 -p 512 -n 128`, non-ID `mul_mat_vec` path)

| Model | Device | Test | Stock `master` (t/s) | This PR (t/s) | Ratio |
|---|---|---|---:|---:|---:|
| `Qwen3.5-0.8B` (`Q4_K_M`, `r=5`) | RX 6400 | `pp512` | `3081.33 ± 44.04` | `3072.68 ± 43.11` | `0.997x` |
| `Qwen3.5-0.8B` (`Q4_K_M`, `r=5`) | RX 6400 | `tg128` | `132.76 ± 1.19` | `133.13 ± 2.00` | `1.003x` |
| `Qwen3.5-0.8B` (`Q4_K_M`, `r=5`) | Vega 8 | `pp512` | `796.62 ± 2.15` | `795.85 ± 1.39` | `0.999x` |
| `Qwen3.5-0.8B` (`Q4_K_M`, `r=5`) | Vega 8 | `tg128` | `55.60 ± 0.28` | `55.74 ± 0.36` | `1.003x` |
| `Nanbeige4.3-3B` (`Q4_K_M`, `r=3`) | RX 6400 | `pp512` | `301.43 ± 0.10` | `300.26 ± 0.06` | `0.996x` |
| `Nanbeige4.3-3B` (`Q4_K_M`, `r=3`) | RX 6400 | `tg128` | `26.09 ± 0.05` | `26.10 ± 0.02` | `1.000x` |
| `Nanbeige4.3-3B` (`Q4_K_M`, `r=3`) | Vega 8 | `pp512` | `34.81 ± 0.04` | `34.78 ± 0.03` | `0.999x` |
| `Nanbeige4.3-3B` (`Q4_K_M`, `r=3`) | Vega 8 | `tg128` | `8.52 ± 0.02` | `8.77 ± 0.11` | `1.029x` |

### 2. Real MoE Models (`MUL_MAT_ID` `mul_mat_vec_*` path, RX 6400)

Note: on current `master` (host-path `llama-moe-cache`, before Vulkan in-graph cache ops), GPU-side `--moe-cache-cpu-share` misses map to zero-filled slots (`>= n_slots`) rather than `-1` sentinel IDs. So real MoE runs on `master` validate the `MUL_MAT_ID` `skip=0` non-regression path across `iq1_m`, `iq2_xxs`, `iq2_xs`, `iq2_s`, `iq3_xxs`, and `iq3_s` (while `test-backend-ops` covers the `1.3x–3.1x` `skip=1` speedup when `-1` IDs are emitted, e.g. two-pass in-graph cache / `cpu_ids`):

**Per-kernel GPU decode timings (`GGML_VK_PERF_LOGGER=1`, `Qwen4-35B-A3B UD-IQ1_M`, RX 6400, 2,032–4,068 calls/kernel):**

| Real-Model `MUL_MAT_ID_VEC` Kernel | Stock `master` (us) | This PR (us) | Speedup |
|---|---:|---:|---:|
| `iq1_m` (`m=512, n=8, k=2048`) | `106.36` | `108.29` | `0.98x` |
| `iq2_xxs` (`m=2048, n=8, k=512`) | `211.65` | `200.25` | `1.06x` |
| `iq2_xxs` (`m=512, n=8, k=2048`) | `151.81` | `147.73` | `1.03x` |
| `iq2_xs` (`m=2048, n=8, k=512`) | `209.60` | `207.26` | `1.01x` |
| `iq2_xs` (`m=512, n=8, k=2048`) | `165.66` | `157.26` | `1.05x` |
| `iq2_s` (`m=2048, n=8, k=512`) | `299.56` | `285.13` | `1.05x` |
| `iq2_s` (`m=512, n=8, k=2048`) | `185.07` | `171.07` | `1.08x` |

**End-to-end `llama-server` (`-dev Vulkan1 -cmoe --moe-cache-mib 1500 --moe-cache-cpu-share 0.5`, mean of 2 alternating reps, greedy):**
- `Qwen4-35B-A3B UD-IQ1_M`: `prose tg192` `6.21 -> 6.78 t/s`, `1.5K pp` `29.95 -> 29.29 t/s`
- `Qwen4-35B-A3B UD-IQ2_XXS`: `code tg192` `5.05 -> 5.11 t/s`, `prose tg192` `6.34 -> 6.49 t/s`, `1.5K pp` `26.45 -> 26.64 t/s`

Takeaway: zero regression across both RDNA 2 and GCN 5 on real dense (`llama-bench` `0.996x–1.029x`) and MoE (`MUL_MAT_ID_VEC` `0.98x–1.08x`) models when `skip=0`, with the `1.3x–3.1x` `skip=1` speedup ready whenever `-1` skipped expert IDs are passed.
