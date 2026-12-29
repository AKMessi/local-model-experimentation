## Overview

In the non-fused Vulkan `mul_mat_vec` `MUL_MAT_ID` shaders, skipped expert slots (`id == -1`) now zero their output rows and return at the start of `main()`. Previously, skipped workgroups clamped `expert_id` to `0`, initialized IQ lookup tables in shared memory, read and dequantized all weights of expert `0`, ran the full reduction, and discarded the sum at `store_output`.

The previous path clamped `-1` in `get_offsets` and zeroed the result only at the final store:

https://github.com/ggml-org/llama.cpp/blob/b20d25c0039729d5377509de1e1cd3fb6fe7e910/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_base.glsl#L74-L78

https://github.com/ggml-org/llama.cpp/blob/b20d25c0039729d5377509de1e1cd3fb6fe7e910/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_base.glsl#L115-L123

A new `skip_expert(first_row)` helper in `mul_mat_vec_base.glsl` runs at the top of `main()` in all 17 `mul_mat_vec*.comp` shaders that include it. Because `expert_i0 = gl_WorkGroupID.y` is uniform across the workgroup, skipped workgroups exit before `init_iq_shmem()` and `compute_outputs()`, writing zeros through `store_result()` so `bf16` outputs and generated epilogues stay unchanged. When `expert >= 0`, `skip_expert()` caches `expert_id` for `get_offsets()`, and `store_output()` drops the redundant `expert_skip` branch. When `MUL_MAT_ID` is not defined, `skip_expert()` returns `false`.

## Additional information

This matches the `if (expert >= 0)` guard already used in the fused `mul_mat_vec_moe.comp` shader and complements #35461 (Metal) for workloads that pass `-1` slots to non-fused `MUL_MAT_ID` kernels, such as MoE expert caching with `--moe-cache-cpu-share` or expert-masked MoE layers. Existing `test-backend-ops` correctness tests already pre-fill skipped outputs with `NaN` and verify `MUL_MAT_ID`, `MUL_MAT_ID_FUSION`, and `MUL_MAT_ID_SHARED` against CPU. This PR also adds decode-size `skip=true` perf cases across five shader families (`F16`, `Q4_0`, `Q4_K`, `IQ1_M`, `IQ4_XS`) in `tests/test-backend-ops/gemm.cpp`.

Tested on Windows 11 with Vulkan backend on AMD Radeon RX 6400 (`Vulkan0`, RDNA 2, warp 32, int dot on) and AMD Radeon Vega 8 Graphics (`Vulkan1`, GCN 5, warp 64, int dot off). End-to-end MoE cache inference with `--moe-cache-mib` and `--moe-cache-cpu-share` was also verified on `Qwen4-35B-A3B` (`UD-IQ1_M` and `UD-IQ2_XXS`). On the 8 non-skipped `n_mats=256, n=1, skip=0` control cases (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`), `after/before` stayed within `0.988..1.035` on `Vulkan0` and `0.989..1.026` on `Vulkan1`.

<details>
<summary>Correctness tests and alternating perf measurements (RX 6400 Vulkan0 and Vega 8 Vulkan1, Windows 11)</summary>

Correctness (`VK_LOADER_LAYERS_DISABLE=~implicit~`):

```sh
test-backend-ops test -o MUL_MAT_ID -b Vulkan0        # 1814/1814 tests passed
test-backend-ops test -o MUL_MAT_ID_FUSION -b Vulkan0 # 14/14 tests passed
test-backend-ops test -o MUL_MAT_ID_SHARED -b Vulkan0 # 25/25 tests passed
test-backend-ops test -o MUL_MAT_ID -b Vulkan1        # 1814/1814 tests passed
test-backend-ops test -o MUL_MAT_ID_FUSION -b Vulkan1 # 14/14 tests passed
test-backend-ops test -o MUL_MAT_ID_SHARED -b Vulkan1 # 25/25 tests passed
```

`test-backend-ops perf -o MUL_MAT_ID -b Vulkan0 -p "n_mats=64"` (mean of 2 alternating runs, us/run; `skip=1` masks 37.5% of slots at `n=1`, 68.75% at `n=2`, and 50% at `n=4`):

| type_a | m | n | k | before | after | after/before |
|---|---:|---:|---:|---:|---:|---:|
| f16 | 512 | 1 | 2048 | 41.61 | 27.51 | 0.661 |
| f16 | 2048 | 1 | 512 | 54.50 | 37.98 | 0.697 |
| q4_0 | 512 | 1 | 2048 | 32.14 | 23.22 | 0.722 |
| q4_0 | 2048 | 1 | 512 | 61.52 | 44.63 | 0.726 |
| q4_K | 512 | 1 | 2048 | 32.69 | 23.71 | 0.725 |
| q4_K | 2048 | 1 | 512 | 68.59 | 47.52 | 0.693 |
| iq1_m | 512 | 1 | 2048 | 26.87 | 19.26 | 0.717 |
| iq1_m | 2048 | 1 | 512 | 93.81 | 64.31 | 0.685 |
| iq4_xs | 512 | 1 | 2048 | 40.70 | 29.36 | 0.721 |
| iq4_xs | 2048 | 1 | 512 | 87.10 | 56.89 | 0.653 |
| f16 | 512 | 2 | 2048 | 79.99 | 28.95 | 0.362 |
| f16 | 2048 | 2 | 512 | 105.97 | 46.33 | 0.437 |
| q4_0 | 512 | 2 | 2048 | 61.64 | 25.42 | 0.412 |
| q4_0 | 2048 | 2 | 512 | 97.25 | 54.61 | 0.561 |
| q4_K | 512 | 2 | 2048 | 63.34 | 30.10 | 0.475 |
| q4_K | 2048 | 2 | 512 | 140.11 | 86.53 | 0.618 |
| iq1_m | 512 | 2 | 2048 | 49.00 | 19.01 | 0.388 |
| iq1_m | 2048 | 2 | 512 | 133.84 | 55.55 | 0.415 |
| iq4_xs | 512 | 2 | 2048 | 72.09 | 38.61 | 0.536 |
| iq4_xs | 2048 | 2 | 512 | 241.83 | 133.47 | 0.552 |
| f16 | 512 | 4 | 2048 | 300.02 | 242.29 | 0.808 |
| f16 | 2048 | 4 | 512 | 350.08 | 256.62 | 0.733 |
| q4_0 | 512 | 4 | 2048 | 121.81 | 66.79 | 0.548 |
| q4_0 | 2048 | 4 | 512 | 194.50 | 128.69 | 0.662 |
| q4_K | 512 | 4 | 2048 | 127.95 | 74.07 | 0.579 |
| q4_K | 2048 | 4 | 512 | 285.75 | 204.00 | 0.714 |
| iq1_m | 512 | 4 | 2048 | 95.51 | 52.33 | 0.548 |
| iq1_m | 2048 | 4 | 512 | 272.16 | 152.78 | 0.561 |
| iq4_xs | 512 | 4 | 2048 | 145.20 | 93.83 | 0.646 |
| iq4_xs | 2048 | 4 | 512 | 493.22 | 325.97 | 0.661 |

`test-backend-ops perf -o MUL_MAT_ID -b Vulkan1 -p "n_mats=64"` (mean of 2 alternating runs, us/run):

| type_a | m | n | k | before | after | after/before |
|---|---:|---:|---:|---:|---:|---:|
| f16 | 512 | 1 | 2048 | 478.81 | 312.93 | 0.654 |
| f16 | 2048 | 1 | 512 | 473.89 | 319.69 | 0.675 |
| q4_0 | 512 | 1 | 2048 | 151.02 | 105.41 | 0.698 |
| q4_0 | 2048 | 1 | 512 | 212.25 | 150.51 | 0.709 |
| q4_K | 512 | 1 | 2048 | 126.69 | 96.20 | 0.759 |
| q4_K | 2048 | 1 | 512 | 281.35 | 196.75 | 0.699 |
| iq1_m | 512 | 1 | 2048 | 193.13 | 128.67 | 0.666 |
| iq1_m | 2048 | 1 | 512 | 649.24 | 424.71 | 0.654 |
| iq4_xs | 512 | 1 | 2048 | 172.21 | 115.63 | 0.671 |
| iq4_xs | 2048 | 1 | 512 | 480.44 | 308.03 | 0.641 |
| f16 | 512 | 2 | 2048 | 992.79 | 322.92 | 0.325 |
| f16 | 2048 | 2 | 512 | 969.12 | 350.87 | 0.362 |
| q4_0 | 512 | 2 | 2048 | 275.72 | 109.10 | 0.396 |
| q4_0 | 2048 | 2 | 512 | 407.99 | 191.53 | 0.469 |
| q4_K | 512 | 2 | 2048 | 275.84 | 100.81 | 0.365 |
| q4_K | 2048 | 2 | 512 | 540.10 | 236.20 | 0.437 |
| iq1_m | 512 | 2 | 2048 | 360.82 | 131.73 | 0.365 |
| iq1_m | 2048 | 2 | 512 | 1231.31 | 439.19 | 0.357 |
| iq4_xs | 512 | 2 | 2048 | 281.32 | 124.09 | 0.441 |
| iq4_xs | 2048 | 2 | 512 | 837.19 | 317.40 | 0.379 |
| f16 | 512 | 4 | 2048 | 1903.97 | 931.42 | 0.489 |
| f16 | 2048 | 4 | 512 | 1907.37 | 970.63 | 0.509 |
| q4_0 | 512 | 4 | 2048 | 558.90 | 307.61 | 0.550 |
| q4_0 | 2048 | 4 | 512 | 820.67 | 480.17 | 0.585 |
| q4_K | 512 | 4 | 2048 | 485.50 | 306.52 | 0.631 |
| q4_K | 2048 | 4 | 512 | 1090.18 | 620.77 | 0.569 |
| iq1_m | 512 | 4 | 2048 | 722.27 | 373.62 | 0.517 |
| iq1_m | 2048 | 4 | 512 | 2502.29 | 1272.31 | 0.508 |
| iq4_xs | 512 | 4 | 2048 | 600.25 | 311.50 | 0.519 |
| iq4_xs | 2048 | 4 | 512 | 1770.72 | 920.01 | 0.520 |

<details>
<summary>Raw output, run 2 (Vulkan0 and Vulkan1)</summary>

Vulkan0 before:

```text
Testing 3 devices

Backend 1/3: Vulkan0
  Device description: AMD Radeon(TM) RX 6400
  Device memory: 4080 MB (3442 MB free)

  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               23844 runs -    42.35 us/run -  16.78 MFLOP/run - 396.11 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               23844 runs -    54.99 us/run -  16.78 MFLOP/run - 305.07 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              35766 runs -    32.12 us/run -  16.78 MFLOP/run - 522.37 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              17883 runs -    61.54 us/run -  16.78 MFLOP/run - 272.63 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              35766 runs -    32.53 us/run -  16.78 MFLOP/run - 515.76 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              17883 runs -    68.43 us/run -  16.78 MFLOP/run - 245.17 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):             41727 runs -    26.79 us/run -  16.78 MFLOP/run - 626.36 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):             11922 runs -    93.70 us/run -  16.78 MFLOP/run - 179.05 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                    23844 runs -    41.95 us/run -  16.78 MFLOP/run - 399.97 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                    11922 runs -    91.80 us/run -  16.78 MFLOP/run - 182.76 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               14905 runs -    80.68 us/run -  33.55 MFLOP/run - 415.91 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               11924 runs -   105.90 us/run -  33.55 MFLOP/run - 316.85 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              17886 runs -    61.54 us/run -  33.55 MFLOP/run - 545.27 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              11924 runs -    97.15 us/run -  33.55 MFLOP/run - 345.38 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              17886 runs -    63.13 us/run -  33.55 MFLOP/run - 531.51 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               8943 runs -   139.84 us/run -  33.55 MFLOP/run - 239.95 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):             20867 runs -    48.96 us/run -  33.55 MFLOP/run - 685.35 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              8943 runs -   133.86 us/run -  33.55 MFLOP/run - 250.66 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                    14905 runs -    72.14 us/run -  33.55 MFLOP/run - 465.10 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     5962 runs -   242.06 us/run -  33.55 MFLOP/run - 138.62 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                4473 runs -   305.27 us/run -  67.11 MFLOP/run - 219.84 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                2982 runs -   344.88 us/run -  67.11 MFLOP/run - 194.59 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               8946 runs -   121.95 us/run -  67.11 MFLOP/run - 550.29 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               5964 runs -   194.55 us/run -  67.11 MFLOP/run - 344.94 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               8946 runs -   130.33 us/run -  67.11 MFLOP/run - 514.92 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               4473 runs -   289.17 us/run -  67.11 MFLOP/run - 232.08 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):             11928 runs -    94.76 us/run -  67.11 MFLOP/run - 708.19 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              4473 runs -   273.06 us/run -  67.11 MFLOP/run - 245.77 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     7455 runs -   145.07 us/run -  67.11 MFLOP/run - 462.58 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     2982 runs -   492.39 us/run -  67.11 MFLOP/run - 136.29 GFLOPS
  Backend Vulkan0: OK
Backend 2/3: Vulkan1
  Skipping
Backend 3/3: CPU
  Skipping
3/3 backends passed
OK
```

Vulkan0 after:

```text
Testing 3 devices

Backend 1/3: Vulkan0
  Device description: AMD Radeon(TM) RX 6400
  Device memory: 4080 MB (3442 MB free)

  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               41727 runs -    27.55 us/run -  16.78 MFLOP/run - 608.90 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               29805 runs -    38.03 us/run -  16.78 MFLOP/run - 441.19 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              41727 runs -    24.43 us/run -  16.78 MFLOP/run - 686.78 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              23844 runs -    44.48 us/run -  16.78 MFLOP/run - 377.21 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              47688 runs -    23.24 us/run -  16.78 MFLOP/run - 722.03 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              23844 runs -    47.30 us/run -  16.78 MFLOP/run - 354.67 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):             53649 runs -    19.26 us/run -  16.78 MFLOP/run - 870.92 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):             17883 runs -    64.29 us/run -  16.78 MFLOP/run - 260.98 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                    35766 runs -    29.32 us/run -  16.78 MFLOP/run - 572.30 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                    17883 runs -    56.86 us/run -  16.78 MFLOP/run - 295.08 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               35772 runs -    28.97 us/run -  33.55 MFLOP/run -   1.16 TFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               23848 runs -    46.39 us/run -  33.55 MFLOP/run - 723.38 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              41734 runs -    25.33 us/run -  33.55 MFLOP/run -   1.32 TFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              20867 runs -    54.53 us/run -  33.55 MFLOP/run - 615.37 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              35772 runs -    29.97 us/run -  33.55 MFLOP/run -   1.12 TFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              11924 runs -    86.35 us/run -  33.55 MFLOP/run - 388.57 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):             53658 runs -    18.96 us/run -  33.55 MFLOP/run -   1.77 TFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):             20867 runs -    55.61 us/run -  33.55 MFLOP/run - 603.43 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                    26829 runs -    38.56 us/run -  33.55 MFLOP/run - 870.13 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     8943 runs -   133.34 us/run -  33.55 MFLOP/run - 251.65 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                4473 runs -   248.02 us/run -  67.11 MFLOP/run - 270.58 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                4473 runs -   253.85 us/run -  67.11 MFLOP/run - 264.37 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              14910 runs -    67.10 us/run -  67.11 MFLOP/run -   1.00 TFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               8946 runs -   128.69 us/run -  67.11 MFLOP/run - 521.49 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              14910 runs -    74.02 us/run -  67.11 MFLOP/run - 906.64 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               5964 runs -   206.31 us/run -  67.11 MFLOP/run - 325.29 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):             20874 runs -    51.21 us/run -  67.11 MFLOP/run -   1.31 TFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              7455 runs -   152.84 us/run -  67.11 MFLOP/run - 439.07 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                    11928 runs -    94.01 us/run -  67.11 MFLOP/run - 713.84 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     4473 runs -   326.58 us/run -  67.11 MFLOP/run - 205.49 GFLOPS
  Backend Vulkan0: OK
Backend 2/3: Vulkan1
  Skipping
Backend 3/3: CPU
  Skipping
3/3 backends passed
OK
```

Vulkan1 before:

```text
Testing 3 devices

Backend 1/3: Vulkan0
  Skipping
Backend 2/3: Vulkan1
  Device description: AMD Radeon(TM) Vega 8 Graphics
  Device memory: 8920 MB (8473 MB free)

  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                5961 runs -   480.61 us/run -  16.78 MFLOP/run -  34.91 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                5961 runs -   475.16 us/run -  16.78 MFLOP/run -  35.31 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              11922 runs -   151.33 us/run -  16.78 MFLOP/run - 110.86 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               5961 runs -   211.49 us/run -  16.78 MFLOP/run -  79.33 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              11922 runs -   126.49 us/run -  16.78 MFLOP/run - 132.64 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               5961 runs -   281.32 us/run -  16.78 MFLOP/run -  59.64 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              5961 runs -   193.39 us/run -  16.78 MFLOP/run -  86.75 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              5961 runs -   649.36 us/run -  16.78 MFLOP/run -  25.84 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     5961 runs -   172.72 us/run -  16.78 MFLOP/run -  97.14 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     5961 runs -   480.55 us/run -  16.78 MFLOP/run -  34.91 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                2981 runs -  1026.60 us/run -  33.55 MFLOP/run -  32.69 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                2981 runs -   994.98 us/run -  33.55 MFLOP/run -  33.72 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               5962 runs -   274.85 us/run -  33.55 MFLOP/run - 122.08 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               2981 runs -   407.85 us/run -  33.55 MFLOP/run -  82.27 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               5962 runs -   316.92 us/run -  33.55 MFLOP/run - 105.88 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               2981 runs -   538.10 us/run -  33.55 MFLOP/run -  62.36 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              2981 runs -   361.13 us/run -  33.55 MFLOP/run -  92.91 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              2981 runs -  1231.58 us/run -  33.55 MFLOP/run -  27.25 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     5962 runs -   283.31 us/run -  33.55 MFLOP/run - 118.44 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     2981 runs -   844.77 us/run -  33.55 MFLOP/run -  39.72 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                1491 runs -  1904.21 us/run -  67.11 MFLOP/run -  35.24 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                1491 runs -  1900.24 us/run -  67.11 MFLOP/run -  35.32 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               2982 runs -   558.57 us/run -  67.11 MFLOP/run - 120.14 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               1491 runs -   820.30 us/run -  67.11 MFLOP/run -  81.81 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               2982 runs -   499.87 us/run -  67.11 MFLOP/run - 134.25 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               1491 runs -  1093.22 us/run -  67.11 MFLOP/run -  61.39 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              1491 runs -   725.19 us/run -  67.11 MFLOP/run -  92.54 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              1491 runs -  2510.64 us/run -  67.11 MFLOP/run -  26.73 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     2982 runs -   609.14 us/run -  67.11 MFLOP/run - 110.17 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     1491 runs -  1783.10 us/run -  67.11 MFLOP/run -  37.64 GFLOPS
  Backend Vulkan1: OK
Backend 3/3: CPU
  Skipping
3/3 backends passed
OK
```

Vulkan1 after:

```text
Testing 3 devices

Backend 1/3: Vulkan0
  Skipping
Backend 2/3: Vulkan1
  Device description: AMD Radeon(TM) Vega 8 Graphics
  Device memory: 8920 MB (8473 MB free)

  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                5961 runs -   320.30 us/run -  16.78 MFLOP/run -  52.38 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                5961 runs -   324.74 us/run -  16.78 MFLOP/run -  51.66 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              11922 runs -   108.82 us/run -  16.78 MFLOP/run - 154.17 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              11922 runs -   152.43 us/run -  16.78 MFLOP/run - 110.07 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              11922 runs -   100.20 us/run -  16.78 MFLOP/run - 167.43 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               5961 runs -   199.15 us/run -  16.78 MFLOP/run -  84.24 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):             11922 runs -   129.95 us/run -  16.78 MFLOP/run - 129.10 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              5961 runs -   425.64 us/run -  16.78 MFLOP/run -  39.42 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=1,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                    11922 runs -   115.74 us/run -  16.78 MFLOP/run - 144.96 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=1,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     5961 runs -   307.77 us/run -  16.78 MFLOP/run -  54.51 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                5962 runs -   328.69 us/run -  33.55 MFLOP/run - 102.08 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                2981 runs -   350.26 us/run -  33.55 MFLOP/run -  95.80 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              11924 runs -   109.61 us/run -  33.55 MFLOP/run - 306.13 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               5962 runs -   190.57 us/run -  33.55 MFLOP/run - 176.07 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              11924 runs -   101.75 us/run -  33.55 MFLOP/run - 329.77 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               5962 runs -   237.80 us/run -  33.55 MFLOP/run - 141.10 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              8943 runs -   133.30 us/run -  33.55 MFLOP/run - 251.72 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              2981 runs -   440.07 us/run -  33.55 MFLOP/run -  76.25 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=2,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     8943 runs -   125.95 us/run -  33.55 MFLOP/run - 266.41 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=2,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     5962 runs -   321.08 us/run -  33.55 MFLOP/run - 104.51 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                1491 runs -   937.92 us/run -  67.11 MFLOP/run -  71.55 GFLOPS
  MUL_MAT_ID(type_a=f16,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                1491 runs -   971.54 us/run -  67.11 MFLOP/run -  69.07 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               4473 runs -   313.48 us/run -  67.11 MFLOP/run - 214.07 GFLOPS
  MUL_MAT_ID(type_a=q4_0,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               2982 runs -   479.86 us/run -  67.11 MFLOP/run - 139.85 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               2982 runs -   340.28 us/run -  67.11 MFLOP/run - 197.22 GFLOPS
  MUL_MAT_ID(type_a=q4_K,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):               2982 runs -   624.66 us/run -  67.11 MFLOP/run - 107.43 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              2982 runs -   377.36 us/run -  67.11 MFLOP/run - 177.84 GFLOPS
  MUL_MAT_ID(type_a=iq1_m,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):              1491 runs -  1274.68 us/run -  67.11 MFLOP/run -  52.65 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=512,n=4,k=2048,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     4473 runs -   310.13 us/run -  67.11 MFLOP/run - 216.39 GFLOPS
  MUL_MAT_ID(type_a=iq4_xs,type_b=f32,n_mats=64,n_used=8,b=0,m=2048,n=4,k=512,m_v=0,ids_offset=0,skip=1,scale_gran=0,scale_view=0):                     1491 runs -   926.14 us/run -  67.11 MFLOP/run -  72.46 GFLOPS
  Backend Vulkan1: OK
Backend 3/3: CPU
  Skipping
3/3 backends passed
OK
```

</details>
</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- AI usage disclosure: YES - Gemini identified the redundant weight reads in the non-fused Vulkan `mul_mat_vec` shaders while profiling MoE caching, wrote the shader changes, added the perf cases, ran the backend tests and benchmarks, and drafted this description. I reviewed the diff, test output, and benchmark numbers before opening this PR.

_Written with Gemini_
