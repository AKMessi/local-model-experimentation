@echo off
setlocal
title Qwen4-35B-A3B (55.5B + NVMe Engram) - Breakthrough Fast Server [10-11.2 tok/s]

REM === Clean Vulkan & WDDM Zero-Spill Environment ===
set VK_LOADER_LAYERS_DISABLE=~implicit~
set GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1

REM === Custom Breakthrough Engine: MMV_SKIP_EXPERT + CRF-Gated Promotion (15x less PCIe) ===
set LLAMA_MOE_CACHE_PROMO_MIN_CRF=12.0
set LLAMA_MOE_CACHE_WARMUP=0
set LLAMA_MOE_CACHE_STATS_EVERY=5000

set BIN=E:\coding\local model experimentation\build-master\bin\llama-server.exe
set MODEL=F:\models\qwen4-35b-a3b\UD-IQ1_M\Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf
set ENGRAM=C:\models\qwen4-engram\engram\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file

echo ============================================================================
echo  Qwen4-35B-A3B UD-IQ1_M + 20.5B C: NVMe Engram (55.5B Total Params)
echo  4-Tier Architecture: RX 6400 (100%% Spine + 160 MiB CRF=12 Cache)
echo                     + Vega 8  (35/40 Routed MoE Expert Layers)
echo                     + CPU RAM (5/40 Routed MoE Expert Layers)
echo                     + C: NVMe (10.73 GiB Engram streamed lazily, 0 MiB VRAM)
echo  OpenAI API: http://127.0.0.1:8080/v1
echo ============================================================================

"%BIN%" ^
  -m "%MODEL%" ^
  --ple "%ENGRAM%" ^
  -lzm on -lm mmap ^
  -ngl 99 -c 8192 -np 1 -b 256 -ub 128 -t 4 ^
  -fa on -ctk q8_0 -ctv q8_0 -fit off --cache-ram 0 ^
  -dev Vulkan0,Vulkan1 -ts 1,0 ^
  -ot "per_layer_token_embd=CPU,blk\.40\.=CPU,blk\.(?:[0-9]|[12][0-9]|3[0-4])\.ffn_.*_exps\.=Vulkan1,blk\.3[5-9]\.ffn_.*_exps\.=CPU" ^
  --moe-cache-mib 160 --moe-cache-cpu-share 0.0 ^
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.01 --presence-penalty 1.5 ^
  --host 127.0.0.1 --port 8080 --metrics %*
