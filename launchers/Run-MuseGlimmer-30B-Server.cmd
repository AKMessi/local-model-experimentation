@echo off
setlocal
title Muse-Glimmer-1.5-30B UD-IQ2_XXS - Track 1 Frontier Dense Server [100% Dual-Vulkan GPU]

set VK_LOADER_LAYERS_DISABLE=~implicit~
set GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1

set BIN=E:\coding\local model experimentation\build-master\bin\llama-server.exe
set MODEL=F:\models\muse-glimmer-1.5\Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf

echo ============================================================================
echo  Meta Muse-Glimmer-1.5-30B UD-IQ2_XXS (30B Dense, 100%% Dual-Vulkan GPU)
echo  Zero-WDDM-Spill Split: Vulkan0 FIRST (-ts 13,39 -> 2.17 GiB RX6400 / 7.51 GiB Vega8)
echo  OpenAI API: http://127.0.0.1:8080/v1
echo ============================================================================

"%BIN%" ^
  -m "%MODEL%" ^
  -ngl 99 -c 8192 -np 1 -b 256 -ub 128 -t 4 ^
  -fa on -ctk q8_0 -ctv q8_0 -lm mmap -fit off --cache-ram 0 ^
  -dev Vulkan0,Vulkan1 -ts 13,39 ^
  --reasoning-effort low ^
  --temp 1.0 --top-p 0.95 --top-k 64 ^
  --host 127.0.0.1 --port 8080 --metrics %*
