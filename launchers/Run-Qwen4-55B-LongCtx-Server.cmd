@echo off
setlocal
title Qwen4-35B-A3B (55.5B + NVMe Engram) - 16K Long-Context Server [Zero-Spill 9.5-10.5 tok/s]

set VK_LOADER_LAYERS_DISABLE=~implicit~
set GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1

set BIN=E:\coding\local model experimentation\build-master\bin\llama-server.exe
set MODEL=F:\models\qwen4-35b-a3b\UD-IQ1_M\Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf
set ENGRAM=C:\models\qwen4-engram\engram\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file

echo ============================================================================
echo  Qwen4-35B-A3B UD-IQ1_M + 20.5B C: NVMe Engram (55.5B Long-Context Mode)
echo  16K Context Zero-Spill Hot-Spine (omits MoE cache to keep 16K KV spill-free)
echo  OpenAI API: http://127.0.0.1:8080/v1
echo ============================================================================

"%BIN%" ^
  -m "%MODEL%" ^
  --ple "%ENGRAM%" ^
  -lzm on -lm mmap ^
  -ngl 99 -c 16384 -np 1 -b 256 -ub 128 -t 4 ^
  -fa on -ctk q8_0 -ctv q8_0 -fit off --cache-ram 0 ^
  -dev Vulkan0,Vulkan1 -ts 1,0 ^
  -ot "per_layer_token_embd=CPU,blk\.40\.=CPU,blk\.(?:[0-9]|[12][0-9]|3[0-4])\.ffn_.*_exps\.=Vulkan1,blk\.3[5-9]\.ffn_.*_exps\.=CPU" ^
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.01 --presence-penalty 1.5 ^
  --host 127.0.0.1 --port 8080 --metrics %*
