#!/usr/bin/env bash
# Clean, mobile-readable live GPU telemetry HUD for X demo screen recordings
set -u

bar() {
  local used=$1 total=$2 width=20
  local filled=$(( used * width / total ))
  (( filled > width )) && filled=$width
  (( filled < 0 )) && filled=0
  local empty=$(( width - filled ))
  printf "["
  for ((i=0; i<filled; i++)); do printf "█"; done
  for ((i=0; i<empty; i++)); do printf "·"; done
  printf "]"
}

tput civis 2>/dev/null || true
trap 'tput cnorm 2>/dev/null || true; exit 0' INT TERM EXIT

while true; do
  v1=$(($(cat /sys/class/drm/card1/device/mem_info_vram_used 2>/dev/null || echo 0)/1048576))
  g1=$(($(cat /sys/class/drm/card1/device/mem_info_gtt_used 2>/dev/null || echo 0)/1048576))
  p1=$(cat /sys/class/drm/card1/device/power_state 2>/dev/null || echo "?")
  b1=$(cat /sys/class/drm/card1/device/gpu_busy_percent 2>/dev/null || echo "0")
  m1=$(grep '\*' /sys/class/drm/card1/device/pp_dpm_mclk 2>/dev/null | awk '{print $2}' || echo "?")
  s1=$(grep '\*' /sys/class/drm/card1/device/pp_dpm_sclk 2>/dev/null | awk '{print $2}' || echo "?")

  v0=$(($(cat /sys/class/drm/card2/device/mem_info_vram_used 2>/dev/null || echo 0)/1048576))
  g0=$(($(cat /sys/class/drm/card2/device/mem_info_gtt_used 2>/dev/null || echo 0)/1048576))
  b0=$(cat /sys/class/drm/card2/device/gpu_busy_percent 2>/dev/null || echo "0")

  active=$(curl -sf --max-time 0.4 http://127.0.0.1:9931/models 2>/dev/null | python3 -c '
import sys, json
try:
    d = json.load(sys.stdin)["data"]
    if d and "status" in d[0]:
        a = [m["id"] + " (" + m["status"]["value"] + ")" for m in d if m["status"]["value"] != "unloaded"]
        print(", ".join(a) if a else "idle (router ready)")
    elif d:
        print(d[0]["id"] + " (loaded)")
    else:
        print("idle")
except Exception:
    print("offline")
' 2>/dev/null || echo "offline")

  tput cup 0 0 2>/dev/null || clear
  printf "\033[1;36m━━━ \$100 LOCAL AI RIG (LIVE) ━━━\033[0m\n"
  printf "\033[0;37mCPU : Ryzen 3 3200G (4C, 16GB)\033[0m\n"
  printf "\033[1;33mMDL : %-28s\033[0m\n\n" "$active"

  printf "\033[1;32mRX 6400 (4 GB GDDR6 | Vulkan1)\033[0m\n"
  printf " VRAM : %s %4d/4096 MiB\n" "$(bar "$v1" 4096)" "$v1"
  printf " GTT  : %4d MiB   State: \033[1;32m%-5s\033[0m\n" "$g1" "$p1"
  printf " Load : %3s%%      Clk: %-7s / %-7s\n\n" "$b1" "$s1" "$m1"

  printf "\033[1;35mVega 8 iGPU (8.1 GB UMA | Vulkan0)\033[0m\n"
  printf " UMA  : %s %4d/8738 MiB\n" "$(bar "$((v0+g0))" 8738)" "$((v0+g0))"
  printf " VRAM : %4d MiB  GTT: %4d MiB (%3s%%)\n" "$v0" "$g0" "$b0"
  printf "\033[0;90m━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\033[0m\033[J"
  sleep 0.35
done
