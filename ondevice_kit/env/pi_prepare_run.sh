#!/usr/bin/env bash
# 측정 직전 Pi 5 상태 고정: governor performance, 스왑 끔(zram 포함), (선택) 페이지 캐시 비우기, 온도가 기준 아래로 내려갈 때까지 대기, 상태 기록.
# 재부팅하면 원래대로 돌아가므로 측정 세션마다 실행한다.
# 사용: sudo bash env/pi_prepare_run.sh [--drop-caches] [--max-temp 50]
#      bash env/pi_prepare_run.sh --report      (2026-10-30) sudo 가 없을 때: 고정은 건너뛰고 상태만 기록한다(root 가 아니면 자동으로 이 모드).
#                                              보고서에 "governor·스왑 미고정" 조건을 적을 근거가 logs/run_state_*.txt 에 남는다.
set -euo pipefail
DROP=0
MAXT=50
REPORT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --drop-caches) DROP=1 ;;
    --max-temp) MAXT=$2; shift ;;
    --report) REPORT=1 ;;
  esac
  shift
done
K=$(cd "$(dirname "$0")/.." && pwd)
if [ "$(id -u)" -ne 0 ]; then
  [ "$REPORT" -eq 1 ] || echo "(root 아님 → 상태 고정은 건너뛰고 기록만 한다. 고정하려면 sudo bash env/pi_prepare_run.sh)"
  REPORT=1
fi

if [ "$REPORT" -eq 0 ]; then
  for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > "$g"; done
  swapoff -a
  if [ -n "$(swapon --show --noheadings)" ]; then echo "스왑이 아직 켜져 있다:"; swapon --show; exit 1; fi
  if [ "$DROP" -eq 1 ]; then sync; echo 3 > /proc/sys/vm/drop_caches; fi
fi

temp() { vcgencmd measure_temp 2>/dev/null | grep -oE '[0-9]+\.[0-9]+' || awk '{printf "%.1f", $1/1000}' /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo 0; }
while [ "$(printf '%.0f' "$(temp)")" -gt "$MAXT" ]; do
  echo "온도 $(temp) °C > $MAXT °C, 식는 중..."; sleep 10
done

mkdir -p "$K/logs"
OUT="$K/logs/run_state_$(date +%m%d_%H%M%S).txt"
{
  echo "date: $(date -Iseconds)"
  echo "mode: $([ "$REPORT" -eq 1 ] && echo 'report-only (governor·스왑 미고정)' || echo 'fixed (performance, swap off)')"
  echo "governor: $(sort -u /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | tr '\n' ' ')"
  echo "swap: $(swapon --show --noheadings 2>/dev/null | wc -l) 개"
  echo "load: $(cut -d' ' -f1-3 /proc/loadavg)  (다른 사용자 작업이 섞이면 지연 측정이 오염된다)"
  if command -v vcgencmd >/dev/null; then vcgencmd measure_temp 2>/dev/null || true; vcgencmd get_throttled 2>/dev/null || true; vcgencmd measure_clock arm 2>/dev/null || true; fi
  [ -r /sys/class/thermal/thermal_zone0/temp ] && awk '{printf "thermal_zone0: %.1f C\n", $1/1000}' /sys/class/thermal/thermal_zone0/temp
  free -m
} | tee "$OUT"
chown --reference="$K" "$OUT" 2>/dev/null || true
