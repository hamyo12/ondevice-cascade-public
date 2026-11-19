#!/usr/bin/env bash
# E4 Pi 클립 재생 (2026-11-01, 남은실험 R4). 수평선 검출을 앞에 둔 실제 순서(①–⑩)로 MODS 클립을 1 fps 실시간 재생하며 잰다.
#  0) 4K 탐지기 프레임 지연에 수평선 검출 포함(AI-Hub 정자항1 50장, 41 --horizon detect)     → det_frame_hz_t4.json (성공 기준 ④ 재측정)
#  1) Detector-only: MODS 클립, 수평선 detect, 탐지기 스레드 4                             → det_t4/
#  2) Cascade: 같은 클립, llama-server Q8_0(224², 4스레드) + 탐지기 스레드 2, 분당 2회       → cas_q8_t2/
#  3) (선택, CAS_T4=1) Cascade 탐지기 스레드 4(코어 겹침 비교)                               → cas_q8_t4/
#  단계마다 40_mem_monitor 로 메모리 · 온도 · 스로틀을 같이 남기고, 끝에 45_e4_score 로 요약(summary.txt).
#
# 먼저: bash env/pi_prepare_run.sh --report (상태 기록), MODS 묶음(mods_e4.zip)을 풀어 둔다.
# 사용: LLAMA_DIR=~/llama.cpp bash scripts/46_e4_pi.sh <탐지기 onnx> <mods_e4 폴더> [4K 프레임 폴더]
#   환경변수: PORT(8080) FMT(Q8_0) CPM(분당 호출 2) GATE(alt) LIMIT(앞 N 프레임, 0 = 전부) CAS_T4(0) ONLY_CAS(0; 1 이면 0 · 1단계를 건너뛰고 Cascade 만) LOGDIR
# 2026-11-01: 서버에 --cache-ram 0(CACHE_RAM). 기본 8192 MiB 프롬프트 캐시가 호출마다 슬롯 상태를 쌓아 RSS 가 호출당 40–60 MB 늘었다(analysis/2026-11-01_VLM50_Pi). 답에는 영향 없음.
set -euo pipefail
K=$(cd "$(dirname "$0")/.." && pwd)
cd "$K"
DET=${1:?탐지기 ONNX 경로}
MODS=${2:?mods_e4 폴더(clips/, sequences/)}
FRAMES=${3:-pi_inputs/frames}
P=${PORT:-8080}; export PORT=$P
FMT=${FMT:-Q8_0}; CPM=${CPM:-2}; GATE=${GATE:-alt}; LIMIT=${LIMIT:-0}
: "${LLAMA_DIR:?LLAMA_DIR 를 지정하세요}"
# shellcheck disable=SC1091
[ -f "$HOME/venv-ondevice/bin/activate" ] && source "$HOME/venv-ondevice/bin/activate"
L=${LOGDIR:-logs/e4_$(date +%m%d_%H%M)}
mkdir -p "$L"
export LLAMA_DIR LOGDIR=$L
CLIPS=$(for s in $(cat "$MODS/seqs.txt"); do echo "$MODS/clips/$s.jsonl"; done)
URL="http://127.0.0.1:$P/v1/chat/completions"
state() { { echo "== $1 $(date +%T)"; vcgencmd get_throttled 2>/dev/null || true; vcgencmd measure_temp 2>/dev/null || true; free -m | sed -n 2,3p; } >> "$L/run_state.txt"; }

mem_on() { python scripts/40_mem_monitor.py --match llama-server,44_e4_run,41_det_bench --hz 10 --out "$L/mem_$1.jsonl" > /dev/null & MP=$!; }
mem_off() { kill "$MP" 2>/dev/null; wait "$MP" || true; }

state start
if [ "${ONLY_CAS:-0}" != 1 ]; then
echo "== 0) 4K 탐지기 프레임 + 수평선 검출"
python scripts/41_det_bench.py --model "$DET" --mode frame --frames "$FRAMES" --threads 4 --horizon detect --out "$L/det_frame_hz_t4.json" > /dev/null
python scripts/41_det_bench.py --model "$DET" --mode frame --frames "$FRAMES" --env jeongja1 --threads 4 --horizon stored --out "$L/det_frame_stored_t4.json" > /dev/null

echo "== 1) Detector-only (MODS 1 fps 실시간)"
state det_t4
mem_on det_t4
# shellcheck disable=SC2086
python scripts/44_e4_run.py --clip $CLIPS --mods-root "$MODS" --mode detector --model "$DET" --threads 4 --limit "$LIMIT" --out "$L/det_t4" | tee "$L/det_t4.log"
mem_off
fi

server_up() {
  for _ in $(seq 1 900); do
    curl -sf "http://127.0.0.1:$P/health" >/dev/null && return 0
    kill -0 "$1" 2>/dev/null || { echo "llama-server 가 죽었다. $L/server.log 확인"; return 1; }
    sleep 1
  done
  return 1
}
cascade() {  # $1 탐지기 스레드
  local t=$1 tag="cas_$(echo "$FMT" | tr 'A-Z' 'a-z')_t$1" SP
  echo "== Cascade $FMT, 탐지기 스레드 $t, 분당 $CPM 회, 게이트 $GATE"
  IMG_MIN=49 IMG_MAX=196 LLAMA_EXTRA="--load-mode none -np 1 --cache-ram ${CACHE_RAM:-0}" bash scripts/31_run_server.sh "$FMT" 0 > "$L/server_$tag.log" 2>&1 &
  SP=$!
  server_up "$SP" || { echo "[$tag] 서버 실패" >> "$L/failed.txt"; kill "$SP" 2>/dev/null; return 1; }
  # 워밍업 1회(첫 호출은 느리다): 시간은 버린다
  python - "$URL" <<'EOF' || true
import base64, sys, cv2, numpy as np, requests
img = base64.b64encode(cv2.imencode('.jpg', np.full((224, 224, 3), 128, np.uint8))[1].tobytes()).decode()
body = dict(messages=[dict(role='user', content=[dict(type='image_url', image_url=dict(url='data:image/jpeg;base64,' + img)), dict(type='text', text='A or B?')])],
            max_tokens=1, temperature=0, cache_prompt=False)
requests.post(sys.argv[1], json=body, timeout=600)
EOF
  state "$tag"
  mem_on "$tag"
  # shellcheck disable=SC2086
  python scripts/44_e4_run.py --clip $CLIPS --mods-root "$MODS" --mode cascade --model "$DET" --threads "$t" --gate "$GATE" \
    --calls-per-min "$CPM" --url "$URL" --limit "$LIMIT" --out "$L/$tag" | tee "$L/$tag.log" || echo "[$tag] 실행 실패" >> "$L/failed.txt"
  mem_off
  kill "$SP" 2>/dev/null; wait "$SP" || true
}
cascade 2 || true
[ "${CAS_T4:-0}" = 1 ] && { cascade 4 || true; }
state end

python scripts/45_e4_score.py "$L"/det_t4 "$L"/cas_*/ --out "$L/summary.json" | tee "$L/summary.txt"
python - "$L" <<'EOF' | tee -a "$L/summary.txt"
import json, os, sys
L = sys.argv[1]
for n in ('det_frame_hz_t4', 'det_frame_stored_t4'):
    p = os.path.join(L, n + '.json')
    if os.path.exists(p):
        d = json.load(open(p))
        hz = d.get('horizon_ms', {}) or {}
        print(f"4K 프레임({n}): 합계 p50 {d['total_ms']['p50']} ms, {d['fps']} FPS, 수평선 p50 {hz.get('p50')} ms, 출처 {d.get('horizon_src')}")
for f in sorted(os.listdir(L)):
    if f.startswith('mem_') and f.endswith('.summary.json'):
        m = json.load(open(os.path.join(L, f)))
        hwm = {v['cmd'].split()[0].split('/')[-1]: v.get('max_VmHWM_mb') for v in m['procs'].values()}
        print(f"{f[4:-13]}: VmHWM {hwm} MB, 합계 최대 {m['sum_rss_peak_mb_sampled']} MB, 스왑 최대 {m['swap_used_max_mb']} MB, 최고 {m['temp_max_c']} °C, 스로틀 {m['throttled_seen'] or '없음'}")
EOF
echo "결과: $L"
