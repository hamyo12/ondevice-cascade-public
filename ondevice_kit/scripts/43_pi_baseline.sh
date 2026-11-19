#!/usr/bin/env bash
# Pi 5 "디바이스에서 기준 모델 1회 실행"(진도표)을 한 번에 돌린다. 결과는 logs/baseline_<날짜>/ 에 모인다.
#  1) 탐지기 타일 1장 지연 (스레드 4·2)                       → det_tile_t4.json, det_tile_t2.json
#  2) 탐지기 프레임 지연 (입력 8장: 수평선 타일 6 + 근거리 타일 1 + 전체 타일 1) → det_frame_t4.json
#  3) VLM F16 단독(참고값): crop N장 응답, 호출 시간 T, 메모리          → vlm_f16.jsonl, T_f16.json, mem_f16.*
#  4) VLM F16 + 탐지기 동시: Pi 기준선 B(원본 유지, 2026-10-28 결정), T → N ≤ 60/T → vlm_f16_det.jsonl, T_f16_det.json, mem_f16_det.*
#  5) VLM Q8_0 + 탐지기 동시(제안 후보 1)                                → vlm_q8_0_det.*
#  6) VLM Q4_K_M + 탐지기 동시(제안 후보 2), 같은 조건에 crop 224² 한 번 더 → vlm_q4_k_m_det.*, vlm_q4_k_m_det_224.*
#  7) (10/31 추가) F16 + 탐지기 224², Q8_0 + 탐지기 224² → vlm_f16_det_224.*, vlm_q8_0_det_224.*  (채택 크기 224² 에서 세 형식 비교)
#  (2026-10-27 축소: 정확도 부분집합·F32 누산 재빌드는 하지 않는다. 2026-10-28: Pi 기준선을 Q8_0 에서 F16 으로 되돌림, 프롬프트는 채택본 T3.
#   F16 + 탐지기는 어림 6.4 GB 라 메모리가 모자랄 수 있다. 한 단계가 실패해도 다음 단계로 넘어가고, 실패는 failed.txt·summary.txt 에 남긴다.
#   crops.csv 옆에 서버 BF16 답 ref_bf16_T3_448.jsonl·ref_bf16_T3_224.jsonl 이 있으면 Pi 답과의 일치율도 적는다. 설계현황 문서 8절)
#  끝에 summary.txt 로 요약한다.
# 3–6 은 systemd-run 범위를 단계마다 따로 만들어 cgroup memory.peak 가 단계별로 나오게 한다(안 되면 프로세스별 VmHWM 만 남는다).
# 가중치는 --load-mode none 으로 메모리에 올린다(메모리가 모자랄 때 저장장치에서 다시 읽는 지연을 막는다).
#
# 먼저: sudo bash env/pi_prepare_run.sh
# 사용: LLAMA_DIR=~/llama.cpp bash scripts/43_pi_baseline.sh <탐지기 onnx> <crops.csv> <프레임 폴더> [crop 수, 기본 20] [수평선 env, 기본 jeongja1]
# 서버 포트는 PORT(기본 8080). PC 점검 때는 8080 을 다른 프로그램(dufs)이 쓰므로 PORT=18090 처럼 빈 포트를 준다.
# 2026-10-30: 서버는 IMG_MIN=49 IMG_MAX=196 으로 띄운다(서버 E2·E3 의 BF16 참조 답과 같은 조건). 그래야 crop 크기가 토큰 수를 정한다(448² → 196, 224² → 49).
#   31_run_server.sh 기본값 196/196 이면 224² crop 도 196 토큰으로 키워져 '224² 단계'가 448² 과 같은 비용이 된다.
# 2026-11-01: 서버에 --cache-ram 0(CACHE_RAM). 기본 8192 MiB 프롬프트 캐시가 호출마다 슬롯 상태를 쌓아 RSS 가 호출당 40–60 MB 늘었다(analysis/2026-11-01_VLM50_Pi). 답에는 영향 없음.
# 단계 하나만 다시 재기: PHASE="Q8_0 1" LOGDIR=logs/baseline_<날짜> ... (그 단계의 vlm_<tag>.jsonl 을 먼저 지운다; 32 는 있는 crop_id 를 건너뛴다)
# 요약만 다시 만들기: SUMMARY_ONLY=1 LOGDIR=logs/baseline_<날짜> bash scripts/43_pi_baseline.sh <같은 인자>
set -euo pipefail
K=$(cd "$(dirname "$0")/.." && pwd)
cd "$K"
DET=${1:?탐지기 ONNX 경로}
CROPS=${2:?crops.csv 경로}
FRAMES=${3:?JPEG 프레임 폴더}
NC=${4:-20}
ENV=${5:-jeongja1}
P=${PORT:-8080}; export PORT=$P   # 31_run_server.sh 도 같은 PORT 를 읽는다
: "${LLAMA_DIR:?LLAMA_DIR 를 지정하세요}"
# shellcheck disable=SC1091
[ -f "$HOME/venv-ondevice/bin/activate" ] && source "$HOME/venv-ondevice/bin/activate"
L=${LOGDIR:-logs/baseline_$(date +%m%d_%H%M)}
mkdir -p "$L"
export LLAMA_DIR LOGDIR=$L

server_up() {  # $1 서버 pid. 서버가 (메모리 부족 등으로) 죽으면 바로 실패로 돌아온다
  for _ in $(seq 1 900); do
    curl -sf "http://127.0.0.1:$P/health" >/dev/null && return 0
    kill -0 "$1" 2>/dev/null || { echo "llama-server 가 죽었다(메모리 부족?). $L/server_*.log 확인"; return 1; }
    sleep 1
  done
  echo "llama-server 가 뜨지 않았다. $L/server_*.log 확인"; return 1
}

vlm_phase() {  # $1 형식(F16|Q8_0|Q4_K_M), $2 탐지기 동시 실행(0|1), $3 crop 크기(비우면 저장된 448² 그대로)
  local F=$1 BG=$2 IMG=${3:-} tag SP DP="" MP EXTRA="" RC=0
  tag=$(echo "$F" | tr 'A-Z' 'a-z')$([ "$BG" = 1 ] && echo _det || true)${IMG:+_$IMG}
  [ -n "$IMG" ] && EXTRA="--img-size $IMG"
  IMG_MIN=49 IMG_MAX=196 LLAMA_EXTRA="--load-mode none -np 1 --cache-ram ${CACHE_RAM:-0}" bash scripts/31_run_server.sh "$F" 0 > "$L/server_$tag.log" 2>&1 &
  SP=$!
  if ! server_up "$SP"; then
    kill "$SP" 2>/dev/null; wait "$SP" || true
    echo "[$tag] 서버가 뜨지 않음(server_$tag.log)" >> "$L/failed.txt"; return 1
  fi
  if [ "$BG" = 1 ]; then
    python scripts/41_det_bench.py --model "$DET" --mode frame --frames "$FRAMES" --env "$ENV" --threads 2 \
      --loop 86400 --out "$L/det_bg_$tag.json" > /dev/null &
    DP=$!
    sleep 5
  fi
  python scripts/40_mem_monitor.py --match llama-server,41_det_bench --cgroup self --hz 10 --out "$L/mem_$tag.jsonl" > /dev/null &
  MP=$!
  # shellcheck disable=SC2086
  python scripts/32_vlm_run.py --crops "$CROPS" --out "$L/vlm_$tag.jsonl" --text T3 --model-tag "$tag" --limit "$NC" --no-situation \
    --url "http://127.0.0.1:$P/v1/chat/completions" $EXTRA || RC=$?
  if [ -n "$DP" ]; then kill "$DP" 2>/dev/null; wait "$DP" || true; fi
  kill "$MP" 2>/dev/null; wait "$MP" || true
  kill "$SP" 2>/dev/null; wait "$SP" || true
  if [ "$RC" != 0 ]; then
    echo "[$tag] 질의 실패 rc=$RC (메모리 부족이면 server_$tag.log·mem_$tag.summary.json 확인)" >> "$L/failed.txt"; return "$RC"
  fi
  python scripts/42_call_time.py --runs "$L/vlm_$tag.jsonl" --skip 2 --out "$L/T_$tag.json" > /dev/null
}

# systemd-run 범위 안에서 다시 불린 경우: 그 단계만 돈다
if [ -n "${PHASE:-}" ]; then
  # shellcheck disable=SC2086
  vlm_phase $PHASE || exit $?
  exit 0
fi

if [ -z "${SUMMARY_ONLY:-}" ]; then
echo "== 1·2) 탐지기"
for t in 4 2; do
  python scripts/41_det_bench.py --model "$DET" --mode tile --threads "$t" --out "$L/det_tile_t$t.json" > /dev/null
done
python scripts/41_det_bench.py --model "$DET" --mode frame --frames "$FRAMES" --env "$ENV" --threads 4 --out "$L/det_frame_t4.json" > /dev/null

echo "== 3–6) VLM"
SCOPE=""
systemd-run --user --scope --quiet true 2>/dev/null && SCOPE="systemd-run --user --scope --quiet"
[ -z "$SCOPE" ] && echo "systemd-run 범위를 못 만든다: cgroup 최대치 없이 프로세스별 VmHWM 만 남는다"
for ph in "F16 0" "F16 1" "Q8_0 1" "Q4_K_M 1" "Q4_K_M 1 224" "F16 1 224" "Q8_0 1 224"; do   # 10/31: 채택 크기 224² 에서 세 형식을 나란히 보려고 F16·Q8_0 224² 추가
  $SCOPE env PHASE="$ph" bash "$0" "$DET" "$CROPS" "$FRAMES" "$NC" "$ENV" || echo "!! 단계 [$ph] 실패 → 다음 단계로 ($L/failed.txt)"
done
fi

python - "$L" "$CROPS" <<'EOF' | tee "$L/summary.txt"
import json, os, sys
L, CROPS = sys.argv[1], sys.argv[2]
def j(name):
    p = os.path.join(L, name)
    return json.load(open(p)) if os.path.exists(p) else {}
def ref_keys(tag):  # crops.csv 옆의 서버 BF16 답(T3). 224 단계는 224² 판과 비교한다
    p = os.path.join(os.path.dirname(os.path.abspath(CROPS)), 'ref_bf16_T3_224.jsonl' if tag.endswith('_224') else 'ref_bf16_T3_448.jsonl')
    if not os.path.exists(p): return None
    return {r['crop_id']: r.get('key') for r in (json.loads(l) for l in open(p, encoding='utf-8') if l.strip())}
for t in (4, 2):
    d = j(f'det_tile_t{t}.json')
    if d: print(f"탐지기 타일 1장 (스레드 {t}): 추론 p50 {d['infer_ms']['p50']} ms, p95 {d['infer_ms']['p95']} ms  [{d['config']['onnxruntime']}]")
d = j('det_frame_t4.json')
if d: print(f"탐지기 프레임 (입력 {d['inputs_per_frame']}장, 스레드 4): 합계 p50 {d['total_ms']['p50']} ms, p95 {d['total_ms']['p95']} ms, {d['fps']} FPS")
for tag, name in (('f16', 'VLM F16 단독(참고)'), ('f16_det', 'VLM F16 + 탐지기 동시(Pi 기준선 B, 원본)'),
                  ('q8_0_det', 'VLM Q8_0 + 탐지기 동시(제안 후보 1)'), ('q4_k_m_det', 'VLM Q4_K_M + 탐지기 동시(제안 후보 2)'),
                  ('q4_k_m_det_224', 'VLM Q4_K_M + 탐지기 동시, crop 224²'),
                  ('f16_det_224', 'VLM F16 + 탐지기 동시, crop 224²(10/31 추가)'), ('q8_0_det_224', 'VLM Q8_0 + 탐지기 동시, crop 224²(10/31 추가)')):
    T, m = j(f'T_{tag}.json'), j(f'mem_{tag}.summary.json')
    if not T and not m:
        print(f"{name}: 결과 없음(실패. failed.txt·server_{tag}.log 확인)"); continue
    if T: print(f"{name}: T p50 {T['T_s']['p50']} s, p95 {T['T_s']['p95']} s → N ≤ {T['N_max_per_min']['by_p50']}회/분(p50), {T['N_max_per_min']['by_p95']}회/분(p95), 유효 답 {T['valid_answers']}/{T['n']}")
    ref, vp = ref_keys(tag), os.path.join(L, f'vlm_{tag}.jsonl')
    if ref and os.path.exists(vp):
        recs = [json.loads(l) for l in open(vp, encoding='utf-8') if l.strip()]
        pairs = [(r.get('key'), ref[r['crop_id']]) for r in recs if r.get('crop_id') in ref]
        if pairs: print(f"  서버 BF16 답과 일치 {sum(a == b for a, b in pairs)}/{len(pairs)} (같은 crop, T3)")
    if m:
        hwm = {v['cmd'].split()[0].split('/')[-1]: v.get('max_VmHWM_mb') for v in m['procs'].values()}
        print(f"  메모리: 프로세스별 VmHWM {hwm} MB, 합계(cgroup) {m['cgroup_peak_mb']} MB, 샘플 합계 최대 {m['sum_rss_peak_mb_sampled']} MB, 스왑 최대 {m['swap_used_max_mb']} MB, 주요 페이지 폴트 {m['pgmajfault_total']}, 최고 온도 {m['temp_max_c']} °C, 스로틀링 {m['throttled_seen'] or '없음'}")
fp = os.path.join(L, 'failed.txt')
if os.path.exists(fp): print("실패한 단계(그대로 보고한다 — 메모리 부족이면 그것이 기준선의 결과):\n  " + open(fp, encoding='utf-8').read().rstrip().replace('\n', '\n  '))
EOF
echo "결과: $L (PC 로 가져오기: bash env/pi_sync.sh pull pi@<주소>)"
