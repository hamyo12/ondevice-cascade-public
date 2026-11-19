#!/usr/bin/env bash
# E2 (VLM 입력 조건) 를 서버 GPU 에서 한 번에 돌린다 (개선안 6.4, 설계현황 6·8절, 2026-10-27).
# 정답 crop(vlm_eval/crops.csv, 2,881장)에 BF16 으로 조건별 답을 저장하고 33_vlm_score.py 로 채점한다. 탐지기와 무관하다.
#
# 조건(순서대로; 1번만 2차 질의 포함):
#   1 T1 · 448² · image_first        → out_bf16_T1.jsonl        기본. 답 변경률의 기준
#   2 T0 · 448² · image_first        → out_bf16_T0.jsonl        맥락 문장 효과
#   3 T1 · 224² · image_first        → out_bf16_T1_224.jsonl    작은 crop(토큰 49) 효과
#   4 T1 · 448² · text_first         → out_bf16_T1_tf.jsonl     고정 문장을 이미지 앞에(프롬프트 캐시) 둘 때 답이 바뀌는가
#   5 T1 · 448² · image_first · 섞기 → out_bf16_T1_shuf0.jsonl  선택지 순서 효과
#   6 T2 · 448² · image_first        → out_bf16_T2.jsonl        문구 수정판(2026-10-28, vlm.yaml variants.T2). 1차 오류 분석 뒤 추가
#   7 T2 · 224² · image_first        → out_bf16_T2_224.jsonl    문구 수정판 + 작은 crop
#   8 T3 · 224² · image_first        → out_bf16_T3_224.jsonl    T1 에서 어망부표 문구만 바꿈(T2 의 등대 손실 없이 어망부표 이득만 확인)
# 서버: 31_run_server.sh BF16, GPU 는 CUDA_VISIBLE_DEVICES 로 고른다(기본 2). 이미지 토큰 범위 49–196 으로 두어 crop 크기가 토큰 수를 정한다.
#
# 사용: LLAMA_DIR=~/llama.cpp bash scripts/36_e2_run.sh [GPU, 기본 2] [포트, 기본 18081] [crops.csv, 기본 vlm_eval/crops.csv]
#       LIMIT=20 을 주면 조건마다 앞 20장만(시험용). 이미 있는 crop_id 는 32 가 건너뛰므로 중단 후 다시 실행하면 이어서 한다.
set -euo pipefail
K=$(cd "$(dirname "$0")/.." && pwd)
cd "$K"
GPU=${1:-2}
PORT=${2:-18081}
CROPS=${3:-vlm_eval/crops.csv}
OUTD=$(dirname "$CROPS")
: "${LLAMA_DIR:?LLAMA_DIR 를 지정하세요}"
URL="http://127.0.0.1:$PORT/v1/chat/completions"
LIM=${LIMIT:+--limit $LIMIT}
mkdir -p logs

if ! curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
  CUDA_VISIBLE_DEVICES=$GPU PORT=$PORT IMG_MIN=49 IMG_MAX=196 LLAMA_DIR=$LLAMA_DIR \
    bash scripts/31_run_server.sh BF16 99 > "logs/server_bf16_e2.log" 2>&1 &
  SP=$!
  echo "llama-server 시작 pid $SP (GPU $GPU, 포트 $PORT) → logs/server_bf16_e2.log"
  for _ in $(seq 1 300); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 1; done
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "서버가 뜨지 않았다. logs/server_bf16_e2.log 확인"; exit 1; }
fi

run() {  # $1 출력 이름, 나머지 32 옵션
  local out=$1; shift
  echo "== [$(date +%m-%d\ %H:%M)] $out $*"
  # shellcheck disable=SC2086
  python scripts/32_vlm_run.py --crops "$CROPS" --out "$OUTD/$out" --model-tag bf16 --url "$URL" $LIM "$@"
}
run out_bf16_T1.jsonl        --text T1
run out_bf16_T0.jsonl        --text T0 --no-situation
run out_bf16_T1_224.jsonl    --text T1 --no-situation --img-size 224
run out_bf16_T1_tf.jsonl     --text T1 --no-situation --layout text_first
run out_bf16_T1_shuf0.jsonl  --text T1 --no-situation --shuffle 0
run out_bf16_T2.jsonl        --text T2 --no-situation
run out_bf16_T2_224.jsonl    --text T2 --no-situation --img-size 224
run out_bf16_T3_224.jsonl    --text T3 --no-situation --img-size 224

echo "== [$(date +%m-%d\ %H:%M)] 채점"
for f in out_bf16_T1 out_bf16_T0 out_bf16_T1_224 out_bf16_T1_tf out_bf16_T1_shuf0 out_bf16_T2 out_bf16_T2_224 out_bf16_T3_224; do
  echo "--- $f"
  python scripts/33_vlm_score.py --crops "$CROPS" --runs "$OUTD/$f.jsonl" --report "$OUTD/score_$f.csv" | head -40
done
echo "--- 답 변경률(기준 T1 대비)"
python scripts/33_vlm_score.py --crops "$CROPS" --runs "$OUTD/out_bf16_T1.jsonl" "$OUTD/out_bf16_T0.jsonl" "$OUTD/out_bf16_T1_224.jsonl" \
  "$OUTD/out_bf16_T1_tf.jsonl" "$OUTD/out_bf16_T1_shuf0.jsonl" "$OUTD/out_bf16_T2.jsonl" "$OUTD/out_bf16_T2_224.jsonl" "$OUTD/out_bf16_T3_224.jsonl" | tail -30
echo "E2-DONE $(date +%m-%d\ %H:%M)"
