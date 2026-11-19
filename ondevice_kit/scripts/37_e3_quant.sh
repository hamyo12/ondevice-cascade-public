#!/usr/bin/env bash
# E3 Cascade 재생을 양자화 형식의 저장 답으로 다시 한다 (2026-11-02). 지금까지 E3 는 서버 BF16 답으로 재생했다.
# Pi 에 실제로 올리는 형식(Q8_0, 대안 Q4_K_M)의 답으로 재생하면 "Pi 답 = 서버 BF16 답" 전제(⑩)에 기대지 않아도 된다.
# 형식마다 서버를 따로 띄우고(GPU 하나씩), 후보 crop 전부에 T3 · 224² 로 묻고, 34 로 재생한다(등대 포함 / 제외 둘).
#   후보 세트 기본: vlm_cand/ship3o_int8_xhead_test(본 항구 test, INT8 xhead, 20,693장)
#                   vlm_cand/ship3o_mix_yolo11n_other(처음 보는 항구 여수항7·8, FP32, 11,201장)
# 사용: LLAMA_DIR=~/llama.cpp bash scripts/37_e3_quant.sh [형식들, 기본 "Q8_0 Q4_K_M"]
#   GPUS="1 2", PORTS="18082 18083" 로 형식마다 GPU · 포트를 준다(같은 순서). 형식들은 동시에 돈다.
#   중단 후 다시 실행하면 32 가 이미 있는 crop_id 를 건너뛰어 이어서 한다.
set -euo pipefail
K=$(cd "$(dirname "$0")/.." && pwd)
cd "$K"
: "${LLAMA_DIR:?LLAMA_DIR 를 지정하세요}"
read -r -a FMTS <<< "${1:-Q8_0 Q4_K_M}"
read -r -a GPU_L <<< "${GPUS:-1 2}"
read -r -a PORT_L <<< "${PORTS:-18082 18083}"
SETS=${SETS:-"vlm_cand/ship3o_int8_xhead_test vlm_cand/ship3o_mix_yolo11n_other"}
mkdir -p logs

one() {  # $1 형식, $2 GPU, $3 포트
  local F=$1 G=$2 P=$3 f SP set out e3
  f=$(echo "$F" | tr 'A-Z' 'a-z')
  CUDA_VISIBLE_DEVICES=$G PORT=$P IMG_MIN=49 IMG_MAX=196 LLAMA_EXTRA="-np 1" \
    bash scripts/31_run_server.sh "$F" 99 > "logs/server_${f}_e3.log" 2>&1 &
  SP=$!
  for _ in $(seq 1 300); do curl -sf "http://127.0.0.1:$P/health" >/dev/null && break; sleep 1; done
  curl -sf "http://127.0.0.1:$P/health" >/dev/null || { echo "[$F] 서버가 뜨지 않았다(logs/server_${f}_e3.log)"; kill "$SP" 2>/dev/null; return 1; }
  for set in $SETS; do
    out=$set/out_${f}_T3_224.jsonl
    echo "== [$(date +%m-%d\ %H:%M)] [$F] 32 $set ($(($(wc -l < "$set/crops.csv") - 1))장)"
    python scripts/32_vlm_run.py --crops "$set/crops.csv" --out "$out" --text T3 --img-size 224 --model-tag "$f" \
      --no-situation --url "http://127.0.0.1:$P/v1/chat/completions"
  done
  kill "$SP" 2>/dev/null; wait "$SP" 2>/dev/null || true
  for set in $SETS; do
    e3=outputs/e3/$(basename "$set")_${f}_T3_224
    echo "== [$(date +%m-%d\ %H:%M)] [$F] 34 $set"
    python scripts/34_trigger_sim.py --cands "$set" --runs "$set/out_${f}_T3_224.jsonl" --out "$e3"
    case $set in *_test) python scripts/34_trigger_sim.py --cands "$set" --runs "$set/out_${f}_T3_224.jsonl" --out "${e3}_nolh" --held-out 부표,기타부유물 ;; esac
  done
  echo "== [$(date +%m-%d\ %H:%M)] [$F] 끝"
}

PIDS=()
for i in "${!FMTS[@]}"; do
  one "${FMTS[$i]}" "${GPU_L[$i]}" "${PORT_L[$i]}" > "logs/e3_quant_$(echo "${FMTS[$i]}" | tr 'A-Z' 'a-z').log" 2>&1 &
  PIDS+=($!)
  echo "[${FMTS[$i]}] GPU ${GPU_L[$i]} 포트 ${PORT_L[$i]} → logs/e3_quant_$(echo "${FMTS[$i]}" | tr 'A-Z' 'a-z').log"
done
RC=0
for p in "${PIDS[@]}"; do wait "$p" || RC=1; done
exit $RC
