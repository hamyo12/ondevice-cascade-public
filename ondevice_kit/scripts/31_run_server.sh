#!/usr/bin/env bash
# llama-server 실행 (개선안 4절 고정 설정). 정확도 평가는 서버 GPU 에서 BF16 으로 한다.
# 사용: LLAMA_DIR=~/llama.cpp bash scripts/31_run_server.sh BF16|F16|Q8_0|Q4_K_M [GPU 층 수, 기본 99]
#       Pi 5: GPU 층 수 0, 측정 때 LLAMA_EXTRA="--load-mode none -np 1" (가중치를 메모리에 올림·슬롯 1개, 입력정책 기록 6절)
#
# 옵션 이름은 llama.cpp 커밋에 따라 다를 수 있다(확인 필요): --image-min-tokens/--image-max-tokens, --flash-attn off, --jinja.
# 196 토큰 = 448² / 1024 (Qwen3.5 이미지 토큰 규칙, 개선안 2.2).
# 환경변수(2026-10-27): PORT(기본 8080; 이 PC 는 8080 을 dufs 가 써서 18081 등을 쓴다), IMG_MIN/IMG_MAX(이미지 토큰 범위, 기본 196/196).
#   E2 에서 crop 448² 과 224² 을 같이 돌릴 때는 IMG_MIN=49 IMG_MAX=196 으로 두어 crop 크기가 토큰 수(196 / 49)를 정하게 한다.
set -euo pipefail
FMT=${1:?형식(BF16|F16|Q8_0|Q4_K_M)}
NGL=${2:-99}
M=$(dirname "$0")/../outputs/vlm_models
: "${LLAMA_DIR:?LLAMA_DIR 를 지정하세요}"
exec "$LLAMA_DIR/build/bin/llama-server" \
  -m "$M/model-$FMT.gguf" --mmproj "$M/mmproj-F16.gguf" \
  --ctx-size 4096 --n-gpu-layers "$NGL" \
  --cache-type-k f16 --cache-type-v f16 --flash-attn off \
  --image-min-tokens "${IMG_MIN:-196}" --image-max-tokens "${IMG_MAX:-196}" \
  --jinja --temp 0 --seed 0 \
  --host 127.0.0.1 --port "${PORT:-8080}" ${LLAMA_EXTRA:-}
