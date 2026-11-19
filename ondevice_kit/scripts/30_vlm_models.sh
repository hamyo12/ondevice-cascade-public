#!/usr/bin/env bash
# VLM 모델 파일 준비 (개선안 2.2·3.1): BF16 원본 1개에서 F16·Q8_0·Q4_K_M 을 같은 llama.cpp 커밋으로 직접 만든다(imatrix 없음).
# 비전 인코더는 mmproj F16 고정.
#
# 필요: env/build_llamacpp.sh 로 빌드한 llama.cpp (LLAMA_DIR), huggingface-cli
# 사용: LLAMA_DIR=~/llama.cpp HF_REPO=... BF16_FILE=... MMPROJ_FILE=... bash scripts/30_vlm_models.sh [출력폴더]
#
# HF_REPO·파일 이름은 확인 필요: 개선안은 Unsloth 의 Qwen3.5-2B GGUF(BF16 3.78 GB, mmproj-F16 668 MB)를 가리킨다.
# 먼저 `huggingface-cli repo-files $HF_REPO` 등으로 실제 파일 이름을 확인하고 넣을 것.
set -euo pipefail
OUT=${1:-$(dirname "$0")/../outputs/vlm_models}
: "${LLAMA_DIR:?LLAMA_DIR 를 지정하세요}"
: "${HF_REPO:?HF_REPO 를 지정하세요(예: Unsloth 의 Qwen3.5-2B GGUF 저장소, 확인 필요)}"
: "${BF16_FILE:?BF16_FILE 을 지정하세요(BF16 GGUF 파일 이름)}"
: "${MMPROJ_FILE:?MMPROJ_FILE 을 지정하세요(mmproj F16 파일 이름)}"
mkdir -p "$OUT"

# huggingface-cli 는 2026-10 기준 폐기되어 실패한다(exit 1). hf 를 쓴다. 확인한 파일 이름(2026-10-27): HF_REPO=unsloth/Qwen3.5-2B-GGUF,
#   BF16_FILE=Qwen3.5-2B-BF16.gguf, MMPROJ_FILE=mmproj-F16.gguf
hf download "$HF_REPO" "$BF16_FILE" "$MMPROJ_FILE" --local-dir "$OUT"
Q="$LLAMA_DIR/build/bin/llama-quantize"
for T in F16 Q8_0 Q4_K_M; do
  [ -f "$OUT/model-$T.gguf" ] || "$Q" "$OUT/$BF16_FILE" "$OUT/model-$T.gguf" "$T"
done
# 이름이 이미 같으면 링크를 만들지 않는다(자기 자신을 가리키는 링크가 되어 파일이 사라진다 — 2026-10-27 실제로 겪음)
[ "$BF16_FILE" = model-BF16.gguf ] || ln -sf "$BF16_FILE" "$OUT/model-BF16.gguf"
[ "$MMPROJ_FILE" = mmproj-F16.gguf ] || ln -sf "$MMPROJ_FILE" "$OUT/mmproj-F16.gguf"

# 기록: 파일 해시와 llama.cpp 커밋 (개선안 4절 "0주차 기록")
{
  echo "date: $(date -Iseconds)"
  echo "llama.cpp: $(git -C "$LLAMA_DIR" rev-parse HEAD)"
  echo "hf_repo: $HF_REPO"
  sha256sum "$OUT"/*.gguf
} > "$OUT/models_record.txt"
ls -la "$OUT"
