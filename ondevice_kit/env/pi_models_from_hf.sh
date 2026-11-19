#!/usr/bin/env bash
# 모델을 서버에서 받지 않고 Hugging Face 에서 원본(BF16·mmproj)을 받아 Pi 에서 F16·Q8_0·Q4_K_M 을 다시 만든다.
# 서버가 쓴 원본과 같은 파일이고(2026-10-30 확인: unsloth/Qwen3.5-2B-GGUF 의 Qwen3.5-2B-BF16.gguf sha256 dc11be2c…, mmproj-F16.gguf 7035e9cb…
# = models_record.txt 와 동일), 서버와 같은 llama.cpp 커밋의 llama-quantize 로 같은 방식(BF16 → 각 형식, imatrix 없음; scripts/30_vlm_models.sh)
# 으로 만든다. 끝에 서버 파일의 sha256 과 대조한다. 서버 업링크를 안 쓰고 HF CDN 속도로 받는다.
# 필요: llama.cpp 가 먼저 준비돼 있을 것(LLAMA_DIR: 빌드 또는 릴리스 바이너리), 빈 용량 12 GB(BF16 3.8 + F16 3.8 + Q8_0 2.0 + Q4_K_M 1.3 + mmproj 0.7),
#      outputs/vlm_models/models_record.txt(키트 묶음에 들어 있음).
# 사용: LLAMA_DIR=~/llama.cpp bash env/pi_models_from_hf.sh [형식..., 기본 F16 Q8_0 Q4_K_M]
#      KEEP_BF16=1 이면 끝나고 BF16 원본을 지우지 않는다. 토큰은 필요 없다(공개 저장소).
# 2026-10-30 작성(온디바이스AI_Pi5_원격접속_전달방안.md 3절).
set -euo pipefail
: "${LLAMA_DIR:?LLAMA_DIR 를 지정하세요(예: ~/llama.cpp 또는 ~/llama.cpp-bin)}"
K=$(cd "$(dirname "$0")/.." && pwd); M="$K/outputs/vlm_models"; mkdir -p "$M"
FMTS=("$@"); [ ${#FMTS[@]} -eq 0 ] && FMTS=(F16 Q8_0 Q4_K_M)
Q="$LLAMA_DIR/build/bin/llama-quantize"; [ -x "$Q" ] || { echo "llama-quantize 가 없다: $Q (먼저 setup_pi.sh)"; exit 1; }
HF=https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main
dl() { if command -v wget >/dev/null 2>&1; then wget -c -q --show-progress -O "$2" "$1"; else curl -fL -C - --retry 5 --retry-delay 5 -o "$2" "$1"; fi; }
cd "$M"
[ -f models_record.txt ] || { echo "models_record.txt 가 없다(pi_http.sh get 또는 서버에서 복사)"; exit 1; }
echo "[1/3] 원본 받기(HF, 4.4 GB; 끊기면 다시 실행하면 이어받는다)"
dl "$HF/Qwen3.5-2B-BF16.gguf" Qwen3.5-2B-BF16.gguf
dl "$HF/mmproj-F16.gguf" mmproj-F16.gguf
echo "[2/3] 원본 sha256 확인(서버 기록과 대조)"
grep -E '^[0-9a-f]{64} ' models_record.txt | grep -E 'Qwen3.5-2B-BF16|mmproj-F16' | sed 's#outputs/vlm_models/##' | sha256sum -c -
ln -sf Qwen3.5-2B-BF16.gguf model-BF16.gguf
echo "[3/3] 양자화(${FMTS[*]}; 형식당 수 분)"
for T in "${FMTS[@]}"; do
  [ -f "model-$T.gguf" ] || "$Q" Qwen3.5-2B-BF16.gguf "model-$T.gguf" "$T" "$(nproc)"
done
PAT=$(IFS='|'; echo "${FMTS[*]}")
if grep -E '^[0-9a-f]{64} ' models_record.txt | grep -E "model-($PAT)\.gguf" | sed 's#outputs/vlm_models/##' | sha256sum -c -; then
  echo "서버 파일과 동일(sha256 일치)"
else
  echo "!! 서버 파일과 sha256 이 다르다. 같은 커밋·같은 방식이라 측정에는 쓸 수 있으나 '서버와 동일 파일'이라고 적지 말고 summary 에 이 사실을 남길 것"
fi
if [ -z "${KEEP_BF16:-}" ]; then rm -f Qwen3.5-2B-BF16.gguf model-BF16.gguf; echo "BF16 원본 삭제(용량). 다시 필요하면 이 스크립트를 다시 실행"; fi
ls -la "$M"
