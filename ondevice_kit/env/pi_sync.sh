#!/usr/bin/env bash
# PC(또는 서버) ↔ Pi 5 파일 옮기기. Pi 에서는 측정만 하고, 코드 수정·결과 정리는 PC 에서 한다.
#   push: 이 키트(큰 폴더 제외)와 추가 경로를 Pi 로 보낸다. 추가 경로는 키트 기준 상대 경로 그대로 놓인다.
#   pull: Pi 의 logs/ 를 PC 의 logs_pi/<주소>/ 로 가져온다.
# 사용: bash env/pi_sync.sh push pi@<주소> [원격 폴더, 기본 ondevice_kit] [추가 경로...]
#      예) bash env/pi_sync.sh push pi@192.168.0.20 ondevice_kit pi_inputs outputs/vlm_models/model-F16.gguf outputs/vlm_models/model-Q8_0.gguf \
#              outputs/vlm_models/model-Q4_K_M.gguf outputs/vlm_models/mmproj-F16.gguf outputs/vlm_models/models_record.txt
#          (모델은 파일 단위로 준다. outputs/vlm_models 통째로 주면 Pi 에서 안 쓰는 BF16 3.6 GB 까지 간다. 2026-10-30: vlm_cand/ 4.7 GB 도 제외)
#      bash env/pi_sync.sh pull pi@<주소> [원격 폴더]
set -euo pipefail
CMD=${1:?push 또는 pull}
HOST=${2:?pi@<주소>}
REMOTE=${3:-ondevice_kit}
K=$(cd "$(dirname "$0")/.." && pwd)
cd "$K"
case "$CMD" in
  push)
    rsync -av --exclude '__pycache__' --exclude 'datasets/' --exclude 'splits/' --exclude 'vlm_eval/' \
      --exclude 'outputs/' --exclude 'logs/' --exclude 'logs_pi/' --exclude 'analysis/' --exclude 'vlm_cand/' ./ "$HOST:$REMOTE/"
    for p in "${@:4}"; do rsync -avR "$p" "$HOST:$REMOTE/"; done
    ;;
  pull)
    mkdir -p "logs_pi/${HOST#*@}"
    rsync -av "$HOST:$REMOTE/logs/" "logs_pi/${HOST#*@}/"
    ;;
  *) echo "push 또는 pull"; exit 1 ;;
esac
