#!/usr/bin/env bash
# 서버 파이썬 환경 만들기. conda 가 있다고 가정한다.
# 사용: bash env/setup_env.sh [환경 이름, 기본 ondevice] [CUDA 휠 태그, 기본 cu126]
# 2026-11-01: 실제로 쓴 판(Python 3.11, torch 2.12.1+cu126)으로 맞췄다. 10/20 판은 Python 3.10 · torch 2.3.1 · cu121 이었다.
set -euo pipefail
NAME=${1:-ondevice}
CU=${2:-cu126}
conda create -y -n "$NAME" python=3.11
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$NAME"
pip install torch==2.12.1 torchvision==0.27.1 --index-url "https://download.pytorch.org/whl/$CU"
pip install -r "$(dirname "$0")/requirements.txt"
python - <<'EOF'
import torch, ultralytics, onnxruntime, cv2
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| ultralytics', ultralytics.__version__,
      '| onnxruntime', onnxruntime.__version__, '| cv2', cv2.__version__)
EOF
