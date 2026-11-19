#!/usr/bin/env bash
# Pi 5 처음 한 번 설정: 패키지, 파이썬 venv, llama.cpp CPU 빌드(서버와 같은 커밋), 환경 기록.
# 전제: 64-bit Linux(Raspberry Pi OS Lite 권장), 이 키트가 ~/ondevice_kit 에 있다(env/pi_sync.sh push 또는 env/pi_http.sh get).
# 사용: bash env/setup_pi.sh <llama.cpp 커밋 해시> [venv 위치, 기본 ~/venv-ondevice]
# 변형(2026-10-30, 웹으로 받은 Pi 처럼 sudo 가 없을 때 — 온디바이스AI_Pi5_원격접속_전달방안.md 2절):
#   sudo 가 안 되면 apt 단계를 자동으로 건너뛴다(강제로 건너뛰려면 SKIP_APT=1). cmake 가 없으면 venv 에 pip 로 넣는다.
#   libcurl 헤더가 없으면 LLAMA_CURL=OFF 로 빌드한다. 컴파일러(gcc/g++)가 없으면 PREBUILT 를 쓰라고 알리고 멈춘다.
#   PREBUILT=<tar.gz>  빌드 대신 llama.cpp 공식 릴리스 바이너리(b11669 = 같은 커밋, arm64, glibc ≥ 2.38 = Trixie 전용)를 ~/llama.cpp-bin 에 푼다
#                      → 이후 스크립트는 LLAMA_DIR=~/llama.cpp-bin 으로 실행한다.
#   WHEELS=<폴더>      인터넷 없는 Pi: pip 를 그 폴더의 휠로만 설치한다(서버 make_pi_bundle.sh WHEELS=1 → pi_bundle/wheels_py3XX, Pi 의 python3 버전에 맞는 것).
#   SRC_TAR=<tar.gz>   git clone 대신 소스 tar(pi_bundle/llama.cpp-620d2225c-src.tar.gz)를 ~/llama.cpp 에 풀어 빌드한다(GitHub 에 못 닿을 때).
set -euo pipefail
COMMIT=${1:?llama.cpp 커밋 해시를 지정하세요(서버와 같은 것)}
VENV=${2:-$HOME/venv-ondevice}
K=$(cd "$(dirname "$0")/.." && pwd)

# 1) 시스템 패키지
if [ -n "${SKIP_APT:-}" ]; then
  echo "[apt] SKIP_APT=1: 건너뜀"
elif sudo -n true 2>/dev/null || id -Gn | grep -qwE 'sudo|wheel|adm'; then
  sudo apt-get update
  sudo apt-get install -y git cmake build-essential python3-venv python3-dev rsync curl libcurl4-openssl-dev tmux
else
  echo "[apt] sudo 가 안 된다: 건너뜀. 있는 도구로 진행 — git=$(command -v git || echo -) cmake=$(command -v cmake || echo -) gcc=$(command -v gcc || echo -) python3-venv=$(python3 -c 'import venv, ensurepip' 2>/dev/null && echo ok || echo 없음)"
fi

# 2) 파이썬 venv + 패키지
if ! python3 -m venv --clear "$VENV" 2>/dev/null; then
  echo "[venv] python3 -m venv 실패(python3-venv 없음) → --without-pip 로 만들고 get-pip 로 pip 를 넣는다"
  python3 -m venv --clear --without-pip "$VENV"
  curl -fsSL https://bootstrap.pypa.io/get-pip.py | "$VENV/bin/python"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
if [ -n "${WHEELS:-}" ]; then
  echo "[pip] 오프라인: $WHEELS 의 휠만 사용"
  pip install --no-index --find-links "$WHEELS" -r "$K/env/requirements_pi.txt"
else
  pip install --upgrade pip
  pip install -r "$K/env/requirements_pi.txt"
fi

# 3) llama.cpp: 빌드 또는 릴리스 바이너리
if [ -n "${PREBUILT:-}" ]; then
  D="$HOME/llama.cpp-bin"; mkdir -p "$D/build"
  tar xzf "$PREBUILT" -C "$D"
  SUB=$(tar tzf "$PREBUILT" | head -1 | cut -d/ -f1)        # llama-b11669
  ln -sfn "$D/$SUB" "$D/build/bin"                           # 31·43 이 쓰는 경로 $LLAMA_DIR/build/bin/llama-server
  if ! "$D/build/bin/llama-server" --version 2>&1 | tail -2; then
    echo "!! 릴리스 바이너리 실행 실패. 'GLIBC_2.38 not found' 면 OS 가 Bookworm(glibc 2.36): 이 바이너리는 못 쓴다 → 소스 빌드(컴파일러 필요) 또는 Trixie"
    exit 1
  fi
  { echo "commit: $COMMIT (prebuilt release $SUB, ggml-cpu 변형 자동 선택, KleidiAI 포함 여부 미확인)"; echo "backend: cpu-release"; echo "date: $(date -Iseconds)"; uname -a; } | tee "$D/build/build_record.txt"
  LLAMA_DIR="$D"
else
  command -v gcc >/dev/null && command -v g++ >/dev/null || { echo "!! 컴파일러가 없다(sudo 도 없음). 릴리스 바이너리로: PREBUILT=~/llama-b11669-bin-ubuntu-arm64.tar.gz bash env/setup_pi.sh $COMMIT  (pi_http.sh get 이 받아 둔다; Trixie 전용)"; exit 1; }
  if ! command -v cmake >/dev/null; then
    echo "[cmake] 없음 → venv 에 pip 로 설치"
    if [ -n "${WHEELS:-}" ]; then pip install --no-index --find-links "$WHEELS" cmake ninja; else pip install cmake ninja; fi
  fi
  ls /usr/include/*/curl/curl.h /usr/include/curl/curl.h >/dev/null 2>&1 || { echo "[curl] libcurl 헤더 없음 → LLAMA_CURL=OFF"; export LLAMA_CURL=OFF; }
  if [ -n "${SRC_TAR:-}" ]; then
    echo "[src] $SRC_TAR → ~/llama.cpp (git 없이 빌드)"
    mkdir -p "$HOME/llama.cpp"; tar xzf "$SRC_TAR" -C "$HOME/llama.cpp" --strip-components=1
    export SKIP_GIT=1
  fi
  JOBS=${JOBS:-4} bash "$K/env/build_llamacpp.sh" "$COMMIT" "$HOME/llama.cpp" cpu   # 4코어·8 GB: -j4
  LLAMA_DIR="$HOME/llama.cpp"
fi

# 4) 환경 기록(개선안 4절 "0주차 기록")
mkdir -p "$K/logs"
{
  echo "date: $(date -Iseconds)"
  uname -a
  grep -E 'PRETTY_NAME|VERSION_CODENAME' /etc/os-release
  grep -m1 -E 'Model|model name' /proc/cpuinfo || true
  { [ -r /proc/device-tree/model ] && tr -d '\0' < /proc/device-tree/model && echo; } || true
  command -v vcgencmd >/dev/null && vcgencmd version || true
  free -m
  command -v gcc >/dev/null && echo "fp16 vector arithmetic macro: $(gcc -mcpu=native -dM -E - </dev/null | grep -c __ARM_FEATURE_FP16_VECTOR_ARITHMETIC)" || true
  echo "sudo: $(sudo -n true 2>/dev/null && echo yes || echo no)"
  echo "LLAMA_DIR: $LLAMA_DIR"
  cat "$LLAMA_DIR/build/build_record.txt"
  python -c "import onnxruntime as o, numpy, cv2; print('onnxruntime', o.__version__, o.get_available_providers(), '| numpy', numpy.__version__, '| cv2', cv2.__version__)"
  pip freeze
} | tee "$K/logs/pi_env_record.txt"
echo "다음: 측정 전마다 sudo bash env/pi_prepare_run.sh (sudo 없으면 bash env/pi_prepare_run.sh --report), 그 다음 LLAMA_DIR=$LLAMA_DIR bash scripts/43_pi_baseline.sh ... (PI.md)"
