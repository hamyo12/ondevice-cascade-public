#!/usr/bin/env bash
# llama.cpp 빌드. Pi 5 와 서버가 같은 커밋을 써야 한다(개선안 2.2: 모든 형식을 같은 커밋으로 만든다).
# 사용: bash env/build_llamacpp.sh <커밋 해시> [설치 폴더, 기본 ~/llama.cpp] [cuda|cpu, 기본 cuda]   (Pi 5 는 cpu)
#       병렬 수는 JOBS(기본 nproc). Pi 5(8 GB)는 JOBS=4 — -j 를 비워 두면 make 가 무제한으로 띄워 메모리가 모자랄 수 있다(2026-10-30).
# 커밋은 팀이 정해 고정한다(개선안 4절 "0주차 기록"). 정하지 않았으면 먼저 정할 것.
set -euo pipefail
COMMIT=${1:?llama.cpp 커밋 해시를 지정하세요}
DIR=${2:-$HOME/llama.cpp}
BACKEND=${3:-cuda}
if [ -n "${SKIP_GIT:-}" ]; then   # 소스 tar 로 받은 경우(2026-10-30, setup_pi.sh SRC_TAR=): git 없이 그 폴더를 그대로 빌드
  [ -f "$DIR/CMakeLists.txt" ] || { echo "소스가 없다: $DIR"; exit 1; }
else
  [ -d "$DIR/.git" ] || git clone https://github.com/ggml-org/llama.cpp "$DIR"
  git -C "$DIR" fetch --all
  git -C "$DIR" checkout "$COMMIT"
fi
OPTS=""
[ "$BACKEND" = cuda ] && OPTS="-DGGML_CUDA=ON"
[ "$BACKEND" = cpu ] && OPTS="-DGGML_CPU_KLEIDIAI=OFF"   # Pi 5: KleidiAI 는 A76 에서 오히려 느렸다(디바이스 조사 3.1)
# libcurl 개발 헤더가 없는 Pi(sudo 없음)는 LLAMA_CURL=OFF 로 빌드한다(2026-10-30). 모델은 로컬 파일이라 서버 기능에는 영향 없음
OPTS="$OPTS -DLLAMA_CURL=${LLAMA_CURL:-ON}"
cmake -S "$DIR" -B "$DIR/build" -DCMAKE_BUILD_TYPE=Release $OPTS
cmake --build "$DIR/build" -j "${JOBS:-$(nproc)}" --target llama-server llama-quantize llama-mtmd-cli llama-bench
{
  echo "commit: $(git -C "$DIR" rev-parse HEAD 2>/dev/null || echo "$COMMIT (source tar, git 없음 — --version 에는 unknown 으로 찍힌다)")"
  echo "backend: $BACKEND"
  echo "date: $(date -Iseconds)"
  uname -a
} | tee "$DIR/build/build_record.txt"
