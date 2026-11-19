#!/usr/bin/env bash
# 만든 데이터셋(타일·crop)을 다른 서버로 옮기기 좋게 묶는다: 4 GB 조각 tar + sha256.
# 사용: bash scripts/13_pack.sh <묶을 폴더> <출력 폴더>
# 받는 쪽: sha256sum -c SHA256SUMS && cat <이름>.tar.part-* | tar -xf - -C <풀 위치>
set -euo pipefail
SRC=${1:?묶을 폴더}
OUT=${2:?출력 폴더}
NAME=$(basename "$SRC")
mkdir -p "$OUT"
tar -cf - -C "$(dirname "$SRC")" "$NAME" | split -b 4G -d - "$OUT/$NAME.tar.part-"
(cd "$OUT" && sha256sum "$NAME".tar.part-* > SHA256SUMS)
du -sh "$OUT"/"$NAME".tar.part-*
echo "옮긴 뒤: (cd <받은 폴더> && sha256sum -c SHA256SUMS) && cat $NAME.tar.part-* | tar -xf -"
