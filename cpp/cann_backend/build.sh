#!/usr/bin/env bash
set -euo pipefail
CANN=${CANN:-/home/developer/Ascend/cann-9.2.0}
DIR=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-"$DIR/kge_cann_runner"}
g++ -std=c++17 -O2 -pthread \
  -I"$DIR" -I"$CANN/include" -I"$CANN/include/aclnnop/level2" \
  "$DIR/kge_cann_backend.cpp" "$DIR/kge_cann_runner.cpp" \
  -L"$CANN/lib64" -Wl,-rpath,"$CANN/lib64" \
  -lascendcl -lopapi -lnnopbase -o "$OUT"
echo "built $OUT"
