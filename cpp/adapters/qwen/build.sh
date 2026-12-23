#!/usr/bin/env bash
set -euo pipefail
CANN=${CANN:-/home/developer/Ascend/cann-9.2.0}
DIR=$(cd "$(dirname "$0")" && pwd)
CORE=$(cd "$DIR/../../kge/core" && pwd)
OUT=${1:-"$DIR/kge_qwen_runner"}
g++ -std=c++17 -O2 -pthread \
  -I"$DIR" -I"$CORE" -I"$CANN/include" -I"$CANN/include/aclnnop/level2" \
  "$DIR/kge_qwen_runner.cpp" \
  -L"$CANN/lib64" -Wl,-rpath,"$CANN/lib64" \
  -lascendcl -lopapi -lnnopbase -o "$OUT"
echo "built $OUT"
