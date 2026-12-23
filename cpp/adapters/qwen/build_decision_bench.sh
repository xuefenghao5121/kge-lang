#!/usr/bin/env bash
set -euo pipefail
CANN=${CANN:-/home/developer/Ascend/cann-9.2.0}
DIR=$(cd "$(dirname "$0")" && pwd)
CORE=$(cd "$DIR/../../kge/core" && pwd)
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Wno-error=cpp \
  -I"$DIR" -I"$CORE" -I"$CANN/include" -I"$CANN/include/aclnnop/level2" \
  "$DIR/kge_decision_bench.cpp" \
  -L"$CANN/lib64" -Wl,-rpath,"$CANN/lib64" \
  -lascendcl -lopapi -lnnopbase -o "$DIR/kge_decision_bench"
echo "built $DIR/kge_decision_bench"
