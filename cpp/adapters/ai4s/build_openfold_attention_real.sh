#!/usr/bin/env bash
set -euo pipefail
CANN=${CANN:-/home/developer/Ascend/cann-9.2.0}
DIR=$(cd "$(dirname "$0")" && pwd)
g++ -std=c++17 -O2 -pthread -I"$DIR/../../kge/core" -I"$DIR/../../kge/backends/aclnn" -I"$DIR" -I"$CANN/include" -I"$CANN/include/aclnnop/level2" "$DIR/kge_openfold_attention_real_runner.cpp" -L"$CANN/lib64" -Wl,-rpath,"$CANN/lib64" -lascendcl -lopapi -lnnopbase -o "$DIR/kge_openfold_attention_real_runner"
echo "built $DIR/kge_openfold_attention_real_runner"
