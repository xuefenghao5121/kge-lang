#!/usr/bin/env bash
set -euo pipefail
CANN=${CANN:-/home/developer/Ascend/cann-9.2.0}
DIR=$(cd "$(dirname "$0")" && pwd)
KERNEL="$DIR/vector_add_kernel.o"
HOST="$DIR/vector_add_host"

"$CANN/bin/bisheng" -x cce -O3 -std=c++17 \
  --cce-aicore-arch=dav-c220-vec --cce-aicore-only \
  -I"$CANN/aarch64-linux/asc/include" \
  -I"$CANN/aarch64-linux/asc/include/basic_api" \
  -I"$CANN/aarch64-linux/asc/include/adv_api" \
  -I"$CANN/aarch64-linux/asc/include/c_api" \
  -I"$CANN/aarch64-linux/asc/impl/adv_api" \
  -I"$CANN/aarch64-linux/asc/impl/basic_api" \
  -I"$CANN/aarch64-linux/asc/impl/c_api" \
  -I"$CANN/aarch64-linux/asc/impl/utils" \
  -I"$CANN/aarch64-linux/asc" \
  -I"$CANN/include" -I"$CANN/include/ascendc" \
  -c "$DIR/vector_add_kernel.cpp" -o "$KERNEL"

g++ -std=c++17 -O2 -I"$CANN/include" "$DIR/vector_add_host.cpp" \
  -L"$CANN/lib64" -Wl,-rpath,"$CANN/lib64" -lascendcl -o "$HOST"
echo "built $KERNEL and $HOST"
