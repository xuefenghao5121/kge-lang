#!/usr/bin/env bash
set -euo pipefail
DIR=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-/opt/buildtools/python-3.12.9}
TORCH=$PY/lib/python3.12/site-packages/torch
NPU=$PY/lib/python3.12/site-packages/torch_npu
CANN=${CANN:-/home/developer/Ascend/cann-9.2.0}
SRC=${1:-test_ext.cpp}
OUT=${2:-test_ext}
SUFFIX=$(python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
g++ -std=c++17 -O3 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 \
  -DTORCH_EXTENSION_NAME=$OUT \
  -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" \
  -I"$NPU/include" -I"$NPU/include/third_party/acl/inc" -I"$CANN/include" \
  -I"$PY/include/python3.12" \
  "$DIR/$SRC" \
  -L"$TORCH/lib" -Wl,-rpath,"$TORCH/lib" -ltorch -ltorch_cpu -lc10 -ltorch_python \
  -L"$NPU/lib" -Wl,-rpath,"$NPU/lib" -ltorch_npu \
  -L"$CANN/lib64" -Wl,-rpath,"$CANN/lib64" -lascendcl \
  -o "$DIR/$OUT$SUFFIX"
echo "built $DIR/$OUT$SUFFIX"
