#!/usr/bin/env bash
set -euo pipefail
CANN=${CANN:-/home/developer/Ascend/cann-9.2.0}
DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$DIR/../.." && pwd)
OUT=${OUT:-"$ROOT/data/minimal_npu_op_validation.log"}

bash "$DIR/build.sh" >/tmp/minimal_npu_op_build.log 2>&1
export ASCEND_GLOBAL_LOG_LEVEL=${ASCEND_GLOBAL_LOG_LEVEL:-3}
if [ "${KGE_REAL_NPU:-0}" != "1" ]; then
  SIM_LIB=${SIM_LIB:-/tmp/opencode/sim_b4/lib}
  export LD_LIBRARY_PATH="$SIM_LIB:$CANN/lib64:${LD_LIBRARY_PATH:-}"
  export LD_PRELOAD="${SIM_LIB}/libruntime_cmodel.so"
  export ASCEND_OPP_PATH=${KGE_SIM_OPP_PATH:-/tmp/opencode/opp_b4}
else
  export LD_LIBRARY_PATH="$CANN/lib64:${LD_LIBRARY_PATH:-}"
  unset LD_PRELOAD
fi
export VECTOR_ADD_KERNEL_PATH="$DIR/vector_add_kernel.o"
"$DIR/vector_add_host" > "$OUT" 2>&1
rc=$?
cat "$OUT"
exit $rc
