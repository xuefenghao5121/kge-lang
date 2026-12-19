#!/usr/bin/env bash
set -euo pipefail
CANN=${CANN:-/home/developer/Ascend/cann-9.2.0}
DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$DIR/../.." && pwd)
OUTDIR=${OUTDIR:-"$ROOT/data/kge_cann_backend_validation"}
mkdir -p "$OUTDIR"

bash "$DIR/build.sh" >/tmp/kge_cann_build.log 2>&1

export ASCEND_GLOBAL_LOG_LEVEL=${ASCEND_GLOBAL_LOG_LEVEL:-3}
SERIALIZE_ACL=""
if [ "${KGE_REAL_NPU:-0}" != "1" ]; then
  SIM_LIB=${SIM_LIB:-/tmp/opencode/sim_b4/lib}
  export LD_LIBRARY_PATH="$SIM_LIB:$CANN/lib64:${LD_LIBRARY_PATH:-}"
  export LD_PRELOAD="${SIM_LIB}/libruntime_cmodel.so"
  export ASCEND_OPP_PATH=${KGE_SIM_OPP_PATH:-/tmp/opencode/opp_b4}
  # Local simulator's ACL/ACLNN host calls are not safe under concurrent
  # worker allocations; serialize only in simulator functional validation.
  SERIALIZE_ACL="--serialize-acl"
else
  export LD_LIBRARY_PATH="$CANN/lib64:${LD_LIBRARY_PATH:-}"
  unset LD_PRELOAD
fi

for Q in 4 8 16; do
  for MODE in serial relation; do
    if [ "$MODE" = "relation" ]; then
      WORKERS=2
      TAG="relation_w2"
    else
      WORKERS=0
      TAG="serial"
    fi
    "$DIR/kge_cann_runner" --mode "$MODE" --workers "$WORKERS" \
      --relations "$Q" --topk 256 --chunk 1 --repeat 3 $SERIALIZE_ACL \
      --json-out "$OUTDIR/${TAG}_Q${Q}.json" \
      > "$OUTDIR/${TAG}_Q${Q}.log" 2>&1
  done
done

python3 - "$OUTDIR" <<'PY'
import json, sys, os
outdir = sys.argv[1]
ok = True
for q in (4, 8, 16):
    data = {}
    for tag in ("serial", "relation_w2"):
        p = os.path.join(outdir, f"{tag}_Q{q}.json")
        d = json.load(open(p))
        # use last repeat (steady state)
        last = d[-1]
        data[tag] = last
        if last["validation_failed"] != 0 or last["validation_ok"] != q:
            print(f"FAIL {tag} Q={q}: {last}")
            ok = False
        if last["host_events"] != 3 * q or last["launches"] != q:
            print(f"FAIL event counts {tag} Q={q}")
            ok = False
    if data["serial"]["checksum"] != data["relation_w2"]["checksum"]:
        print(f"FAIL checksum mismatch Q={q}: {data['serial']['checksum']} vs {data['relation_w2']['checksum']}")
        ok = False
    else:
        print(f"OK Q={q}: checksum={data['serial']['checksum']} "
              f"serial_host_ms={data['serial']['host_span_ms']:.3f} "
              f"relation_w2_host_ms={data['relation_w2']['host_span_ms']:.3f} "
              f"compression={data['serial']['host_span_ms']/max(data['relation_w2']['host_span_ms'],1e-9):.2f}x")
sys.exit(0 if ok else 1)
PY
