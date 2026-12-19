# CANN GE Graph Engine Host Baseline Validation

Hardware: real NPU, CANN 9.2.0.

## GE compile environment fix
- `MatMulV3` failed due to missing op_proto/infer_datatype; with `IGNORE_INFER_ERROR=1` it failed
  TBE MatMulV3 tiling because output shape was empty;
- Fix: use `MatMulV2` (FP32) + `Swish`/`Mul`; add
  `LD_LIBRARY_PATH=.../opp/built-in/op_proto/lib/linux/aarch64`; graph inputs/weights preloaded
  to device via `Tensor.to_device()`; real MoE 4-expert graph built and executed.

## Synchronous run_graph baseline (1024 tokens, 111 relations)
- `Session.run_graph` median 9.253 ms (5 runs 8.69–11.93 ms), validation ok max_abs_err=0.00989;
- relation two-level e2e 0.969 ms; grouped_packed 3.083 ms; bucketed_padded 3.105 ms.

## Pure Host async submit metric (`run_graph_with_stream_async`)
- Host submit median **0.430 ms** (5 runs 0.407–1.808 ms; first-run warmup spike);
- device sync wait median 9.178 ms; e2e median 9.603 ms (not used as Host criterion);
- Same MoE 111-relation workload: relation Host span ~0.56 ms; grouped/bucketed Host spans ~2.68/2.70 ms;
  GE precompiled static graph Host submit 0.430 ms, excludes per-relation dynamic descriptor planning
  (static shape precompile, load/upload ~10.4 s).
