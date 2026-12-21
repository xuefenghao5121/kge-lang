# Relation-Driven Execution on Real NPU: Online MoE Packing, Execution and Scatter

Validation date: 2026-12-20  
Code version: `02966328818afe1b89698090425e38114b0d0561` (`main`, commit `0296632`)  
Scope: online `relation_exec` / `grouped_exec` execution paths in `cpp/qwen_host_orch/kge_moe_runner.cpp` and legacy-mode regression. Sparse KV `proto/execution` remains a CPU prototype and was not ported to NPU in this validation.

## 1. Summary

1. **Real-NPU build succeeded**: `build_moe.sh` compiled under CANN 9.2.0 / Ascend910_9362 with only CANN header deprecation warnings.
2. **Numerical validation passed**: 96 measured runs on the 1024-token short workload passed full-token validation; on the 1M-token long workload, both modes validated 1,048,576 tokens. Paired runs had identical checksums.
3. **Short workload showed no stable performance gain**: with `row_limit=0`, relation/grouped e2e p50 were **1.717/1.659 ms**; with `row_limit=128`, **2.407/2.386 ms**. Relation metadata construction and coverage checks increased plan p50 by about **0.033 ms**, while submission counts and pack/transfer/compute paths were identical.
4. **1M long workload completed a single feasibility/performance sample**: relation/grouped e2e were **2408.700/2521.990 ms** (relation lower by about **4.5%**); a single sample is affected by H2D variance and cannot establish a stable gain.
5. **Legacy-mode regression passed**: `relation`, `grouped_packed`, `bucketed_padded` all ran and passed full valid-token numerical checks for 4/4 experts.
6. **Not directly comparable to historical Host-isolated results**: the new e2e includes online CPU packing, H2D, per-group sync, D2H and CPU scatter; some earlier reports used device-resident inputs and separately measured Host span. The measurement scopes differ.

## 2. Environment

| Item | Configuration |
|---|---|
| Execution | CPU container wakes and syncs to paired NPU container via `/usr/local/bin/remote_tool.sh` |
| SoC | `Ascend910_9362` |
| `npu-smi` | NPU 7, Chip 0/1, 64GB HBM per chip; process uses `aclrtSetDevice(0)` |
| Architecture / compiler | aarch64 / g++ 13.3.0 |
| CANN | 9.2.0 (`/home/developer/Ascend/cann-9.2.0`) |
| Python / NumPy (summary) | Python 3.12 / NumPy 1.26.4 |
| Build command | `bash cpp/qwen_host_orch/build_moe.sh` |

## 3. Workloads and Measurement Scope

Reuses existing real Qwen2.5 layer-0 MLP weights, hidden states, and proxy top-1 routing on the NPU container. Each token routes to one expert; expert computation is gate/up MatMul, SiLU, Mul, down MatMul, five ACLNN ops.

| Workload | tokens | requests / chunk | experts / K / NE | Expert token counts | Relations |
|---|---:|---|---|---|---:|
| `qwen_moe_workload` | 1,024 | 32 requests; `desc_meta.txt` has no 5th field, chunk defaults to `2^30` | 4 / 1536 / 2240 | 55, 402, 339, 228 | 111 |
| `qwen_moe_long_workload` | 1,048,576 | 1 request; chunk=2048 | 4 / 1536 / 2240 | 56,320, 411,648, 347,136, 233,472 | 2048 |

- `relation_exec` constructs relations by request, chunk, expert online, then splits batches by expert and `row_limit`.
- `grouped_exec` collects raw tokens by expert and uses the same row limit and execution path without relation membership.
- Both modes start from raw `input.bin`, execute CPU packing, synchronous H2D, ACLNN submission, stream sync, D2H, CPU scatter, then compare against `ref.bin` independently in original token order.
- `e2e_ms` runs from planning to all-token write-back and **excludes** reference comparison, warmup, weight loading and process startup.
- `plan_ms_total` includes relation/group construction and mapping checks; `sync_wait_ms` is `aclrtSynchronizeStream` wall time; `throughput` uses gathered useful tokens in the iteration.
- Numerical tolerance uses default `0.05` (BF16 output). New online modes count `validation_total/ok` in tokens.

## 4. 1024-Token Short Workload Performance

### 4.1 Overall Results

24 independent processes per `row_limit` and mode; each process warms up once and measures once. Mode order was randomly swapped, totaling **96 measured runs**. p50/p95 use NumPy linear quantiles.

| row_limit | Mode | Submission groups | e2e p50 (ms) | e2e p95 (ms) | e2e mean (ms) | plan p50 (ms) | Throughput p50 (tok/s) | Max abs err |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | relation_exec | 4 | **1.7165** | 1.7901 | 1.7173 | 0.0446 | 596,555 | 0.00195312 |
| 0 | grouped_exec | 4 | **1.6594** | 1.7994 | 1.6847 | 0.0125 | 617,102 | 0.00195312 |
| 128 | relation_exec | 10 | **2.4072** | 2.4389 | 2.4063 | 0.0461 | 425,385 | 0.00390625 |
| 128 | grouped_exec | 10 | **2.3858** | 2.4534 | 2.3911 | 0.0130 | 429,216 | 0.00390625 |

With `row_limit=128`, batch counts for the four experts are 1, 4, 3, 2, increasing submissions from 4 to 10; both modes have identical submission counts and max group size. Splitting batches increased e2e p50 by about 0.7 ms, mainly from more H2D, launches and syncs, not relation metadata.

### 4.2 Paired Comparison

For each rep, compute `grouped_e2e / relation_e2e`:

| row_limit | Ratio p50 | Ratio mean | Min | Max | Interpretation |
|---:|---:|---:|---:|---:|---|
| 0 | 0.9761 | 0.9816 | 0.9168 | 1.0912 | Paired median ratio means relation is about 2.4% longer; fluctuation spans about ±9%, no stable gain |
| 128 | 0.9896 | 0.9938 | 0.9684 | 1.0247 | Relation is about 1.0% longer; small difference |

In absolute e2e p50 terms, relation adds about **0.057 ms / 0.021 ms** under the two row limits; in mean terms about **1.9% / 0.6%**. These are smaller than some transfer and run-to-run variance.

### 4.3 Stage Medians (ms)

| row_limit | Mode | plan | pack | H2D | launch | sync wait | D2H | scatter |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | relation | 0.0446 | 0.3025 | 0.2592 | 0.1670 | 0.4803 | 0.2660 | 0.1165 |
| 0 | grouped | 0.0125 | 0.2971 | 0.2567 | 0.1654 | 0.4791 | 0.2680 | 0.1172 |
| 128 | relation | 0.0461 | 0.3073 | 0.3352 | 0.3900 | 0.7578 | 0.3373 | 0.1284 |
| 128 | grouped | 0.0130 | 0.3079 | 0.3422 | 0.3934 | 0.7485 | 0.3449 | 0.1278 |

The measurable relation increment is mainly planning and member coverage checks; pack, H2D, launch, sync, D2H and scatter are essentially identical, matching the design that both modes generate equivalent physical batches.

### 4.4 Numerical Results

- For every configuration and mode, all 24 runs had `validation_ok=validation_total=1024`.
- Each configuration/mode validated 24,576 tokens; four configurations total 98,304 token outputs.
- Relation/grouped runs in the same round had identical checksums.
- All outputs were finite; max abs error was far below tolerance 0.05.

## 5. 1M-Token Long Workload

Each mode ran once with `row_limit=0`, warmup once and measure once. This validates 2048 relations, million-token mapping, large buffers and full write-back; it is not a stable p50/p95 sample.

| Mode | Relations | Submission groups | e2e (ms) | plan (ms) | pack (ms) | H2D (ms) | sync wait (ms) | D2H (ms) | scatter (ms) | Throughput (tok/s) | Validation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| relation_exec | 2048 | 4 | **2408.700** | 9.937 | 527.833 | 721.404 | 126.159 | 717.695 | 173.794 | 435,328 | 1,048,576 / 1,048,576 |
| grouped_exec | 0 | 4 | **2521.990** | 7.758 | 535.899 | 842.206 | 126.216 | 707.720 | 170.033 | 415,774 | 1,048,576 / 1,048,576 |

Both modes had max abs error **0** and checksum `1896061428968061850`. The single-sample e2e difference was 113.29 ms while H2D alone differed by 120.80 ms; therefore the ~4.5% e2e difference cannot be attributed directly to relation planning and needs more repeated sampling and transfer stability analysis.

`peak_row_bytes` was 2,529,165,312 B (~2.36 GiB), covering only simultaneously live packed/result row buffers and excluding final output, relation metadata, weights, device workspace and other device buffers.

## 6. Legacy-Mode Regression

Using the same 1024-token workload, each legacy mode ran once with `--repeat 1 --iters 1`. The legacy validator counts experts; without `--validate-rows`, each expert checks all its valid tokens, so `4/4` means all four experts passed full valid-row checks.

| Mode | plan total (ms) | launch total (ms) | host span (ms) | sync wait (ms) | e2e (ms) | Validation | Max abs err |
|---|---:|---:|---:|---:|---:|---|---:|
| relation | 0.5983 | 0.1539 | 0.7523 | 0.3789 | 1.1317 | 4/4 experts | 0.00195312 |
| grouped_packed | 2.5062 | 0.1454 | 2.6516 | 0.3858 | 3.0379 | 4/4 experts | 0.00195312 |
| bucketed_padded | 2.4789 | 0.1352 | 2.6141 | 0.2807 | 2.8952 | 4/4 experts | 0.00195312 |

`relation` and `grouped_packed` had the same checksum; `bucketed_padded` differs due to padding computation/layout, as expected. These are single-run smoke regressions, not stable comparisons among legacy modes.

## 7. Limitations and Next Steps

1. The short workload has only 1024 tokens; planning overhead and transfer jitter are on the same order. Results only show no obvious gain under equivalent physical batches, and cannot extrapolate to 1M or more requests.
2. The online path synchronizes per group and reuses expert buffers; it does not implement asynchronous H2D/compute/D2H pipelining. Therefore this e2e cannot evaluate historical async-pipeline gains.
3. The long workload should run at least 20–30 randomized paired repetitions and report H2D, D2H, pack, scatter and device sync distributions separately before judging whether the ~4.5% difference is repeatable.
4. To evaluate pure Host planning advantage, continue using device-resident input/output and isolated Host span; to evaluate end-to-end online execution, use the unified scope in this report including data movement and write-back.
5. This validation uses proxy top-1 routing and a single-layer MLP component, not full Qwen or MoE end-to-end accuracy/performance.

## 8. Reproduction

On the NPU container:

```bash
cd /mnt/workspace/xuefenghao/kge-lang
source /home/developer/Ascend/cann-9.2.0/set_env.sh
bash cpp/qwen_host_orch/build_moe.sh

./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --mode relation_exec --row-limit 0 \
  --repeat 1 --iters 1 --json-out /tmp/relation_exec.json

./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --mode grouped_exec --row-limit 0 \
  --repeat 1 --iters 1 --json-out /tmp/grouped_exec.json
```

Change `--workload-dir` to `/mnt/workspace/models/qwen_moe_long_workload` to reproduce the 1M-token single run; change `--row-limit` to `128` to reproduce batch splitting. The 24-round randomized paired process matches Section 3 of `docs/relation_execution.md`; summary uses `e2e_ms`, `plan_ms_total`, stage timings and validation fields from each JSON.

When executing through the CPU container's `remote_tool.sh`, sync the repository to the NPU container first; `/mnt/workspace` is not a shared disk between the two containers.

## 9. Raw Results

The session pulled the following results back to `/tmp/opencode/kge-npu-results/` on the CPU container:

- `kge-npu-bench/summary.json`: short-workload summary;
- `kge-npu-bench/records.json`: complete 96-measurement records;
- `kge-npu-bench/<row_limit>/<mode>-<rep>.json`: single-run JSONs;
- `kge_relation_long.json`, `kge_grouped_long.json`: long-workload results;
- `kge_relation_legacy.json`, `kge_grouped_packed_legacy.json`, `kge_bucketed_padded_legacy.json`: legacy-mode regression results.

Remote temporary copies were in `/tmp/kge-npu-bench/` and `/tmp/kge_*_long.json` / `/tmp/kge_*_legacy.json`. These are temporary test artifacts and are not published with the Git repository.
