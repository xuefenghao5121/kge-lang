# Backend Contract、GE 适配、Artifact Cache 与计划调度验证

验证时间：2026-12-22，真机 NPU `Ascend910_9362`，CANN 9.2.0。

## 1. 实现内容

- **Backend Contract / Registry（`cpp/qwen_host_orch/backend.hpp`）**
  - `BackendCapabilities` 声明 op、dtype、async、graph_cache、max_group_rows；
  - `Registry::select()` 按 capability 选择 preferred backend，不满足时回退并返回 typed reason（如 `fallback_aclnn:unsupported dtype bf16`、`no_capable_backend:...`）；
  - 注册 ACLNN（matmul/silu/mul/index_select/reduce_sum/amax，bf16/fp32）与 GE（matmul/swish/mul，fp32）能力。
- **Artifact Cache（`backend.hpp`）**
  - 多条目/字节预算 LRU，key 含 backend、route/weight/kv 版本、plan/config hash、指针/bytes、rows/cols；
  - 统计 hits/misses/invalidations/evictions/oversized；用于缓存后端产物（GE 图/绑定对象等）。
- **Differential Verification（`backend.hpp` + 测试 + GE adapter）**
  - 对两份输出向量做全量容差比较与 checksum，覆盖 float 与 BF16 位模式；不一致 fail-closed；
  - 单测验证 mismatch 检出；`kge_moe_runner --dump-output PATH` 导出 ACLNN 输出，GE adapter `--aclnn-output PATH` 逐 token 做 ACLNN vs GE differential 校验。
- **GE backend 适配（`scripts/ge_backend_adapter.py` + runner `--dump-plan`）**
  - C++ runner 通过 `--dump-plan PATH` 导出关系中心 `ExecutionPlan`（groups/reads/writes + schedule/fingerprint），`.dot` 后缀输出 DOT；
  - 适配器以计划 JSON 为唯一分组依据，构造 CANN GE ES GraphBuilder 图（FP32 MatMulV2/Swish/Mul），执行并按 token 映射回 workload reference 做全量校验；
  - 保持关系中心边界：GE 只是执行后端，不改变规划/分组/映射。
- **Plan-level Schedule / Buffer Lifecycle（`cpp/qwen_host_orch/execution_schedule.hpp`）**
  - `build_schedule()` 为 groups 分配 buffer slot、统计 peak_rows/peak_bytes/double_buffered_groups，并生成确定性 plan fingerprint；
  - `plan_to_json()` / `plan_to_dot()` 输出执行计划与调度，供 golden/fixture 和排查使用；
  - MoE runner JSON 输出 `backend/backend_reason/schedule_slots/schedule_peak_rows/schedule_peak_bytes/schedule_fingerprint`。

## 2. 单测

```bash
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
  cpp/qwen_host_orch/test_backend.cpp -o /tmp/kge-test-backend && /tmp/kge-test-backend
```

结果：

```text
PASS: backend capability, artifact cache, differential check, schedule, plan dump
```

覆盖：GE BF16 能力不足回退 ACLNN、GE FP32 选中、无 capable backend fail、LRU 条目/字节/oversized/失效、float/BF16 differential 检出、schedule slot/peak 统计、fingerprint 确定性、DOT/JSON 输出。

## 3. 真机验证（short MoE，1024 tokens，111 关系）

### Backend capability

```bash
./cpp/qwen_host_orch/kge_moe_runner \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --mode relation_exec --planner decision --prepared --repeat 1 --iters 2 \
  --backend auto --dump-plan /tmp/moe_plan.json
```

输出：

```text
backend=aclnn
backend_reason=fallback_aclnn:unsupported dtype bf16
schedule_slots=4
schedule_peak_rows=402
schedule_peak_bytes=3145728
schedule_fingerprint=8185461634376695654
validation_ok=2048/2048
```

显式 `--backend ge` 在 BF16 workload 上按 capability contract fail-closed（不静默换精度）。

### GE backend adapter 执行计划

```bash
python3 scripts/ge_backend_adapter.py \
  --workload-dir /mnt/workspace/models/qwen_moe_workload \
  --plan-json /tmp/moe_plan.json --out-json /tmp/ge_result.json --iters 3
```

结果：

```text
backend=ge, plan_fingerprint=8185461634376695654, groups=4, rows=1024
load_ms=10157.23 (一次图加载)
host_submit_ms_median=0.235, sync_wait_ms_median=7.136, e2e_ms_median=7.355
validation_total=1024, validation_ok=1024, max_abs_err=0.009891, valid=1
```

ACLNN vs GE differential（`--dump-output` + `--aclnn-output`）：

```text
differential_total=1024
differential_ok=1
differential_max_abs_err=0.009891
differential_bad_rows=0
```

GE 图使用 FP32（MatMulV2/Swish/Mul），与 BF16 ACLNN 保持计划/分组/行映射一致，输出按同一 reference 全量校验通过；图加载成本与稳态执行分开报告。

## 4. 说明与边界

- 当前 GE 适配器走 out-of-process Python adapter，输入是 C++ 关系计划导出的 JSON；计划、分组、行映射仍由 KGE-LANG 产出，GE 仅作为执行后端；
- ACLNN 为当前 runner 的默认/自动后端；GE 的 BF16 支持可在后续通过 capability 扩展（当前明确只声明 FP32，避免静默精度切换）；
- GE 图内部编译/kernel 优化属于 GE 团队；我们负责计划 lowering、backend contract、artifact cache、适配与差分验证。
