---
title: "关系规划层"
description: "Host planner 如何在完全不调用设备接口的情况下生成分块、并行、可校验的执行计划。"
---

# 关系规划层

Host planner 仅使用 CPU 内存与元数据，将动态路由/描述符转换为 `ExecutionPlan`。

## 输入与输出

输入：

- 请求长度与逐 token/专家路由；
- 专家/权重组与 shape 元数据；
- 可选 TopK/KV 描述符、偏移与 Trie 约束；
- 限制参数：experts、chunk size、row limit、planner threads、minimum tokens。

输出：

```text
ExecutionPlan {
  tokens, relations,
  groups[]: {
    expert, op/weight identity,
    reads[], writes[],
    weight/group metadata
  },
  mapping, resources, stats
}
```

## 串行与并行

- **串行**：按 chunk/关系稳定线性扫描，构造专家组与成员/偏移数组。
- **并行**：按 token 区间切分给 worker；各 worker 生成局部稳定专家选择；协调线程按请求/chunk/专家顺序归并计数，分配关系 ID，切分分组，并行填写映射，并校验边界、顺序、路由与完整覆盖。

并行 worker 不调用 ACL、不分配设备内存。线程池与临时 vector 跨规划调用复用；除非显式开启计划缓存，否则不缓存上次路由或计划。

## 失败行为

- worker 异常在所有任务结束后抛出；不会下发半份计划。
- 校验失败（越界 token、重复/缺失行、错误偏移、成员覆盖、路由不一致）会在执行前抛错。
- `--row-limit` 将大的专家组切分为有界提交。

## Planner 选择

| Planner | 行为 |
|---|---|
| `serial` | 始终串行，确定性参考路径 |
| `parallel` | 强制并行，线程上限由 `--planner-threads` 控制 |
| `auto` | 保守内置门槛；未标定/ARM 主机回退 serial |
| `decision` | 关系决策层 + `ExecutionPlan` 转换 |

对于 `auto`，可在目标机器标定后使用 `--planner-min-tokens N` 覆盖内置门槛。`planner_reason` 记录 `single_worker`、`uncalibrated`、`below_threshold`、`above_threshold` 或强制策略。

## 校验与参考比较

计划内部校验：

- 所有读写索引在范围内且组大小匹配；
- token 覆盖完整且唯一；
- 专家顺序稳定、成员边界正确；
- 权重分组与 KV 反向映射（如存在）。

`--reference-check=off|sampled|full` 会额外构建独立串行参考计划，比较 groups/members/offsets/reads/writes/weights/KV inverse；不一致即 fail-closed。

## OpenFold ScenarioPlan → GE 物理组

OpenFold GE lowered 路径在 `scripts/kge_ge_lowering.py` 中把 `ScenarioPlan.groups[]`（语义关系组）通过 `plan_batches()`（核心 `_analyze_plan_batches`）推导为物理执行组（GE batch）；设计背景见 [docs/design/of_ge_orchestration_benefit.md](https://github.com/xuefenghao5121/kge-lang/blob/4742a94c51a9ac0e1830b7a0dac901a893f545cf/docs/design/of_ge_orchestration_benefit.md)，实验见[OpenFold GE 编排收益实验](../scenarios/openfold-ge-orchestration.md)。

1. **Union-Find / 等价约束**：对实例建立并查集，把同一语义组内 primitive 所属实例合并，并按分量内最小实例索引排序。策略门控：`individual` 仅允许单实例组；`grouped` 要求同 shape/长度；`padded` 要求 `padding_equivalent=true` 并以 `N=max(lengths)` 对齐。planner 名称 `individual`/`grouped`/`padded` 通过唯一映射转为显示名 `individual`/`grouped_by_length`/`padded_batch`。
2. **padded 退化与检查**：`grouped` 在长度全不唯一时可退化为 individual；`padded` 组必须满足 `N==max(lengths)` 并记录有效元素与 padding 开销。校验包括：批内 `N` 唯一、非 padded 同 shape、每个 `(batch, layer)` 恰被一个语义组覆盖且成员完全一致、策略结构推断与 `plan.strategy` 匹配；任一失败抛 `LoweringGroupError`，fail-closed。上游/下游还叠加 `verify_scenario_plan`（C++：非空、引用已知 primitive、两两合法、完整覆盖、依赖）与 `load_scenario_plan`（Python：schema/指纹/verified/结构）校验。
3. **指纹与 verified 门禁**：`content_fingerprint` 是规范 JSON 的 FNV-1a 64，覆盖 `schema_version/kind/module/strategy/module_params/template/requests/instances/primitives/groups/plan_contract/verify`，排除 `source/fingerprints/timing_ms/progressive_plan_verified` 等；`legacy_fingerprint` 仅供与 C++ 对照，不作门禁。L1（Python，总是执行）要求 `progressive_plan_verified==1`、`verify.ok`、指纹重算一致、结构重校验；L2（C++ `--plan-json` 复核）要求 `verified==1` 且 `content_fingerprint` 一致；`--auto`/`--manual-strategy` 模式下 plan 由同一 planner 子进程导出，`c_reverify="n/a"`。
4. **plan / descriptor / ledger 证据**：adapter 的 `--plan-out`/`--descriptor-out` 持久化计划与描述符；账本记录 `plan_identity`（plan 路径/sha256/fingerprint/verified/strategy/planner）与 `lowering_map`（每个 batch 的全部 layer、全部成员 `primitive_ids`）。O3 证据持久化了 80 份 `plans/`、80 份 `descriptors/`、140 份 `ledgers/`（80 份 KGE `ledger_source=kge_scenario_plan`、60 份 legacy `observational_legacy_ge`）；legacy 账本 `plan_identity=null`、`progressive_plan_verified=0`，不伪造 `verified=1`。
5. **语义组 vs 物理组**：`ScenarioPlan.groups[]` 是语义组，`execution_groups[]` 是 `plan_batches`/legacy 推导的物理组，不得混称。固定六实例 fixture 下每模块：`individual` 6 个物理组、`grouped_by_length` 3 个、`padded_batch`/`auto` 1 个；padded/auto 的 `padding_elements=7268`（`valid_elements=13618`、`padding_ratio≈0.348`）。

## 单元测试

`cpp/kge/core/tests/test_relation_plan.cpp` 覆盖映射、损坏计划、CPU 专家数值输出、非法路由、缺失/重复行、错误成员偏移以及跨分片/分组场景。运行方式见[快速上手](../getting-started.md)。
