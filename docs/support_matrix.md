# kge-lang 支持矩阵与性能协议

## 1. 关系类型与执行支持

| 能力 | Host 计划 | 真实 NPU 执行 | 说明/边界 |
|---|---|---|---|
| Dense MoE `relation_exec` / `grouped_exec` | 支持 | 支持 | 真实 ACLNN expert MLP；`--planner serial/parallel/auto/decision` |
| 共享权重 dense 合并（MoE/多塔） | 支持（`relation_exec --planner decision`） | 支持 | `weight_groups.txt`；关系合并 + CostModel 物理分组；KV/Beam 无多 dense 权重共享语义 |
| KV `auto/shared/tiled/direct` 策略 | 支持 | 支持 | `kge_kv_runner`：`aclnnIndexSelect` + `aclnnReduceSum/aclnnAmax` |
| KV reducer `sum` / `max` | 支持 | 支持 | 其它 reducer / 自定义 contract lowering 仍为规划扩展 |
| KV union/tiled inverse | 支持 | 支持 | 全量前向与反向映射校验 |
| KV 设备 prepared binding | 支持 | 支持 | `BindingGuard`：snapshot/指针/bytes/shape/op/config |
| MoE Host plan cache / prepared workspace | 支持 | 支持 | `--plan-cache`、`--prepared` |
| MoE device prepared binding | 支持 | 支持 | `kge_moe_runner --prepared`；`BindingGuard`：snapshot/指针/rows/cols/mode/row_limit/plan 指纹；`--invalidate-binding-at` |
| Backend contract / GE adapter / artifact cache | 支持 | 支持（MoE GE FP32 plan adapter；KV/Beam capability contract） | `backend.hpp` capability/fallback、ArtifactCache、differential check、`--backend`、`--dump-plan`、KV/Beam backend plan/dump/cache/budget |
| 分布式 halo / paged offload | 规划中 | 不支持 | 仅 Host 设计方向 |
| Autograd/VJP | 不支持 | 不支持 | 预留 MappingContract 双向契约 |

## 2. 策略与回退

| 策略 | 选择条件 | 回退 |
|---|---|---|
| Dense serial/parallel | `CostModel` 估算；`--decision-strategy auto/serial/parallel` | 小任务自动 serial |
| KV `auto` | greedy bucket + associative/deterministic + overlap/budget/min_rows | 不满足时 direct + fallback reason |
| KV `shared` | 显式；忽略 min_rows，保留代数/overlap/budget | direct（non-associative/non-deterministic/low_overlap/budget） |
| KV `tiled` | 按 tile_relations/tile_rows 连续分块，tile 内 shared/direct | tile 低重叠/预算/代数回退 direct |
| KV `direct` | 强制关系级 direct | 无 |
| Plan cache | snapshot/version/config 匹配 | 失效重算，记录 invalidations/evictions |
| Prepared binding | guard 校验通过 | guard 失效重建 binding |

## 3. Benchmark 协议

- **主对比口径**：一般用户未使用 KGE-LANG 的常规 PyTorch/torch_npu 实现（before） vs 使用 KGE-LANG runner（after）；相同负载/dtype/全量校验；Host 与 E2E 分开报告；内部 grouped/bucketed 与 CANN GE 仅作消融/参考；
- **Host pre-NPU**：`plan_ms_total`、`select_ms`、`decision_ms`、`group_plan_ms`、`pack_ms`、`host_pre_npu_ms`；
- **执行分段**：`launch_ms_total`、`sync_wait_ms`、`d2h_ms`、`e2e_ms` 单独报告；
- **KV device**：`plan_ms/h2d_kv_ms/prepare_ms/binding_ms/launch_ms/sync_wait_ms/e2e_ms`；
- **正确性**：全量 token 校验、checksum、`plan_equivalent`、KV CPU reference；
- **缓存/绑定口径**：`plan_cache_*`、`prepared_mode/prepare_ms`、`binding_*` 独立统计，不把缓存命中或 prepare 时间混入规划时间；
- **Host-only 与 E2E 分离**：不以 E2E 替代 Host pre-NPU 结论；性能声明需注明测量边界、worker 数、样本数与重复次数。
