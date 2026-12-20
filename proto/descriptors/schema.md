# 关系描述符 schema

一条关系对应 DSA Indexer 为一个 query 选出的 TopK KV 下标，以及这批下标上的一次稀疏归约。
描述符在 x86 原型里用 Python 数据结构和 JSON 表达，承载 TIGA 风格的 `relation + reducer` 语义。

## 字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `relation_id` | int | 关系编号，一批内唯一，从 0 开始 |
| `query_id` | int | 所属 query 的编号 |
| `topk_indices` | int32[TopK] | 选中的 KV 下标，严格升序、无重复，范围 `[0, kv_len)` |
| `kv_offsets` | int32[TopK] | 与 `topk_indices` 等长，`index × kv_stride_bytes` |
| `reducer` | object | 归约的代数声明，见下 |
| `tasks` | string[3] | 固定为 `["infer_shape", "tiling", "mem_plan"]`，顺序即依赖关系 |
| `device_delay_us` | float | 该关系在 Device 上的执行时长，单位微秒 |

`reducer` 的三个字段：

- `op`：`sum` 或 `max`
- `associative`：bool，归约是否可结合
- `commutative`：bool，归约是否可交换。为 `true` 时非相邻的 KV block 可以打进同一个 tile；为 `false` 时只能按连续 block 段切 tile。

模拟实验只在 `tiling` 中使用代数声明。真实执行入口还使用 `op` 选择算子、用 `associative` 决定能否拆分归约。

## 可执行契约（CPU KV / top-1 MoE）

逻辑关系声明输入行、操作和输出位置；物理计划将关系映射到执行组。执行器只接收已验证的计划及数据缓冲区，不读原始关系或路由。两端共享映射规则，不共享 ABI。旧模拟链及其计时不变。

| 约束 | Python `proto/execution/contract.py` | C++ `cpp/qwen_host_orch/relation_plan.hpp` |
|---|---|---|
| 逻辑关系 | `relation_id` 选择 KV 行，按 `op` 归约到唯一 `query_id` | 按 request、chunk、expert 遍历非空关系分配 ID，每个 token 恰有一个专家 |
| 物理组 | 同一只读快照上的 gather 行、每个成员的逆索引及连续分块 | 同一专家的若干关系片段，按行上限拆批，保留输入行和回填行 |
| 覆盖 | 逆索引还原原始行序，分块无重叠或缺口；不可结合时不分块 | 每个 token 读取一次且回原位一次，专家内保持原始 token 顺序 |
| 输出 | 按 query ID 定位，不按完成顺序 | 按原 token ID 定位，不按专家顺序 |

共同映射样例：输入行 `0,1,2,3`，成员 0 读 `[1,3]`，成员 1 读 `[0,2]`。
KV 可共享一次 `[0,1,2,3]` 读取，分别求和得到 `4,2`（每行的值为行号）；
MoE 的路由 `[1,0,1,0]` 按专家打包成 `[1,3,0,2]`，恒等专家回填后必须恢复 `[0,1,2,3]`。
两者只共享行映射语义，MoE 不使用模拟的稀疏 KV 描述符，也不归约不同 token。

## 生成规则

`generator.generate(Q, topk, kv_len, seed)`：每条关系从 `[0, kv_len)` 无放回抽 `topk` 个下标并升序排序。
第 `i` 条关系只由 `seed` 和 `i` 决定，与 `Q` 无关，所以不同 `Q` 下的前缀关系完全相同。

默认参数：`topk=2048`，`kv_len=8192`，`kv_stride_bytes=384`（head_dim 192 × fp16）。

## 校验

`generator.validate(relations, topk, kv_len)` 返回错误列表，空列表表示通过。检查项：`relation_id` 唯一、
数组类型和长度、下标范围、严格升序、`reducer` 字段完整、`tasks` 顺序、`device_delay_us` 非负。

## JSON 格式

`generator.save_jsonl` / `load_jsonl` 每行写一条关系，字段与上表一致，数组用 JSON 数组表示。

## 迁移对照

| x86 原型 | 鲲鹏 + GE |
|---|---|
| `topk_indices` / `kv_offsets` | Indexer 输出的 TopK 索引张量和偏移 |
| `reducer` | TIGA 的 reducer 声明 |
| `tasks` | GE Host Kernel：InferShape / Tiling / AllocMem |
| `device_delay_us` | 真实 NPU 执行时间 |
