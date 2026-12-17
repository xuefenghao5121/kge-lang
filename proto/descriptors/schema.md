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

`reducer` 只是代数声明，用来标记同一关系内归约的并发安全性，原型里它只影响 `tiling` 的切块结果。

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
