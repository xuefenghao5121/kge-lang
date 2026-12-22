---
title: "KV Runner"
description: "通过 ACLNN 内核与 prepared device binding 执行 shared/tiled/direct KV 计划。"
---

# KV Runner

`kge_kv_runner` 使用 `aclnnIndexSelect` 做稀疏 KV gather，并通过 `aclnnReduceSum` / `aclnnAmax` 完成归约。

## 基本用法

```bash
./cpp/qwen_host_orch/kge_kv_runner \
  --pattern identical \
  --strategy auto \
  --op sum \
  --relations 512 --topk 256 --kv-len 131072 --width 64 \
  --workers 8 --iters 3 --binding-mode prepared \
  --json-out /tmp/kv.json
```

| 参数 | 取值/默认 | 含义 |
|---|---|---|
| `--pattern` | `identical`（默认）、`disjoint` | 索引选择模式 |
| `--strategy` | `auto`（默认）、`shared`、`tiled`、`direct` | KV 计划策略 |
| `--op` | `sum`（默认）、`max` | 归约操作 |
| `--binding-mode` | `prepared`（默认）、`regular` | 设备预绑定 vs 每次重建绑定 |
| `--workers` | 整数，默认 1 | 规划 worker 数 |
| `--tile-relations` | 整数，默认 32 | tiled 策略每个 tile 的关系数 |
| `--relations` | 整数，默认 512 | 关系数量 |
| `--topk` | 整数，默认 256 | 每条关系读取的 KV 行数 |
| `--kv-len` | 整数，默认 131072 | 源 KV 行数 |
| `--width` | 整数，默认 64 | KV 特征宽度（float32） |
| `--iters` | 整数，默认 3 | 测量迭代次数 |
| `--seed` | 整数，默认 123 | 索引生成种子 |
| `--invalidate-binding-at N` | 整数 | 在第 N 次迭代强制 guard 失效 |
| `--json-out` | 路径 | 写出 JSON 结果 |

## 策略说明

- **`shared`**：读取组内关系所需 KV 行的并集，并将归约结果逆映射回每条关系输出，消除重复源行读取。
- **`tiled`**：将关系划分为 tile，在 tile 内应用 shared/direct，控制临时内存与读放大。
- **`direct`**：每条关系独立执行；当共享不安全或无收益时使用。
- **`auto`**：基于重叠度、reducer 结合/确定性、最小行阈值与内存预算选择策略。

通过 `kv_strategy_reason`、`shared_groups`、`tiled_groups`、`direct_groups` 以及 fallback 计数器查看选择依据。

## 设备预绑定（Prepared Binding）

在 `prepared` 模式下，runner 只分配并绑定一次 device KV/index/inverse/output tensor，后续由 `BindingGuard` 保护复用：

- guard key 覆盖 KV snapshot/version、数据指针与 bytes、shape、op、策略/计划指纹；
- 每次测量执行前先做 guard 校验；
- 失效（或 `--invalidate-binding-at N`）触发显式重建与重新绑定；
- 输出 `binding_checks`、`binding_hits`、`binding_invalidations`、`binding_binds`、`binding_rebuilds`、`binding_rebuild_ms`。

真机实测（`identical`，512 关系 × topk 256）：

| 策略 | 绑定模式 | `prepare_ms` | `binding_ms` | E2E ms | 校验 |
|---|---|---:|---:|---:|---|
| shared | prepared | 1.966 | 0 | 5.13 | 通过，checksum 稳定 |
| shared | regular | 0 | 0.329 | 5.47 | 同上 |
| tiled | prepared | 1.966 | 0 | **5.39** | 同上 |
| tiled | regular | 0 | 0.809 | 6.21 | 同上 |
| direct | prepared | 19.686 | 0 | **8.71** | 同上 |
| direct | regular | 0 | 13.327 | 22.47 | 同上 |
| disjoint direct | prepared | 19.527 | 0 | **8.70** | 512/512，checksum 稳定 |
| disjoint direct | regular | 0 | 13.187 | 22.10 | 同上 |
| shared + `--invalidate-binding-at 1` | prepared | 1.022 | 0.161 | 5.29 | checks=4, hits=3, inv=1, rebuild=1 |

预绑定将创建成本移入 `prepare_ms`，稳态循环不再重复重建 tensor；direct 策略因为每次调用需重建 512 组 tensor/buffer，收益最大。

## 输出字段

| 字段 | 含义 |
|---|---|
| `strategy`, `kv_strategy_reason` | 策略及选择原因 |
| `groups`, `shared_groups`, `tiled_groups`, `direct_groups` | 分组统计 |
| `read_rows`, `output_rows` | 实际 gather 行数 vs 逻辑输出行数 |
| `plan_ms`, `h2d_kv_ms` | Host 规划与 KV 上传时间 |
| `prepare_ms`, `binding_*` | 预绑定准备、guard 与重建统计 |
| `launch_ms`, `sync_wait_ms`, `d2h_ms`, `e2e_ms` | 设备执行分段（每次迭代） |
| `validation_ok`, `validation_total`, `max_abs_err`, `checksum`, `valid` | CPU 参考结果校验 |

## 边界与注意事项

- 计划执行期间 KV 输入视为只读；不要通过其他别名修改。
- `sum` 遵循平台累加语义；shared/tiled 不会重排非结合或非确定 reducer。
- `max` 使用 `aclnnAmax`；其他 reducer 仍是规划扩展方向。
- `--strategy auto` 不保证任意负载都加速；可先观察重叠度与预算触发原因，再显式选择 `shared` 或 `tiled`。
