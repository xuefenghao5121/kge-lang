# OF-GE-2x2 Orca 工作流复盘与结案记录

- 关联业务报告：[openfold_ge_2x2_validation.md](openfold_ge_2x2_validation.md)
- 关联设计：[../docs/design/of_ge_2x2_lowering.md](../docs/design/of_ge_2x2_lowering.md)
- 可复用规范：[../docs/runbooks/orca-long-task.md](../docs/runbooks/orca-long-task.md)
- 状态：**业务交付 SHIP；Orca 控制面已备份、清理并诚实回写；本地文档/工具变更待审阅，未 push**
- Orca Run：`run_e32b25d861d5`
- 主 worktree：`/home/developer/orca/workspaces/kge-lang/of-ge-2x2`
- 分支：`xuefenghao5121/of-ge-2x2`
- T5 代码基线：`2c3032d763c8e37dba46c3368fde4cdebfcac11c`
- T6 文档提交：`a4d78aee9d646b091ff0edc8c923fea952c441a8`
- Closeout 备份：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/orca-closeout-20261231/`

## 1. 一句话结论

OF-GE-2x2 的工程交付、NPU 证据和独立审查是成功的；Orca 编排只完成了前半段的多 agent DAG 协同，后半段因 Cursor 认证/readiness、stale 外部终端、自研 watcher 的脆弱续跑和双协调者风险而改由 Orca 之外的 headless Cursor 与 opencode 子代理完成。

最终没有把 Orca 中的失败任务伪装成成功：`task_78724816a3b8` 仍为 `failed`，但其 result 已写入替代通道的 SHIP 结论、证据哈希、清理 receipt 和最终提交。

## 2. 最终事实状态

| 领域 | 最终状态 |
|---|---|
| 业务结果 | T5 严格 2×2 矩阵 **28/28 passed、failed_cells=0**；12 个 manual 差分组合与 4 个 auto 差分组合的 `max_abs_diff=0.0` |
| T5 独立审查 | Headless Cursor 会话 `f9b3fee7-3713-4dcb-822a-de6fefeb8657`：**SHIP**，blocker=0、major=0、minor=5、nit=5 |
| T6 文档 | 中英 website、README、中英文正式报告已提交 `a4d78ae`；工作区另有本次复盘/runbook/Orca 工具待审阅 |
| Orca tasks | 19 个任务：17 completed、2 failed；失败项包含早期 cursor 冒烟取消和 T5 Orca 复验 dispatch 链 |
| T5 Orca task | `task_78724816a3b8` 保持 `failed`，已回写完整结案说明 |
| T5 相关 dispatch | `ctx_e96a839f5161`、`ctx_7f958522900f`、`ctx_3241068760dc` 均为 `released` |
| 外部终端 | `term_5d1b403c-380d-4732-81ce-f27c7531a292` 已关闭，`exitCause=operator_close`，`ptyKilled=true` |
| 残留进程 | Cursor 进程 `263409` 与父 shell `263155` 已不存在；watcher PID `405133` 此前已停止；无 watcher/同 session headless 残留 |
| Closeout 审计 | Orca JSON、终端屏幕、watcher 日志、Cursor 报告、清理 receipt、回写 receipt、SHA256 清单和密钥扫描均在备份目录 |
| Git 远端 | **未 push、未 merge、未 rebase**；未删除 Orca worktree |

## 3. 实际工作流形态

这次任务并不是单一、自洽的 Orca DAG，而是五个控制面拼接：

1. **Orca Run/Task/Dispatch**：负责 zcode 架构设计、dsh/opencode 实现、cursor 对抗审查和 worker 消息。
2. **Orca 托管终端**：多个 cursor dispatch 复用外部终端 `term_5d1b403c-...`，后期出现 stale、`unverifiable` 和 readiness 失败。
3. **自研 watcher**：`/tmp/opencode/of_ge_orca_watcher.py` 每 20 秒轮询 Orca inbox，用 `seen_ids.txt` 去重，再通过 `opencode run --session ses_d3d8993... --auto` 把事件注入同一个 opencode session。
4. **远端 NPU 执行面**：CPU Pod 无 `/dev/davinci*`，通过 `/usr/local/bin/remote_tool.sh exec --no-sync` 进入远端环境；正式证据落在独立目录并使用 `flock`。
5. **Orca 之外的兜底通道**：使用有效 API key 的裸 `cursor-agent --api-key-file` 恢复审查会话；T6 由 opencode 子代理和 coordinator 完成。

因此，Orca 是过程状态源之一，但不是最终事实源。最终事实由 git 提交、NPU `summary.json`/`summary.md`、独立审查报告、closeout 备份和清理 receipt 共同构成。

## 4. 关键时间线

| 时间（+08:00） | 事件 |
|---|---|
| 2026-12-29 23:51 | `run_e32b25d861d5` 创建，objective 为“cursor 冒烟测试”，后来被复用为 OF-GE-2x2 正式 Run |
| 2026-12-30 12:06–12:09 | cursor、dsh、zcode 三条 smoke 链路验证；首个 cursor 冒烟任务 failed/cancelled |
| 2026-12-30 下午至晚间 | T0 设计、T1–T4 实现和多轮对抗审查；提交推进到 `5fad582` |
| 2026-12-30 15:03 | 外部终端中的 `cursor-agent` PID `263409` 启动，后来成为残留进程 |
| 2026-12-31 08:00:50 | watcher PID `405133` 启动，seed 14 条历史消息 |
| 2026-12-31 08:07–09:23 | R1-T3、T3-D/R1-F1、T5 代码提交：`b6eb7ce` 至 `2c3032d` |
| 2026-12-31 09:05 | T3-D Cursor SHIP 报告落盘；`coordinator.heartbeat` 最后更新 |
| 2026-12-31 15:46 | watcher 才处理 08:09 的旧 `msg_9efb70796c68`；随后 5 个积压事件因 headless 锁被跳过 |
| 2026-12-31 15:53–16:03 | 双实例污染运行被隔离；干净 T5 run 使用 `flock` 和唯一 `-clean` 目录完成 28/28 |
| 2026-12-31 16:15–16:27 | Orca Cursor T5 复验三次恢复失败：reused terminal not ready、stale terminal、新 structured worker `notSignedIn`/circuit broken |
| 2026-12-31 16:27–20:27 | 最后一个 watcher headless 续跑达到 4 小时硬超时 |
| 2026-12-31 22:55 | Orca 之外的 headless Cursor T5 报告完成，结论 SHIP |
| 2026-12-31 23:34 | T6 中英文档提交 `a4d78ae` |
| 2027-01-01 11:57–11:59 | 备份、reap、终端关闭、残留进程验证和 `task_78724816a3b8` 回写完成 |

## 5. 做对了什么

1. **先 smoke 再跑正式 DAG**：提前验证 cursor、dsh、zcode 链路，隔离了最基础的 agent/工作台问题。
2. **T0 任务书密度高**：明确真实文件行号、CANN/fixture 路径偏差、无 CMake/pytest、历史引用错误、验收命令和范围边界，减少 worker 跑偏。
3. **实现—对抗—返工—复验闭环真实运行**：T1/T2/T3/T4、R1、T3-D、T5 均有独立审查或定向复验，报告保留在 `/tmp/cursor-of-ge-*` 并复制到 closeout 目录。
4. **没有用同路径换名伪造 2×2**：严格区分 `ge_direct_baseline`（`progressive_plan_verified=0`）与 `kge_ge_lowered`（`progressive_plan_verified=1`）。
5. **证据纪律有效**：双实例污染被隔离到 quarantine；正式 run 使用独立目录、远端 `flock`、`matrix.exit`、固定 summary 哈希和 168 个 NPZ；文档引用 sha256 锚点。
6. **熔断后没有伪造 Orca 成功**：第三次 Cursor 恢复失败后停止自动重试，保留 Orca 错误，再由用户选择 API key headless fallback。
7. **提交和授权边界清晰**：T6 等待明确授权后才提交；只暂存预期路径，执行 diff check、Markdown/链接/哈希一致性和密钥扫描；没有 push。
8. **收尾可审计**：清理前先备份 Orca JSON、终端屏幕、watcher 状态和审查报告；清理动作由新工具记录 JSONL audit；task 回写保存 receipt。

## 6. 主要问题与根因

### P0：Orca 状态与真实交付脱节，且长期未对账

- Run objective 仍为“cursor 冒烟测试”；Orca CLI 1.4.326 的 orchestration 命令中没有 `run-update`，本次不直接修改 Orca 内部数据库。
- `task_78724816a3b8` 长期 failed，多个 dispatch/terminal 带 `failure`、`unverifiable`、`requiresAction=true`；与此同时，git、NPU 证据和替代审查已经完成。
- 根因是临时 smoke run 被复用为正式长任务 Run，且 fallback 通道完成后缺少强制的 closeout/reconcile 阶段。

### P0：Worker、终端和进程清理没有闭环

- `term_5d1b403c-...` 是 `retainedReason=external_terminal`，不会像 owned structured worker 一样自动回收。
- Cursor 进程 `263409` 从 2026-12-30 15:03 存活到 closeout；其 cwd 对当前用户的 `/proc` 读取返回 `PermissionError`，但父 shell `263155` 可确认属于 Orca terminal host 子树。
- `worker-stop` 对通过 `--terminal` 复用的外部终端只 fence dispatch；必须额外执行 `orca-ide terminal close --terminal ...`。该语义在故障恢复时容易遗漏。
- 多个成功历史 dispatch 复用同一终端，使一个 stale 交互会话承载多轮 cursor 任务，后期 Orca 无法判断 readiness。

### P0：自研 watcher 是脆弱的临时控制面

1. **at-most-once 事件处理不等于状态对账**：消息在处理前写入 `seen_ids.txt`；15:46:52 五个事件因 headless 锁被跳过后不会重放。恢复依赖 headless turn 主动运行 `task-list`/`worker-list` 做状态对账。
2. **陈旧事件可延迟触发**：08:09 的事件在 15:46 才启动处理；现有日志缺少线程、锁和阶段心跳，无法唯一归因于进程挂起、调度/IO 停顿或运行时阻塞。
3. **heartbeat 不是租约**：`coordinator.heartbeat` 只能粗略表示前台是否新鲜，不能防止前台 opencode 与 watcher headless 并发操作同一 session/worktree。
4. **headless 子进程可能“输出完成但不退出”**：最后一个续跑达到 4 小时硬超时；watcher 缺少进程组、idle timeout、SIGTERM→SIGKILL 和子进程树清理。
5. **watcher 自身无 supervisor 和终态退出**：连续运行约 15.5 小时，最后依赖人工 kill。

### P0/P1：存在双协调者和双 NPU 实例风险

- watcher 使用同一个 `ses_d3d8993...` session 自动启动 `opencode run --auto`，前台 coordinator 也在同一 worktree 工作；`flock` 只保护 watcher 自己启动的 headless 实例。
- 同一时间窗出现 NPU 双实例污染。没有证据证明 watcher 直接启动了污染实例，但控制面缺少全局租约/单实例锁，客观上允许两个协调者同时推进真机运行。
- 纠正措施是在远端 driver 命令中加入 `exec 9>"$OUT/matrix.lock"; flock -n 9` 和唯一 `-clean` 目录；该锁应成为 T5 类任务的启动前强制条件，而不是事故后补救。

### P1：Cursor/Orca 认证与 readiness 跨天失效

- 12-30 smoke 和 T3-D 阶段 cursor 链路曾成功；跨天后 retained 终端中的 `cursor-agent` 存活但不报告 ready，复用终端无效，新建 structured worker 又报 `notSignedIn`。
- 同一 API key 对裸 `cursor-agent --api-key-file` 有效，说明凭证和 agent 本体可用；问题集中在 Orca 托管终端的认证缓存、readiness 协议和 stale terminal 复用。
- 同一 Task 连续尝试三个 dispatch，并由 watcher escalation 再触发 headless 恢复，形成“自动恢复嵌套”，放大残留资源和状态混乱。

### P2：工具链预检、可观测性和资产归档不足

- `website/node_modules` 不存在，`npm run validate` 因 `docmd` 缺失未运行；官方 `doc_static_check` MCP 因 `CANNBOT_DOCAGENT_TOOL_PORT` 未设置不可用。
- Orca liveness 大量为 `unverifiable`、`stale`、`missing_status`；复盘需要交叉 Orca JSON、watcher 日志、`ps`、git、NPU 证据和 `/tmp` 报告。
- Run ID、Session ID、coordinator terminal、worktree 和证据路径最初硬编码在 `/tmp` 脚本中；本次新增的 `scripts/orca_workflow_status.py` 将只读状态聚合和清理计划工具化，但尚未替代完整 watcher/reconciler。

## 7. 本次实际善后动作

1. 创建持久 closeout 目录并备份：
   - `orca/run-show.json`、`task-list.json`、`worker-list.json`、`gate-list.json`
   - `terminal/term_5d1-show.json`、`term_5d1-read.json`、`term_5d1-screen.json`、`terminal/list.json`
   - watcher 脚本与 `/tmp/opencode/of-ge-watcher/`
   - `/tmp/cursor-of-ge-t5/`、`/tmp/cursor-of-ge-t3d/`
   - 清理前后进程快照、git 快照、工具副本和密钥扫描
2. 执行：
   - `worker-stop --dispatch ctx_7f958522900f`：`alreadySettled=true`，request `d8e53509-56ed-4f11-88fc-a1270f5c280e`
   - `worker-stop --dispatch ctx_e96a839f5161`：`alreadySettled=true`，request `ddfbd88a-1f55-4f40-8c5e-f20a6d9c8f7c`
   - `terminal close --terminal term_5d1b403c-...`：`ptyKilled=true`
3. 验证：
   - PID `263409`、`263155` 不存在；
   - `worker-list-after.json` 显示三个 T5 dispatch 均 `released`；
   - terminal show 为 `connected=false`、`writable=false`、`orphaned=true`、`exitCause.kind=operator_close`。
4. 回写 `task_78724816a3b8`：
   - 保持 `status=failed`；
   - result 长度 1839 字符，保存报告/证据哈希、替代通道说明、清理结果和备份路径；
   - receipt：`orca/task-update-receipt.json`；
   - Orca 返回 `{"ok":true,"result":{"taskId":"task_78724816a3b8","status":"failed"}}`。

## 8. 新增工具与验证

新增：

- [../scripts/orca_workflow_status.py](../scripts/orca_workflow_status.py)
- [../scripts/test_orca_workflow_status.py](../scripts/test_orca_workflow_status.py)

常用命令：

```bash
python3 scripts/orca_workflow_status.py status \
  --run run_e32b25d861d5 \
  --evidence-root /mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean

python3 scripts/orca_workflow_status.py reap \
  --run run_e32b25d861d5 \
  --task task_78724816a3b8

python3 scripts/orca_workflow_status.py reap \
  --run run_e32b25d861d5 \
  --task task_78724816a3b8 \
  --apply --close-external-terminals \
  --audit-log /mnt/workspace/xuefenghao/of-ge-2x2-npu/orca-closeout-20261231/orca/reap-audit.jsonl

python3 scripts/test_orca_workflow_status.py
```

工具默认只读；`reap` 默认 dry-run。真实变更必须显式 `--apply`，关闭外部终端还必须显式 `--close-external-terminals`。第一版不直接 kill PID，避免误杀 Orca daemon 或无关进程。

Host 单测结果：12/12 通过。

## 9. 后续行动项

### 流程类

1. 正式任务使用独立 Run 和准确 objective，不复用 smoke Run；若 CLI 不支持更新 objective，在任务书和 closeout 报告中明确“本 Run 复用自 smoke”。
2. 每个长任务维护持久 run-state：run id、coordinator handle、session id、worktree、证据根、closeout 目录、当前阶段和授权边界。
3. Cursor worker 派发前做 auth/readiness 预检；跨天或 stale terminal 后限制复用次数；认证失败即停止自动重试并交给用户选择登录、API key 或其他 reviewer。
4. watcher 类自动化应改为幂等 reconciler：seen 只做通知去重，状态由 task/worker/git/证据目录重新计算；前台活跃时只通知，不启动竞争 headless。
5. 自动续跑必须有租约/fencing、进程组、idle/hard timeout、子进程树清理、supervisor 和终态退出条件。

### 工程类

1. 所有真机 NPU 运行强制远端 `flock`、唯一 `--out-dir`、`matrix.exit`、启动前 `npu-smi`/现存 driver 进程检查和证据 sha256 清单。
2. 只读远端检查统一使用 `remote_tool.sh exec --no-sync`，避免 `rsync --delete` 影响证据。
3. 把 CANN/`ge`、remote_tool、设备节点、node/docmd、文档 MCP、Cursor auth、磁盘/inotify 检查固化到 `orca_workflow_status.py doctor` 或独立 preflight。
4. 若未来重启 watcher/reconciler，先实现单 coordinator 租约和进程组超时，不恢复本次临时脚本的自动 headless 模式。
5. 本次新增工具/文档审阅通过后，再由用户决定是否拆分为 `chore` 与 `docs` 两个本地 commit；未经明确授权不 push。

## 10. 未做事项与边界

- 没有 push、merge、rebase、amend，也没有删除 Orca worktree 或 main 检出。
- 没有运行 `npm ci`/`npm install`；website 的完整 docmd 校验仍待依赖可用时补跑。
- 没有直接修改 Orca 内部数据库或 Run objective。
- 没有把 `task_78724816a3b8` 改成 completed；Orca dispatch 本身确实失败，替代通道成功不等同于 Orca worker 成功。
- 没有把 `/home/developer/.config/cursor/cli-api-key` 复制进备份；备份只保存使用该文件路径的命令和审查产物，密钥扫描为 0 发现。
