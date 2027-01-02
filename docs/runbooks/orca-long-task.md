# Orca 长任务编排与收尾 Runbook

本规范来自 OF-GE-2x2 的真实复盘：[../../reports/orca_of_ge_2x2_retrospective.md](../../reports/orca_of_ge_2x2_retrospective.md)。目标是让跨小时/跨天、涉及 Orca worker、本地 headless agent、远端 NPU 和正式证据的任务保持可审计、可恢复、可清理。

## 1. 适用范围

适用于以下组合：

- 使用 `orca-ide orchestration run-create/task-create/worker-start` 派发一个以上实现、审查或返工任务；
- 任务跨越多个 agent、worktree、终端或天数；
- 有 watcher、headless opencode/cursor、远端设备或外部证据目录参与；
- 最终结果需要写入正式报告、git 提交或 NPU 证据根。

简单的一次性只读问答或单个本地修改不需要完整 closeout 目录。

## 2. 核心原则

1. **Orca 是过程控制面之一，不是唯一事实源。** 最终事实由 git、测试、证据文件哈希、审查报告和清理 receipt 共同证明。
2. **一个正式目标使用一个独立 Run。** 不要把正式 DAG 复用到 objective 为“冒烟测试”的 Run；若历史上已经复用，必须在报告和 task result 中明确说明。
3. **先冒烟，再派正式任务。** 新 agent、新 worktree、新认证方式或跨天恢复前，先运行只读 smoke。
4. **默认只读和 dry-run。** 清理、关闭终端、task 状态改写、真机执行都必须有显式授权和审计记录。
5. **证据不可覆盖。** accepted evidence 目录只读使用；复现/重跑写入新的唯一目录。
6. **谁启动谁回收。** worker、外部终端、watcher、headless 子进程和临时锁都要有最终清理人与验证命令。
7. **不要伪造 Orca 成功。** Orca worker 失败但由其他通道完成审查时，Orca task 可以保持 `failed`，同时在 result 中诚实记录替代通道结果。

## 3. 启动前检查

### 3.1 固定运行上下文

在任务书或 run-state 中记录：

- Orca CLI 路径与版本，例如 `/home/developer/.local/bin/orca-ide --version`；
- `run_id`、coordinator terminal handle（`--from`）、opencode session id；
- 主 worktree、分支、基线 commit；
- 远端设备入口、CANN 路径、fixture 路径；
- 证据根、closeout 目录、审计日志路径；
- 用户授权边界：是否允许 commit、push、关闭终端、kill 进程、写远端目录。

Run state 建议放在持久但非 git 交付目录，例如：

```text
/mnt/workspace/<user>/<task>-runs/<run-id>/run-state.json
```

不要把 API key、token、cookie 或完整认证文件写入 run-state、报告、备份或 git。

### 3.2 Agent 与认证预检

派发 cursor/dsh/zcode 等 worker 前：

```bash
/home/developer/.local/bin/orca-ide orchestration worker-start \
  --environment local \
  --run <smoke-run-id> \
  --from <coordinator-terminal> \
  --task <read-only-smoke-task-id> \
  --agent <agent-id> \
  --json
```

Smoke 任务只允许 `pwd`、`git branch --show-current` 等只读命令，并要求固定成功标记。

对于 Cursor：

- 交互式登录状态与 `cursor-agent --api-key-file <path>` 可能是两套认证来源；
- Orca 托管 worker 报 `notSignedIn` 时，不要反复新建同类 dispatch；
- 可在用户授权后使用已验证的 API key 走裸 headless 通道，但必须在 Orca task/报告中说明这是替代通道；
- 禁止打印 key 内容，只记录 key 文件路径和认证方式。

### 3.3 本地与远端环境预检

任务开始时确认：

- `git status --short` 与基线 commit；
- CANN `set_env.sh` 路径、`python3`、`ge`/`acl` 是否可 import；
- 本机是否有 `/dev/davinci*`；没有时明确所有真机命令走远端；
- `/usr/local/bin/remote_tool.sh` 是否存在；只读远端命令使用 `--no-sync`；
- 文档任务需要的 node/npm/docmd 或文档 MCP 是否可用；
- 证据父目录和磁盘空间；
- 是否已有同名 matrix driver、watcher 或 headless session 在运行。

## 4. Run、Task 与 Dispatch 管理

### 4.1 命名与任务拆分

- Run objective 直接写正式目标，例如 “OF-GE-2x2 strict lowering and validation”，不要使用 “test” 或 “cursor 冒烟测试”。
- 每个任务书包含：目标、允许修改范围、必读文件、事实约束、Host 验收命令、真机验收标准、禁止事项、报告路径和 worker_done 格式。
- 实现任务和对抗审查任务分开；审查任务尽量只读。
- 返工任务引用原审查报告和最小修复清单，避免无边界重做。

### 4.2 恢复决策树

当 worker 未 ready、启动失败或停止上报时：

1. 先只读执行：
   - `orca-ide orchestration task-list --environment local --run <run-id> --json --full`
   - `orca-ide orchestration worker-list --environment local --run <run-id> --json --full`
   - `orca-ide orchestration worker-show --dispatch <dispatch-id> --json --full`
   - `orca-ide orchestration worker-read --dispatch <dispatch-id> --source auto`
   - 必要时 `orca-ide terminal show/read --terminal <handle> --screen --json`
2. 判断失败阶段：
   - `agent_readiness`：agent 未在超时内 ready，brief 可能未输入；
   - `dispatch_input/notSignedIn`：认证或输入投递失败；
   - `circuit_broken`：同一任务恢复链已熔断；
   - stale/external terminal：进程存在但 Orca liveness 不可验证。
3. 不要立即重复 `worker-start`。同一 Task 最多复用一次终端；若仍失败，应停止自动重试并上报。
4. 认证错误、熔断或连续两次 readiness 失败后，不再启动新的自动恢复循环；交由用户选择登录、API key、其他 reviewer 或接受 Host 证据。
5. 若使用替代通道完成审查，保留 Orca 失败 dispatch，并在最终 task result 中记录替代报告路径、哈希和结论。

## 5. Watcher 与自动续跑约束

### 5.1 不推荐的模式

以下临时模式只适合短时间、有人值守的 smoke，不适合跨天长任务：

- 轮询 inbox 后直接在共享 opencode session 中启动 `opencode run --auto`；
- 用 `seen_ids.txt` 同时充当通知去重和任务完成状态；
- 只有 heartbeat 文件但没有租约/fencing；
- headless 子进程没有进程组、idle timeout 或强制清理；
- watcher 自身没有 supervisor、最大生命周期和终态退出条件。

OF-GE-2x2 中出现过旧事件延迟 7.5 小时触发、五个事件因锁跳过、headless 输出完成但进程到 4 小时超时才被回收的问题。

### 5.2 推荐的 reconciler 模式

自动化应周期性执行幂等状态对账：

1. 拉取 Orca task/worker/dispatch；
2. 读取 git HEAD/status、测试/证据目录和 closeout receipt；
3. 计算当前阶段和最小动作；
4. 只有获得带 TTL 的单协调者租约后才启动变更动作；
5. `seen_ids` 只用于通知去重，不用于判断任务是否完成；
6. 每个动作写 audit JSONL，包含时间、命令 argv（密钥参数脱敏）、receipt/error；
7. headless 子进程使用独立进程组、idle timeout、hard timeout，并在超时时 SIGTERM 整个进程组后 SIGKILL；
8. 前台 coordinator 活跃时，watcher 只通知，不启动竞争 headless；
9. Run 到达终态或 closeout 完成后，watcher 自动退出并写最终日志。

在这些能力实现前，不要恢复 OF-GE-2x2 临时 watcher 的自动 headless 模式。

## 6. 真机 NPU 与证据规范

### 6.1 远端命令

- CPU Pod 无设备节点时，通过 `/usr/local/bin/remote_tool.sh exec` 执行。
- 只读检查加 `--no-sync`，避免本地/远端目录同步和 `rsync --delete` 影响证据。
- 长时间矩阵任务使用独立 release/src 目录和唯一输出目录。

### 6.2 单实例锁

真机 driver 启动前必须获得远端文件锁，模式如下：

```bash
OUT=/mnt/workspace/<user>/<task>-runs/<run-id>
mkdir -p "$OUT"
exec 9>"$OUT/matrix.lock"
if ! flock -n 9; then
  echo "LOCK_BUSY"
  echo 98 > "$OUT/matrix.exit"
  exit 0
fi
rm -f "$OUT/matrix.exit" "$OUT/summary.json"

source /home/developer/Ascend/cann-9.3.0/set_env.sh
python3 scripts/<matrix_driver>.py \
  --out-dir "$OUT" \
  --out-json "$OUT/summary.json"

echo $? > "$OUT/matrix.exit"
```

启动前还应检查：

- `npu-smi info` 中设备占用；
- 现存 `bench_*`、adapter 或 matrix driver 进程；
- 同一 `--out-dir` 是否已有运行中的锁；
- 是否误传了 accepted evidence 根作为 `--out-dir` 或 `--out-json`。

### 6.3 证据完整性

- accepted evidence 目录应包含 `summary.json`、`summary.md`、cell JSON、stdout/stderr、NPZ、环境信息、计划命令和 `matrix.exit`。
- 对 `summary.json`、`summary.md`、关键报告和 closeout bundle 计算 sha256，并在正式文档中引用。
- 污染或中止的运行移入 quarantine 目录，保留事故证据，不能与 accepted evidence 混表。
- 复现命令的新产物写入 `/tmp` 或新的 `-repro` 目录；不要覆盖正式证据。

## 7. Closeout 流程

任务完成或决定停止 Orca 自动通道后，执行以下步骤。

### 7.1 备份

建立持久 closeout 目录，例如：

```text
/mnt/workspace/<user>/<task>-runs/orca-closeout-<date>/
```

备份：

- `run-show`、`task-list --full`、`worker-list --full`、`gate-list`；
- 相关 dispatch 的 `worker-show`、`worker-read`；
- 外部终端 `terminal show/read --screen`；
- watcher 脚本、状态目录、日志、pid、seen ids、audit；
- 独立审查报告、任务书、headless runner；
- 清理前后 `ps`、git status/log；
- SHA256 清单和密钥扫描结果。

不要复制 `~/.config/cursor/cli-api-key`、SSH key、token 或浏览器认证目录。

### 7.2 使用状态工具只读检查

本仓库提供：

```bash
python3 scripts/orca_workflow_status.py status \
  --run <run-id> \
  --evidence-root <accepted-evidence-dir>

python3 scripts/orca_workflow_status.py reap \
  --run <run-id> \
  --task <failed-review-task-id>
```

`status` 聚合 Orca、本地进程、watcher、git 和证据计数；`reap` 默认只打印 dry-run 动作。

### 7.3 清理失败 dispatch 与外部终端

先 dry-run：

```bash
python3 scripts/orca_workflow_status.py reap \
  --run <run-id> \
  --task <task-id>
```

确认目标 dispatch 后执行：

```bash
python3 scripts/orca_workflow_status.py reap \
  --run <run-id> \
  --task <task-id> \
  --apply \
  --audit-log <closeout-dir>/orca/reap-audit.jsonl
```

如果目标是外部复用终端，还需显式加：

```bash
--close-external-terminals
```

该参数会生成：

```bash
orca-ide orchestration worker-stop --environment local --dispatch <dispatch-id> --json
orca-ide terminal close --environment local --terminal <terminal-handle> --json
```

注意：

- `worker-stop` 对 `--terminal` 复用的外部终端只 fence dispatch，不一定关闭终端；
- `terminal close --terminal <handle>` 关闭单个 pane/session；需要关闭整个 tab 时先确认影响面，再考虑 `--tab`；
- 不要关闭 `orca-terminal-host` 或 `orcad` 自身；
- 第一版工具不直接 kill PID；若 Orca close 后仍有残留进程，先记录 `/proc/<pid>`、父进程链和命令行，再由用户授权按进程组终止。

### 7.4 验证清理

至少检查：

```bash
ps -p <cursor-pid>,<parent-shell-pid> -o pid=,ppid=,stat=,args=
orca-ide orchestration worker-list --environment local --run <run-id> --json --full
orca-ide terminal show --environment local --terminal <terminal-handle> --json
```

期望：

- 目标 PID 不存在；
- 相关 dispatch 的 `terminalState=released`；
- 终端 `connected=false`、`writable=false`，或 terminal show 返回不存在；
- 没有遗留 watcher/headless session；
- `git status --short` 只显示预期交付变更。

### 7.5 诚实回写 task

若 Orca task 未由 worker 成功上报，但替代通道完成了工作：

```bash
orca-ide orchestration task-update \
  --environment local \
  --run <run-id> \
  --from <coordinator-terminal> \
  --id <task-id> \
  --status failed \
  --result "<失败链、替代审查、报告哈希、证据哈希、清理 receipt、closeout 路径>" \
  --json
```

不要把状态改成 `completed`，除非对应 Orca worker 确实按协议上报 `worker_done` 且结果已核验。`task-update` 前先在 closeout 备份中保存完整 task-list，因为 `--result` 会写入新的结果文本。

### 7.6 文档与提交

正式复盘至少包含：

- Run/task/dispatch/terminal/process 的最终状态；
- 关键时间线；
- 有效实践、问题、根因；
- 实际清理命令 receipt；
- 证据和报告哈希；
- 未完成事项、授权边界和后续行动项。

提交前运行：

```bash
python3 -m py_compile scripts/orca_workflow_status.py scripts/test_orca_workflow_status.py
python3 scripts/test_orca_workflow_status.py
git diff --check
```

Markdown 文档应检查代码围栏、表格列数、相对链接和关键哈希。是否 `git add`、commit、push 必须等待用户明确授权；未经授权不要 push。

## 8. OF-GE-2x2 可直接引用的结案样例

- 复盘：[../../reports/orca_of_ge_2x2_retrospective.md](../../reports/orca_of_ge_2x2_retrospective.md)
- 业务验证报告：[../../reports/openfold_ge_2x2_validation.md](../../reports/openfold_ge_2x2_validation.md)
- Closeout 目录：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/orca-closeout-20261231/`
- 清理审计：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/orca-closeout-20261231/orca/reap-audit.jsonl`
- 回写 receipt：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/orca-closeout-20261231/orca/task-update-receipt.json`
- 状态工具：[../../scripts/orca_workflow_status.py](../../scripts/orca_workflow_status.py)
- 工具测试：[../../scripts/test_orca_workflow_status.py](../../scripts/test_orca_workflow_status.py)

## 9. 反模式清单

- 复用 smoke Run 承载正式任务且不记录语义偏差；
- Cursor readiness 失败后连续启动多个 dispatch，导致熔断和残留；
- 多个成功 worker 长期共享一个 stale 外部终端且不释放；
- watcher 用“事件已读”代替“状态已收敛”；
- 前台 coordinator 与自动 headless 共用同一 session/worktree 且无租约；
- 真机任务没有全局锁和唯一输出目录；
- 用复现命令覆盖 accepted evidence；
- Orca 失败后把 task 改成 completed 来制造闭环；
- 清理前不备份终端屏幕、worker transcript、日志和 receipt；
- 未经授权 commit、push、kill 进程或关闭整个 worktree 终端组。
