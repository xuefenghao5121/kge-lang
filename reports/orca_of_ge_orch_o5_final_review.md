# OF-GE-Orch O5 独立终审报告

## 1. Verdict

**PASS**（O5-F1 定向复核后由 PASS_WITH_FOLLOWUPS 修正为 PASS）

无 blocker、无 major、无未关闭的 deliverable minor defect。O5 初审记录的 MNR-01 经 O5-F1 独立复核确认为审查引用错误（见 §4/§10），不是交付物缺陷；MNR-02 保留为非阻断的后续 schema/ergonomics 建议，不计为当前交付缺陷。O4-F1/O4-F2 文档修正已落盘并通过本轮独立复核；受保护文件未变；T5 证据未被触碰；本轮未修改实现/证据/O4 文档。

## 2. Check table

| Check | Result | Evidence/command/log | Notes |
|---|---|---|---|
| O5-01 worktree/scope/protected/no commit-push | PASS | `git rev-parse --abbrev-ref HEAD`=`xuefenghao5121/of-ge-2x2`; `git rev-parse HEAD`=`a4d78aee9d646b091ff0edc8c923fea952c441a8`; `git status --short`（见 §8）；`sha256sum` 四个受保护文件与期望值一致（见 §8）；`git reflog -5 --oneline` 顶部仍为 `a4d78ae` | 任务变更均未提交；无新 commit；未 push。O4-F1 已完成（O4-fix1.md 存在，目标四文件已含修正文案）。 |
| O5-02 run completion/inventory/manifest | PASS | `/tmp/opencode/of-ge-orch/o5/o5_verify.py` + `/tmp/opencode/of-ge-orch/o5/o5_verify.json`（rc=0）；run `orch.exit`/`matrix.exit` bytes=`30 0a`；smoke `orch.exit`=`30 0a` | full：`ok=true, 140/140, failed=0, timeout=0, label_gate_failed=0, ledger_gate_failed=0, failures=[]`；`json=140 logs=280 npz=840 index=140 plans=80 descriptors=80 ledgers=140 manifest=1708`；manifest 1708 行全部匹配（0 error）。smoke：`7/7`，`npz=42 index=7`。 |
| O5-03 differential NPZ / CPU-reference / validation | PASS | 同一 verifier JSON `npz_diff`；独立 NumPy 重算（见 §3） | 80 differential groups，480 对 NPZ 文件，3360 个数值数组，`global_max_abs_diff=0.0`，`errors=0`，`missing=0`；`all_passed/npz_ok/structure_ok=true`，`compared=6` 全部成立。CPU ref max_abs_err：pair `5.085021257400513e-07`，triangle `5.047768354415894e-07`，attention `5.066394805908203e-07`，evoformer_small `3.814697265625e-06`，global `3.814697265625e-06`；140/140 `validation_ok==1 && top_validation_ok==1`。 |
| O5-04 ledger aggregate/fingerprint/gate | PASS | 独立 ledger 聚合脚本输出（本轮 bash，见 §3）+ manifest hash 对照 | primitive `8520`，semantic `3905`，execution `420`，members(instances) `840`，graph_nodes `13200`，padding total `436080`；KGE padded+auto cells `40`，padding `290720`，每 cell `7268`；auto 20/20 选 `padded_batch`；80 plan / 80 descriptor 真实存在；140 ledger sha256 与 manifest 一致。字段映射见 §5。 |
| O5-05 attribution numbers / claim boundaries | PASS | `summary.json.attribution` 独立读取 + 报告/docmd 文本核对（见 §6） | 固定顺序 7×4×5=140；auto 20/20 padded_batch；60 paired series 全 `round_medians,n=5,n_samples=5,low_confidence=true`；策略收益/平价/regret/host extra 数值与 raw 一致；disjoint_top_level_v2/不加总/caveat/CostModel borrowed/无 cached_async 均有显式边界。 |
| O5-06 planner remote filesystem boundary after O4-F1 | PASS | `remote_tool.sh exec --no-sync --command ...`（只读）输出：planner `-rwxrwxr-x 383112`，sha256 `8e748479d18af0651dc7d62228bd519ff12861b5098557273e8944d278aadf3c`；remote `SNAPSHOT.txt` 显示 HEAD `a4d78ae` | NPU 主机二进制存在且哈希匹配；run preflight 记录 `exists=true, executable=true`；O4-F1 已将“本地不可见”表述为 CPU/NPU `/mnt/workspace` 非共享文件系统边界，不再列为 missing-artifact/O5 anomaly；仍保留“在执行机从源码编译 planner 到 /tmp”的复现要求。 |
| O5-07 reports/docmd/build/diff-check | PASS | O5: validate/build/diff-check rc=0（`/tmp/opencode/of-ge-orch/o5/validate.log`、`/tmp/opencode/of-ge-orch/o5/build.log`、`/tmp/opencode/of-ge-orch/o5/diff-check.log`）。O5-F1 复核：validate rc=0（`/tmp/opencode/of-ge-orch/o5-f1/validate.log`）、build rc=0 `Generated 50 pages in 2.7s`（`/tmp/opencode/of-ge-orch/o5-f1/build.log`）、diff-check rc=0（`/tmp/opencode/of-ge-orch/o5-f1/diff-check.log`） | 中英文报告/页面已注册、链接可静态解析、O4-F1/O4-F2 修正均在位。原 MNR-01 经 O5-F1 撤回（审查引用错误）；MNR-02 为非阻断后续建议。 |

## 3. Independent verifier methodology and exact artifacts

- 独立验证脚本（本轮新建，只读消费 run/smoke/worktree）：`/tmp/opencode/of-ge-orch/o5/o5_verify.py`
- 编译检查：`python -m py_compile /tmp/opencode/of-ge-orch/o5/o5_verify.py` => `COMPILED`
- 执行命令：
  - `python /tmp/opencode/of-ge-orch/o5/o5_verify.py --run /mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae --smoke /mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke7-20270101T0631Z-a4d78ae --worktree /home/developer/orca/workspaces/kge-lang/of-ge-2x2 --out /tmp/opencode/of-ge-orch/o5/o5_verify.json`
- rc/输出：`RC=0`，stdout=`{"ok": true, "out": "/tmp/opencode/of-ge-orch/o5/o5_verify.json", "manifest_error_count": 0, "npz_error_count": 0}`（`/tmp/opencode/of-ge-orch/o5/o5_verify.stdout`，`/tmp/opencode/of-ge-orch/o5/o5_verify.stderr` 为空）
- 该脚本覆盖：exit bytes、summary 关键字段、run/smoke 计数、1708 行 manifest 全量 sha256 重算、ledger/plan/descriptor 存在性与 hash 对照、T5 路径泄漏扫描、differential 结构骨架。
- 额外独立 NumPy/JSON 重算（本轮 bash python，未修改任何证据）：直接遍历 `summary.json.differentials[*].rows[*]` 对 480 对 NPZ 做逐数组比对（仅比较数值数组，非数值字段做 equality 检查）；独立聚合 CPU ref/validation/ledger totals/padding/auto 选择/plan_verified 状态；独立读取 `summary.json.attribution` 核对报告数字。
- 未执行：任何写入 authoritative run/T5 的命令、任何矩阵重跑、任何远端同步/rsync 默认同步。

## 4. Findings (blockers / major / minor)

### Blockers
- None.

### Major
- None.

### Minor (open deliverable defects)
- None.

### O5 初审记录（保留，不删除）

1. **MNR-01（已由 O5-F1 撤回：审查引用错误，非交付物缺陷）— 原文声称复现命令固定 `-I ../../src`。**
   - 原始记录：O5 初审写道四处 deliverable 含 `-I ../../src` 且会导致复现失败，并建议改 include/目录。
   - O5-F1 复核结论：该引用不成立。四个 deliverable 实际命令均为 `-Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s`（`reports/openfold_ge_orch_benefit.md:105`、`reports/en/openfold_ge_orch_benefit.md:105`、`website/docs/zh/scenarios/openfold-ge-orchestration.md:170`、`website/docs/en/scenarios/openfold-ge-orchestration.md:170`），仓库中无 `../../src`。按文档命令在 worktree 源码根目录执行，g++ rc=0，产物 sha256=`8e748479d18af0651dc7d62228bd519ff12861b5098557273e8944d278aadf3c`、size=383112，与权威 run 记录一致。O4-F2 已补充“从包含 `cpp/` 与 `scripts/` 的源码根目录执行；release 快照用 `$REL/src`，外层 `$REL` 不是源码根”这一有效澄清，且未改变已验证 include flags/数字/表格/结论。见 §10。

2. **MNR-02（非阻断后续 schema/ergonomics 建议，不计为当前交付缺陷）— `plan_verified` 顶层字段全为 null，但文档已解释验证真值位置。**
   - 证据：raw cell metrics `plan_verified=None` 为 140/140（独立统计）；同时 `plan_progressive_plan_verified` 为 KGE 80=1、direct 60=None；ledger `plan_identity.verified/progressive_plan_verified` 对 KGE 有值。报告已披露：`reports/openfold_ge_orch_benefit.md:405`（以及对应英文/页面语义）说明 direct 为 `not_applicable_direct_path`、KGE 扁平字段 `field_absent`，验证信息在 `plan.gate`/ledger `plan_identity`。
   - 影响：无证据错误、无主张越界；现有报告已披露权威验证位置。仅作为后续 schema 可读性改进建议保留。

## 5. Evidence integrity summary

- Full run：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-full-20270101T0632Z-a4d78ae`
  - exit：`orch.exit=0x30 0x0a`，`matrix.exit=0x30 0x0a`（`0\n`）
  - summary：`ok=true, expected_cells=140, passed_cells=140, failed_cells=0, timeout_cells=0, label_gate_failed_cells=0, ledger_gate_failed_cells=0, failures=[], gaps=12`
  - 计数：`json=140, logs=280, npz=840, index=140, plans=80, descriptors=80, ledgers=140, manifest_lines=1708`
  - manifest：1708/1708 sha256 匹配，error=0
  - NPZ differential：80 groups / 480 paired NPZ files / 3360 numeric arrays，global max abs diff `0.0`，阈值 `1e-5`，missing/shape/key/over_threshold 错误均 0；所有 group `passed/ok/npz_ok/structure_ok=true, compared=6`
  - CPU ref max_abs_err：pair `5.085021257400513e-07`，triangle `5.047768354415894e-07`，attention `5.066394805908203e-07`，evoformer_small `3.814697265625e-06`，global `3.814697265625e-06`（均 < 0.05 gate）
  - validation：140/140 `validation_ok=1` 且 `top_validation_ok=1`
  - ledger 聚合：`primitive_records=8520`（来自 `primitive_relations_summary.total`），`semantic_records=3905`（`semantic_groups_summary.total`），`execution_records=420`（execution_groups 数），`members/instances=840`（各 execution group instance_ids 总数），`graph_nodes=13200`（各 execution group graph.ge_nodes 总数），`padding_elements_total=436080`（各 execution group padding.padding_elements 总数）。KGE padded+auto 40 cells padding `290720`；每 cell `7268`。auto 20/20 选 `padded_batch`。80 plan + 80 descriptor 文件存在且 ledger plan_identity 指向可解析。
  - T5 泄漏检查：`planned_commands.json`/`console.log`/`summary.md`/`summary.json`/`environment.json`/`environment.txt` 均无 `t5-full-2c3032d-clean` 字符串；planned_commands 计数 140。
- Smoke7：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/orch-smoke7-20270101T0631Z-a4d78ae`，`orch.exit=0`，`7/7 pass`，`npz=42 index=7 json=7 ledgers=7 logs=14 plans=4 descriptors=4 manifest=93`。
- Remote planner（NPU 主机只读核验）：`/mnt/workspace/xuefenghao/of-ge-2x2-npu/releases/orch-20270101T062437Z-a4d78ae/openfold_kge_planner_cli` 存在，`383112` bytes，sha256 `8e748479d18af0651dc7d62228bd519ff12861b5098557273e8944d278aadf3c`；remote `SNAPSHOT.txt` source_head=`a4d78aee9d646b091ff0edc8c923fea952c441a8`。

## 6. Claim-boundary audit

可主张（证据支持）：
- 同策略 KGE lowered vs direct GE 数值/结构平价：480 对输出数组 max abs diff 0.0（<=1e-5），CPU ref 全模块通过 0.05 gate。
- 物理策略收益（grouped/padded）在 direct 与 KGE 路径都存在：grouped 中位数约 2.0003–2.0017，padded 中位数约 5.9427–6.0093（n=5, round medians, low_confidence）。报告/页面已明确“物理分组/批处理策略收益，不可归因于 KGE 编排”。
- KGE 当前净价值是 Host 侧 plan/lowering/descriptor/ledger 可审计性与 auto 决策落地；auto 20/20 选 padded_batch，与当轮最优一致；regret 中位数接近 0（范围含正负，低置信）。
- Host prepare 按 `disjoint_top_level_v2` 口径披露，KGE 有额外 host prepare 成本；`session_teardown` 单列。

不可主张（报告/页面已正确排除）：
- 不能声称 KGE 带来 steady-state 加速或端到端加速（同策略平价 ~1.0；host prepare 额外为正；未加速总 E2E）。
- 不能把 grouped/padded 的 2x/6x 物理收益归因给 KGE。
- 不能把 parity/regret 描述为统计显著或普适（明确 low_confidence, n=5）。
- 不能声称已实现/已验证 `kge_ge_cached_async`、cache reuse、overlap。
- 不能把 CostModel GE 选择质量表述为已在 GE 上独立标定（文档声明“按 ACLNN 标定，在 GE 上借用”）。
- 不能把 0.05 当作测量精度（仅 pass gate）。

O4-F1 后专项核查：四处 planner/文件系统文案已统一为“CPU/NPU `/mnt/workspace` 非共享 + 选择性 rsync + 仅拉取证据未拉取编译产物 + NPU 主机复核存在且 sha256 一致 + 不是 missing-artifact/O5 anomaly + 复现仍编译到 /tmp”；中文 executive grouped 范围已为 `2.0003–2.0017`，未再出现错误 `2.0003–2.0093`，且 `6.0093` padded 值保留在细表。

## 7. Build/docs verification

- Node：`v20.20.2`（`source ~/.nvm/nvm.sh && nvm use 20.20.2`）
- `npm run validate`：rc=`0`，log=`/tmp/opencode/of-ge-orch/o5/validate.log`（`All internal links and container source files are valid!`）
- `npm run build`：rc=`0`，log=`/tmp/opencode/of-ge-orch/o5/build.log`（`Generated 50 pages in 3.4s`）
- `git diff --check`：rc=`0`，log=`/tmp/opencode/of-ge-orch/o5/diff-check.log`（空）
- build 后 `git status --short` 未出现 tracked 源码被构建改写；仅剩任务既有未提交变更（见 §8）。
- 文档注册：`website/docmd.config.json:208` 与 `website/docs/zh/navigation.json:139` 均注册 `/scenarios/openfold-ge-orchestration/`；中英页面互链存在。

## 8. Protected-file / git-scope verification

- Branch/HEAD：`xuefenghao5121/of-ge-2x2` @ `a4d78aee9d646b091ff0edc8c923fea952c441a8`
- `git reflog -5 --oneline` 顶部：`a4d78ae HEAD@{0}: commit: docs(kge): record OF-GE-2x2 validation`（无任务新 commit）
- 受保护文件 sha256（实测 == 期望）：
  - `scripts/orca_workflow_status.py` `f6007384820c70fa9af1fb048014a27e6a52141b0e05bc6be6275b4c5a62dd94`
  - `scripts/test_orca_workflow_status.py` `2b4d126b5977c4fe2bc2be2dfaad539b603becdfa7b23eb503d3831ce8ebea32`
  - `reports/orca_of_ge_2x2_retrospective.md` `3fbff8986777715885d45750e8ce7257c0feabc5fdbbeb02eecc5b8dba28e9ef`
  - `docs/runbooks/orca-long-task.md` `e8c55a5100a1d52db35b70c490f1be8cc536f6ff33103ed40b103220d131cabd`
- `git status --short`（本轮复核时）：
  - Modified: `scripts/ge_openfold_adapter.py`, `scripts/ge_openfold_attention_adapter.py`, `scripts/ge_openfold_evoformer_small_adapter.py`, `scripts/ge_openfold_scenario_adapter.py`, `scripts/kge_ge_lowering.py`, `website/docmd.config.json`, `website/docs/en/benchmarks/methodology.md`, `website/docs/en/concepts.md`, `website/docs/en/internals/relation-planning.md`, `website/docs/en/reference/roadmap.md`, `website/docs/en/scenarios/ai4s-openfold.md`, `website/docs/en/scenarios/index.md`, `website/docs/zh/benchmarks/methodology.md`, `website/docs/zh/concepts.md`, `website/docs/zh/internals/relation-planning.md`, `website/docs/zh/navigation.json`, `website/docs/zh/reference/roadmap.md`, `website/docs/zh/scenarios/ai4s-openfold.md`, `website/docs/zh/scenarios/index.md`
  - Untracked: `docs/design/of_ge_orchestration_benefit.md`, `docs/runbooks/`, `reports/en/openfold_ge_orch_benefit.md`, `reports/openfold_ge_orch_benefit.md`, `reports/orca_of_ge_2x2_retrospective.md`, `reports/orca_of_ge_orch_o2_f1_remediation.md`, `reports/orca_of_ge_orch_o2_pre_npu_review.md`, `scripts/bench_ai4s_openfold_ge_orch.py`, `scripts/ge_openfold_timing.py`, `scripts/of_ge_orch_ledger.py`, `scripts/orca_workflow_status.py`, `scripts/test_of_ge_orch_ledger.py`, `scripts/test_openfold_ge_orch.py`, `scripts/test_orca_workflow_status.py`, `website/docs/en/scenarios/openfold-ge-orchestration.md`, `website/docs/zh/scenarios/openfold-ge-orchestration.md`
- T5 证据 `/mnt/workspace/xuefenghao/of-ge-2x2-npu/runs/t5-full-2c3032d-clean` 未被引用为输出；run 文件中无 T5 字符串命中。

## 9. Final closeout recommendation

**建议 closeout（PASS）。**

可直接关闭的理由：full/smoke 证据完整且 manifest 全匹配；differential 0.0/结构全通过；CPU ref 与 validation 全通过；ledger/plan/descriptor/hash 链一致；归因数字与 raw 一致；O4-F1/O4-F2 修正已落盘并经独立复核；文档化 planner 复现命令在 worktree 源码根目录可编译且产物 sha256 与权威 run 一致；build/validate/diff-check 全绿；受保护文件/T5/无提交无推送约束满足；无 KGE 伪加速/边界越界主张。

非阻断后续建议（不作为本轮缺陷）：MNR-02 可在未来 schema 演进中考虑镜像顶层 `plan_verified` 或更明确的弃用说明；当前报告已正确披露权威验证位于 `plan.gate`/ledger `plan_identity`。

## 10. O5-F1 targeted correction

- **原 MNR-01 引用错误（已撤回）**：O5 初审称四个 deliverable 含 `-I ../../src`，该说法不成立。独立 grep 复核四个文件仅含 `-Icpp/kge/core -Icpp/adapters -Icpp/adapters/ai4s`，无 `../../src`（`reports/openfold_ge_orch_benefit.md:105`，`reports/en/openfold_ge_orch_benefit.md:105`，`website/docs/zh/scenarios/openfold-ge-orchestration.md:170`，`website/docs/en/scenarios/openfold-ge-orchestration.md:170`）。
- **文档化 g++ 命令复现通过**：在 worktree 源码根目录 `/home/developer/orca/workspaces/kge-lang/of-ge-2x2` 按文档命令执行（仅将输出改为 `/tmp/opencode/of-ge-orch/o5-f1/planner`），`g++` rc=`0`，`sha256=8e748479d18af0651dc7d62228bd519ff12861b5098557273e8944d278aadf3c`，size=`383112` bytes，与协调者/权威 run 记录一致。日志：`/tmp/opencode/of-ge-orch/o5-f1/gpp.stdout`、`/tmp/opencode/of-ge-orch/o5-f1/gpp.stderr`。
- **O4-F2 源码根澄清有效且一致**：中英文报告与中英文页面均已补充“从包含 `cpp/` 与 `scripts/` 的源码根目录执行：当前 worktree 根目录，或远端发布快照 `$REL/src`；`$REL` 外层根包含 `SNAPSHOT.txt`、`src/`、已编译 planner，但不是 `cpp/...` 的源码根”。该澄清解决了 release 快照布局下的源码根歧义，且未改变已验证 include flags、数字、表格或结论。
- **远端 release 布局只读复核**：`/usr/local/bin/remote_tool.sh exec --no-sync` 确认 `$REL` 含 `openfold_kge_planner_cli`、`SNAPSHOT.txt`、`src/`；`$REL/src` 含 `cpp/` 与 `scripts/`（均为 YES）。这与 O4-F2 文案一致。
- **最终 docs/build 复核（Node v20.20.2）**：`npm run validate` rc=0（`/tmp/opencode/of-ge-orch/o5-f1/validate.log`）；`npm run build` rc=0，`Generated 50 pages in 2.7s`（`/tmp/opencode/of-ge-orch/o5-f1/build.log`）；`git diff --check` rc=0（`/tmp/opencode/of-ge-orch/o5-f1/diff-check.log`）。
- **MNR-02 处置**：保留为非阻断后续 schema/ergonomics 建议，不计为当前 deliverable 缺陷；报告已披露权威验证位于 `plan.gate`/ledger `plan_identity`。

**Final verdict: PASS. Blocker/Major/Minor(open)=0/0/0.**
