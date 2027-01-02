# 验证报告索引（中文）

本目录收录 KGE-LANG 真机与 Host 侧验证报告。英文报告索引见 [en/README.md](en/README.md)；面向文档站的整理版页面在 `website/docs/{zh,en}/`，已发布页面见 <https://xuefenghao5121.github.io/kge-lang/>。

报告中的真机数字均标注环境、日期与口径；引用时请连同口径一起引用，不要混合不同实验窗口（例如 Host submit 微基准、steady E2E、Host prepare 与 cold/H2D/D2H 不得相加）。

## OpenFold / GE 编排（最新）

- [openfold_ge_orch_benefit.md](openfold_ge_orch_benefit.md) — **OF-GE-Orch：OpenFold GE 编排收益归因报告（CANN 9.3.0 真机，5 轮 ABBA 配对）**：140 cells、80 differentials、480 对 direct↔lowered NPZ 差分 0.0、steady 平价、三层归因与 O1a 计时口径更正。英文：[en/openfold_ge_orch_benefit.md](en/openfold_ge_orch_benefit.md)。
- [openfold_ge_2x2_validation.md](openfold_ge_2x2_validation.md) — OF-GE-2x2 严格 OpenFold GE 2×2 矩阵：28/28 cells、手动/auto NPZ 差分全 0.0（CANN 9.3.0，commit `2c3032d`）。英文：[en/openfold_ge_2x2_validation.md](en/openfold_ge_2x2_validation.md)。
- [orca_of_ge_orch_o5_final_review.md](orca_of_ge_orch_o5_final_review.md) — **OF-GE-Orch O5 独立终审报告（仅中文）**：终审 PASS，O5-F1 后 open blocker/major/minor = 0/0/0。
- [orca_of_ge_orch_o2_pre_npu_review.md](orca_of_ge_orch_o2_pre_npu_review.md) — OF-GE-Orch O2 预 NPU 对抗审查报告（仅中文）。
- [orca_of_ge_orch_o2_f1_remediation.md](orca_of_ge_orch_o2_f1_remediation.md) — OF-GE-Orch O2-F1 修复报告（O2-B1 / O2-M1 / O2-M2 / O2-M3，仅中文）。
- [orca_of_ge_2x2_retrospective.md](orca_of_ge_2x2_retrospective.md) — OF-GE-2x2 Orca 工作流复盘与结案记录（仅中文）。

## 一般用户基线与全量回归

- [before_after_user_baseline_validation.md](before_after_user_baseline_validation.md) — **使用 KGE-LANG 前后：一般用户基线验证（优化后）**，2026-12-22，Ascend910_9362 / CANN 9.2.0 / PyTorch·torch_npu 2.7.1；首页与基准页前后对比表的权威来源。英文：[en/before_after_user_baseline_validation.md](en/before_after_user_baseline_validation.md)。
- [full_regression_report.md](full_regression_report.md) — 全量回归报告（最新提交），命令 `python3 scripts/bench_before_after_npu.py --scenario ...`。英文：[en/full_regression_report.md](en/full_regression_report.md)。
- [backend_contract_validation.md](backend_contract_validation.md) — Backend Contract、GE 适配、Artifact Cache 与计划调度验证，2026-12-22，Ascend910_9362 / CANN 9.2.0；Host submit 微基准、对齐口径 steady E2E 与 GE adapter 证据（§21/§24/§25）。英文：[en/backend_contract_validation.md](en/backend_contract_validation.md)。
- [consolidated_results.md](consolidated_results.md) — 关系中心编排验证结果汇总（真机 NPU）。英文：[en/consolidated_results.md](en/consolidated_results.md)。

## MoE / 多塔 / KV / Beam 组件验证

- [planner_agg_validation.md](planner_agg_validation.md) — 关系规划层 + 聚合执行层修正方案真机验证。
- [relation_execution_npu_validation.md](relation_execution_npu_validation.md) — 在线 MoE 打包、执行与回填的关系驱动执行真机验证。
- [relation_decision_validation.md](relation_decision_validation.md) — 关系级决策接入与 `relation_exec` Host 路径优化、共享权重验证。
- [moe_hetero_component_validation.md](moe_hetero_component_validation.md) — 真实异构推理组件对比：MoE 动态路由专家 MLP。
- [moe_long_sequence_1m_validation.md](moe_long_sequence_1m_validation.md) — 1M 长序列 MoE 组件 Host 规划验证。
- [multitower_async_validation.md](multitower_async_validation.md) — 多塔组件异步 Host-Device 重叠验证（1M 长序列）。
- [async_overlap_validation.md](async_overlap_validation.md) — 异步 Host-Device 重叠验证（1M 长序列 MoE，4 batch 流水）。
- [constrained_beam_relation_validation.md](constrained_beam_relation_validation.md) — 约束 Beam 接入关系规划层 + 异步流水真机验证。
- [final_supplement_validation.md](final_supplement_validation.md) — 公平基线 / 消融 / 真实异步服务压测三项补强验证。
- [ge_baseline_validation.md](ge_baseline_validation.md) — CANN GE 图引擎并行 Host 基线验证（静态图参考，不是一般用户前后基线）。

## 原始数据

- 一般用户前后对比原始 JSON：[`../data/before_after_user_baselines/`](../data/before_after_user_baselines/)（`results.json` 与各场景 `r_*.json`）。
- OF-GE-Orch 正式证据（140 cell JSON、ledger、NPZ、日志、manifest）位于仓库外只读证据盘，路径与 sha256 见 [openfold_ge_orch_benefit.md](openfold_ge_orch_benefit.md) 与文档站 OF-GE-Orch 场景页“证据身份与复现”一节；仓库内不复制证据盘。
