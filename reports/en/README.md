# English Reports Index

- [consolidated_results.md](consolidated_results.md) — consolidated real-NPU results
- [planner_agg_validation.md](planner_agg_validation.md) — two-level planner + aggregate execution
- [moe_hetero_component_validation.md](moe_hetero_component_validation.md) — real MoE component
- [moe_long_sequence_1m_validation.md](moe_long_sequence_1m_validation.md) — 1M long-sequence MoE Host-isolated
- [async_overlap_validation.md](async_overlap_validation.md) — real Host-Device async overlap
- [multitower_async_validation.md](multitower_async_validation.md) — multi-tower async validation
- [constrained_beam_relation_validation.md](constrained_beam_relation_validation.md) — constrained beam + relation planner + async
- [ge_baseline_validation.md](ge_baseline_validation.md) — CANN GE graph baseline
- [final_supplement_validation.md](final_supplement_validation.md) — fair baseline, ablation, trace, async server pressure
- [relation_execution_npu_validation.md](relation_execution_npu_validation.md) — online relation_exec/grouped_exec packing, execution and scatter validation
- [relation_decision_validation.md](relation_decision_validation.md) — relation-level decisions, relation_exec Host optimization and shared-weight validation
- [openfold_ge_2x2_validation.md](openfold_ge_2x2_validation.md) — strict OF-GE 2×2 matrix: 28/28 cells, zero manual/auto NPZ differentials, CANN 9.3.0

## Latest baseline, contract and OpenFold orchestration reports

- [openfold_ge_orch_benefit.md](openfold_ge_orch_benefit.md) — **OF-GE-Orch: OpenFold GE Orchestration Benefit Attribution Report (CANN 9.3.0 real device, 5 ABBA rounds)**: 140 cells, 80 differentials, 480 direct-vs-lowered NPZ pairs all at 0.0, steady parity, three-layer attribution and Host timing corrections (O1a).
- [before_after_user_baseline_validation.md](before_after_user_baseline_validation.md) — **Before/After KGE-LANG: Typical-User Baseline Validation (After Optimizations)**, measured 2026-12-22 on Ascend910_9362 / CANN 9.2.0 / PyTorch·torch_npu 2.7.1; the authoritative source for the home and benchmarks before/after tables.
- [backend_contract_validation.md](backend_contract_validation.md) — **Backend Contract, GE Adapter, Artifact Cache, and Plan Schedule Validation**, measured 2026-12-22 on Ascend910_9362 / CANN 9.2.0; Host-submit microbenchmarks, aligned steady E2E and the GE adapter evidence (Sections 21/24/25).
- [full_regression_report.md](full_regression_report.md) — **Full Regression Report (Latest Commit)**, measured 2026-12-22 on Ascend910_9362 / CANN 9.2.0 via `scripts/bench_before_after_npu.py --scenario ...`.

The Chinese originals and additional Orca review records are indexed in the [Chinese report index](../README.md) (`reports/README.md`); the OF-GE-Orch O5 final review is Chinese-only: [`../orca_of_ge_orch_o5_final_review.md`](../orca_of_ge_orch_o5_final_review.md).
