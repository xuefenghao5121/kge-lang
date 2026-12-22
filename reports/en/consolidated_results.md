# Consolidated Real-NPU Results

> Primary results now use the typical-user before/after protocol: see `reports/en/before_after_user_baseline_validation.md`. This file retains internal ablations and historical summaries.

Hardware: real NPU Ascend910_9362, CANN 9.2.0. Focus: Host-side orchestration (Host span = planning + launch);
homogeneous dense decode is marked as a batching fallback.

| # | Scenario / Component | Results |
|---:|---|---|
| 1 | Homogeneous dense decode | Two-level 286.9 tok/s vs C++ batching 283.4; equal B8 299.3 vs 310.7 → fallback batching |
| 2 | OneRec-1.7B e2e | Python batching B8 213.5, Python multiprocess W8 95.3; C++ batching B8 310.7; two-level var-len 286.9 tok/s |
| 3 | 15 dynamic scenarios | 14/15 win vs padded batching (1.04–4.28× stable) |
| 4 | 3 heterogeneous weight groups (48 relations) | packed 0.575 ms vs padded 3.133 ms (5.45×) |
| 5 | Real MoE (111 relations, real descriptors) | Host plan 2.502→0.382 ms (6.55×); Host span ~0.56 ms vs grouped/bucketed ~2.68/2.70 ms; GE async Host submit 0.430 ms |
| 6 | Real MoE 1M long sequence (2048 relations, Host-isolated) | Host span 8.08 ms vs grouped 93.94 ms (11.6×); device wait both 125.6 ms |
| 7 | Real MoE async pipeline (1M×4 batch, 8192 relations) | Host span 121.4 ms vs 1499.4/1509.3 ms (12.35×); e2e 528.6 vs 1625.1/1707.2 ms; 7.93M vs 2.58/2.46M tok/s |
| 8 | Multi-tower async pipeline (1M×4 batch, 6144 relations) | Host span 84.6 ms vs 1123.5/1122.7 ms (13.3×); e2e 526.7 vs 1250.5/1295.5 ms; 7.96M vs 3.35/3.24M tok/s |
| 9 | Constrained Beam (real OneRec SID Trie) | 256 branches, 4-batch async: Host span 53.6 ms vs 790.4 ms (14.7×); e2e 58.7 vs 794.5 ms; maxerr=0 |
| 10 | CANN GE graph baseline (MoE 111 relations) | async Host submit median 0.430 ms (static precompiled graph; graph load ~10.4 s) |

Boundaries: dense decode falls back to batching; constrained beam uses real tokenizer/SID Trie but the
C++ relation/async version uses real OneRec embedding/lm_head scoring; production customer trace is still pending.
