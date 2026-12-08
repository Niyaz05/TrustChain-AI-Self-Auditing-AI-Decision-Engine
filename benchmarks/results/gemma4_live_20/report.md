# TrustChain AI Benchmark Report (`gemma4_live_20`)

> **Mode**: `Live gemma4`

- **Run Mode Chip**: `Live gemma4`
- **Model**: `gemma4`
- **Dry Run (Mock LLM)**: `False`
- **Scenarios Evaluated**: `20` (split=`all`, seed=`42`)
- **Timestamp (UTC)**: `2026-12-08T10:30:03.889305+00:00`
- **Selected Scenario IDs (20)**: `LON_04, MED_07, EXP_02, HRL_06, RFD_09, ACC_10, VND_09, LON_08, MED_05, EXP_10, HRL_03, RFD_01, ACC_09, VND_06, LON_01, MED_03, EXP_07, HRL_10, RFD_03, ACC_01`

## Ablation Summary

> Every row reports its exact scenario count `N`. `D on the same scenarios as E` restricts `D` strictly to the scenario IDs shared with `E` for an apples-to-apples comparison.

| Variant | N | Accuracy (95% CI) | Macro-F1 | Loan Arith. Acc | Rule Verif. | Conflict F1 (95% CI) | Halluc. Before | Prov. Integrity | ECE (95% CI) | Brier | AUROC | Mean Lat (s) | Tokens In/Out |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| **A** | 20 | 0.8500 [0.650, 1.000] | 0.7444 | 1.0000 | N/A | 0.0000 [0.000, 0.000] | 0.0000 | 0.1000 | 0.1290 [0.007, 0.281] | 0.1248 | 0.6078 | 19.01 | 307 / 602 |
| **B** | 20 | 0.8500 [0.650, 1.000] | 0.6190 | 0.6667 | N/A | 0.8235 [0.571, 1.000] | 0.0000 | 0.9000 | 0.1830 [0.062, 0.350] | 0.1484 | 0.2745 | 33.89 | 1542 / 528 |
| **C** | 20 | 0.8500 [0.650, 1.000] | 0.6190 | 0.6667 | N/A | 0.8235 [0.571, 1.000] | 0.0000 | 1.0000 | 0.1830 [0.062, 0.350] | 0.1484 | 0.2745 | 0.00 | 1542 / 528 |
| **D** | 20 | 0.8500 [0.650, 1.000] | 0.6190 | 0.6667 | N/A | 0.8235 [0.571, 1.000] | 0.0000 | 1.0000 | 0.3335 [0.203, 0.475] | 0.2175 | 0.1765 | 0.00 | 1542 / 528 |
| **D on the same scenarios as E** | 10 | 0.8000 [0.500, 1.000] | 0.6000 | 0.0000 | N/A | 0.8000 [0.000, 1.000] | 0.0000 | 1.0000 | 0.2990 [0.114, 0.530] | 0.2209 | 0.3750 | 0.00 | 1519 / 450 |
| **E** | 10 | 0.8000 [0.500, 1.000] | 0.6000 | 0.0000 | N/A | 1.0000 [0.000, 1.000] | 0.0000 | 1.0000 | 0.0666 [0.000, 0.300] | 0.1556 | 0.6250 | 32.89 | 1524 / 452 |
| **F** | 20 | 0.9000 [0.750, 1.000] | 0.8000 | 1.0000 | 0.8333 | 0.8235 [0.571, 1.000] | 0.0000 | 1.0000 | 0.3160 [0.194, 0.444] | 0.1941 | 0.0556 | 18.33 | 1953 / 564 |

## Learning & Post-Hoc Calibration (Eval Split)

- **Eval Count (N)**: `10` (Train N = `10`)
- **Before Calibration**: ECE = `0.299`, Brier = `0.2209`
- **After Calibration + Feedback**: ECE = `0.0666`, Brier = `0.1556`

## Error Attribution Comparison

- **Evaluated Misleading-Evidence Cases (N)**: `10`
- **LLM-Only** (`N=10`): Top-1 = `0.6`, Top-2 = `0.6`, Mean Tokens = `1618.9`
- **Graph-Based** (`N=10`): Top-1 = `0.6`, Top-2 = `0.6`, Mean Tokens = `0.0`

## Cross-Decision Lineage Benchmark

- **Target Source**: `lending_policy_v1.txt`
- **Graph Index (`impact_of_source`)**: hits=`2`, LLM calls=`0`, tokens=`0`, latency=`0.001566s`
- **LLM Scan Baseline**: hits=`1`, scanned=`5`, LLM calls=`5`, tokens=`2419`, latency=`22.0303s`

## Lineage Scaling (Before vs. After Graph)

| Audit Records | Graph Calls / Tokens | Graph Recall | LLM Baseline Calls | LLM Baseline Tokens | LLM Baseline Recall |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10 | 0 / 0 | 1.0000 | 10 | 4594 | 1.0000 |
| 25 | 0 / 0 | 1.0000 | 25 | 11821 | 1.0000 |

## What Did Not Improve (Honest Assessment)

- **Decision Accuracy (C -> D, N=20 shared)**: difference within noise (0.8500 [0.650, 1.000] -> 0.8500 [0.650, 1.000]).
- **ECE (C -> D, N=20 shared)**: difference within noise (0.1830 [0.062, 0.350] -> 0.3335 [0.203, 0.475]).
- **Latency (s) (C -> D, N=20 shared)**: did not improve (0.0003 -> 0.0006).
- **Decision Accuracy (D -> E, N=10 shared)**: difference within noise (0.8000 [0.500, 1.000] -> 0.8000 [0.500, 1.000]).
- **Tokens In (efficiency) (A -> D, N=20 shared)**: did not improve (307.2500 -> 1542.0500).

## Generated Plots

### Reliability Diagram
![reliability_diagram](plots/reliability_diagram.png)

### Accuracy Conflict Ci
![accuracy_conflict_ci](plots/accuracy_conflict_ci.png)

### Hallucination Before After
![hallucination_before_after](plots/hallucination_before_after.png)

### Confusion Matrix
![confusion_matrix](plots/confusion_matrix.png)

### Learning Curve
![learning_curve](plots/learning_curve.png)

### Attribution Comparison
![attribution_comparison](plots/attribution_comparison.png)

### Resource Breakdown
![resource_breakdown](plots/resource_breakdown.png)

### Per Type Heatmap
![per_type_heatmap](plots/per_type_heatmap.png)

### Loan A Vs F
![loan_a_vs_f](plots/loan_a_vs_f.png)

### Audit Bytes Comparison
![audit_bytes_comparison](plots/audit_bytes_comparison.png)

### Lineage Scaling
![lineage_scaling](plots/lineage_scaling.png)

