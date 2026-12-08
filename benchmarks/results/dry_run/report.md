# TrustChain AI Benchmark Report (`dry_run`)

> **Mode**: `Mock LLM (pipeline harness)`

- **Run Mode Chip**: `Mock LLM (pipeline harness)`
- **Model**: `gemma4`
- **Dry Run (Mock LLM)**: `True`
- **Scenarios Evaluated**: `70` (split=`all`, seed=`42`)
- **Timestamp (UTC)**: `2026-12-06T14:29:40.571385+00:00`

## Ablation Summary

> Every row reports its exact scenario count `N`. `D on the same scenarios as E` restricts `D` strictly to the scenario IDs shared with `E` for an apples-to-apples comparison.

| Variant | N | Accuracy (95% CI) | Macro-F1 | Loan Arith. Acc | Rule Verif. | Conflict F1 (95% CI) | Halluc. Before | Prov. Integrity | ECE (95% CI) | Brier | AUROC | Mean Lat (s) | Tokens In/Out |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| **A** | 70 | 0.6429 [0.529, 0.743] | 0.6267 | 0.3000 | N/A | 0.0000 [0.000, 0.000] | 0.0000 | 0.0000 | 0.2071 [0.093, 0.321] | 0.2725 | 0.5000 | 0.00 | 224 / 10 |
| **B** | 70 | 0.9000 [0.829, 0.957] | 0.9153 | 1.0000 | N/A | 0.8846 [0.775, 0.967] | 0.1429 | 0.6286 | 0.0860 [0.067, 0.158] | 0.0906 | 0.6825 | 0.00 | 1231 / 251 |
| **C** | 70 | 0.9000 [0.829, 0.957] | 0.9153 | 1.0000 | N/A | 0.8846 [0.775, 0.967] | 0.1429 | 1.0000 | 0.0860 [0.067, 0.158] | 0.0906 | 0.6825 | 0.00 | 1231 / 251 |
| **D** | 70 | 0.9000 [0.829, 0.957] | 0.9153 | 1.0000 | N/A | 0.9825 [0.935, 1.000] | 0.1429 | 1.0000 | 0.1897 [0.127, 0.247] | 0.1134 | 0.6190 | 0.00 | 1231 / 251 |
| **D on the same scenarios as E** | 35 | 0.8286 [0.686, 0.943] | 0.8503 | 1.0000 | N/A | 0.9655 [0.870, 1.000] | 0.2286 | 1.0000 | 0.1426 [0.091, 0.253] | 0.1396 | 0.6782 | 0.00 | 1230 / 253 |
| **E** | 35 | 0.8286 [0.686, 0.943] | 0.8503 | 1.0000 | N/A | 0.9655 [0.870, 1.000] | 0.2286 | 1.0000 | 0.1469 [0.026, 0.271] | 0.1691 | 0.3937 | 0.00 | 1231 / 253 |
| **F** | 70 | 0.9000 [0.829, 0.957] | 0.9153 | 1.0000 | 1.0000 | 1.0000 [1.000, 1.000] | 0.1429 | 1.0000 | 0.2019 [0.134, 0.258] | 0.1176 | 0.5930 | 0.00 | 1257 / 251 |

## Learning & Post-Hoc Calibration (Eval Split)

- **Eval Count (N)**: `35` (Train N = `35`)
- **Before Calibration**: ECE = `0.1426`, Brier = `0.1396`
- **After Calibration + Feedback**: ECE = `0.1469`, Brier = `0.1691`

## Error Attribution Comparison

- **Evaluated Misleading-Evidence Cases (N)**: `35`
- **LLM-Only** (`N=35`): Top-1 = `1.0`, Top-2 = `1.0`, Mean Tokens = `449.66`
- **Graph-Based** (`N=35`): Top-1 = `0.8`, Top-2 = `1.0`, Mean Tokens = `0.0`
- **Mock LLM Note**: `Mock LLM (pipeline harness)` (`dry_run=True`) directly returns the scenario's planted `misleading_evidence_id`; treat LLM-only attribution scores here as a harness verification rather than live LLM attribution accuracy.

## Cross-Decision Lineage Benchmark

- **Target Source**: `expense_policy_v1`
- **Graph Index (`impact_of_source`)**: hits=`2`, LLM calls=`0`, tokens=`0`, latency=`0.001224s`
- **LLM Scan Baseline**: hits=`2`, scanned=`70`, LLM calls=`70`, tokens=`16680`, latency=`0.0091s`

## Lineage Scaling (Before vs. After Graph)

| Audit Records | Graph Calls / Tokens | Graph Recall | LLM Baseline Calls | LLM Baseline Tokens | LLM Baseline Recall |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10 | 0 / 0 | 1.0000 | 10 | 2214 | 1.0000 |
| 25 | 0 / 0 | 1.0000 | 25 | 5596 | 1.0000 |
| 50 | 0 / 0 | 1.0000 | 50 | 11047 | 1.0000 |
| 100 | 0 / 0 | 1.0000 | 100 | 22888 | 1.0000 |

## What Did Not Improve (Honest Assessment)

- **Decision Accuracy (C -> D, N=70 shared)**: difference within noise (0.9000 [0.829, 0.957] -> 0.9000 [0.829, 0.957]).
- **ECE (C -> D, N=70 shared)**: difference within noise (0.0860 [0.067, 0.158] -> 0.1897 [0.127, 0.247]).
- **Latency (s) (C -> D, N=70 shared)**: did not improve (0.0002 -> 0.0002).
- **Decision Accuracy (D -> E, N=35 shared)**: difference within noise (0.8286 [0.686, 0.943] -> 0.8286 [0.686, 0.943]).
- **Conflict F1 (D -> E, N=35 shared)**: difference within noise (0.9655 [0.870, 1.000] -> 0.9655 [0.870, 1.000]).
- **ECE (D -> E, N=35 shared)**: difference within noise (0.1426 [0.091, 0.253] -> 0.1469 [0.026, 0.271]).
- **Decision Accuracy (D -> F, N=70 shared)**: difference within noise (0.9000 [0.829, 0.957] -> 0.9000 [0.829, 0.957]).
- **ECE (D -> F, N=70 shared)**: difference within noise (0.1897 [0.127, 0.247] -> 0.2019 [0.134, 0.258]).
- **Tokens In (efficiency) (A -> D, N=70 shared)**: did not improve (224.2000 -> 1231.2000).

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

