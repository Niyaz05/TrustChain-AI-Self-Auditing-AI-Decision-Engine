# TrustChain AI Benchmark Report (`dry_run`)

- **Model**: `gemma4`
- **Dry Run (Mock LLM)**: `True`
- **Scenarios Evaluated**: `60` (split=`all`, seed=`42`)
- **Timestamp (UTC)**: `2026-12-06T08:07:23.138928+00:00`

## Ablation Summary

| Variant | N | Accuracy (95% CI) | Macro-F1 | Conflict F1 (95% CI) | Halluc. Before | Prov. Integrity | ECE (95% CI) | Brier | AUROC | Mean Lat (s) | Tokens In/Out |
| --- | ---: | --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| **A** | 60 | 0.7000 [0.600, 0.817] | 0.6869 | 0.0000 [0.000, 0.000] | 0.0000 | 0.0000 | 0.1500 [0.050, 0.267] | 0.2325 | 0.5000 | 0.00 | 216 / 10 |
| **B** | 60 | 0.8833 [0.800, 0.950] | 0.9007 | 0.8837 [0.760, 0.973] | 0.1333 | 0.6167 | 0.1027 [0.068, 0.182] | 0.1009 | 0.6860 | 0.00 | 1223 / 238 |
| **C** | 60 | 0.8833 [0.800, 0.950] | 0.9007 | 0.8837 [0.760, 0.973] | 0.1333 | 1.0000 | 0.1027 [0.068, 0.182] | 0.1009 | 0.6860 | 0.00 | 1223 / 238 |
| **D** | 60 | 0.8833 [0.800, 0.950] | 0.9007 | 1.0000 [1.000, 1.000] | 0.1333 | 1.0000 | 0.1873 [0.116, 0.261] | 0.1206 | 0.6213 | 0.00 | 1223 / 238 |
| **E** | 30 | 0.8667 [0.733, 0.967] | 0.8857 | 1.0000 [1.000, 1.000] | 0.2000 | 1.0000 | 0.0741 [0.021, 0.207] | 0.1146 | 0.6538 | 0.00 | 1221 / 239 |

## Learning & Post-Hoc Calibration (Eval Split)

- **Before Calibration**: ECE = `0.204`, Brier = `0.1306`
- **After Calibration + Feedback**: ECE = `0.0741`, Brier = `0.1146`

## Error Attribution Comparison

- **Evaluated Misleading-Evidence Cases**: `30`
- **LLM-Only**: Top-1 = `1.0`, Top-2 = `1.0`, Mean Tokens = `417.5`
- **Graph-Based**: Top-1 = `0.8`, Top-2 = `1.0`, Mean Tokens = `0.0`

## Cross-Decision Lineage Benchmark

- **Target Source**: `expense_policy_v1`
- **Graph Index (`impact_of_source`)**: hits=`2`, LLM calls=`0`, tokens=`0`, latency=`0.00174s`
- **LLM Scan Baseline**: hits=`2`, scanned=`60`, LLM calls=`60`, tokens=`12719`, latency=`0.0084s`

## What Did Not Improve (Honest Assessment)

- **Decision Accuracy (C -> D)**: did not improve (0.8833 -> 0.8833).
- **ECE (C -> D)**: did not improve (0.1027 -> 0.1873).
- **Latency (s) (C -> D)**: did not improve (0.0004 -> 0.0004).
- **Decision Accuracy (D -> E)**: did not improve (0.8833 -> 0.8667).
- **Tokens In (efficiency) (A -> D)**: did not improve (215.5500 -> 1222.5500).
- **Latency (s) (A -> D)**: did not improve (0.0003 -> 0.0004).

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

