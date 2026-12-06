# TrustChain AI — Student Study Guide

Welcome to the deep-dive study guide for **TrustChain AI**. Rather than treating an LLM like a magic oracle that returns an unverified answer, TrustChain wraps a local language model inside an engineering harness that enforces **traceability**, **conflict detection**, **schema validation**, **graph attribution & lineage**, **benchmark evaluation**, and **outcome-driven calibration**.

---

## 1. The Problem: Why Explainable & Auditable AI Matters

Imagine an AI system rejects a hospital patient's screening eligibility, denies a small-business loan, or approves a risky SaaS vendor contract. If the system only outputs `"Approved"` or `"Rejected"`, three serious failures follow:

1. **Black-Box Opacity**: Reviewers cannot tell *which* document or rule drove the outcome, or whether an outdated 2022 memo overrode a binding 2025 standard.
2. **Accountability Gaps**: Organizations need a machine-readable audit record capturing the evidence, conflicts, missing facts, token/latency cost, and reasoning steps that existed at decision time.
3. **Silent Overconfidence**: Small local LLMs routinely output `0.90+` confidence even when citing contradictory rules or hallucinating source IDs (`E99`).

**TrustChain AI** solves this by placing deterministic verification, graph compilation, and feedback-driven calibration around the model.

---

## 2. Retrieval vs. Auditing: Why TrustChain Is Not Plain RAG or a Chatbot

Students often confuse **RAG (Retrieval-Augmented Generation)** with **auditable decision engines**. They solve different layers of the problem:

| Dimension | Plain Chatbot | Standard RAG | TrustChain AI (Auditable Decision Engine) |
| --- | --- | --- | --- |
| **Input** | Free-form prompt | Query + top-k vector chunks | Query + structured context OR BM25-retrieved chunks |
| **Output** | Free-form prose | Prose + optional inline links | Pydantic-validated `DecisionOutput` (`decision_label`, `confidence`, `evidence`, `conflicts`, `missing_info`, `policy_constraints`) |
| **Provenance Enforcement** | None | Model can misquote chunk source/date | Post-LLM provenance overwrite from ground-truth context + drop hallucinated IDs |
| **Conflict Handling** | Often glosses over contradictions | Usually picks one chunk silently | Reports explicit `Conflict` pairs, runs deterministic backstop, caps confidence (`<= 0.65`) |
| **Learning Loop** | None | None | Updates `category` EMA, `Beta(alpha, beta)` source reliability, and 5-bin calibration map |
| **Cross-Decision Lineage** | None | None | Bipartite `source -> decision_ids` index (`impact_of_source`) in 0 LLM calls |

In TrustChain, **retrieval (`ingest/`) is strictly an optional front end** that supplies evidence chunks (`E1..Ek`). The auditing, graph, calibration, and learning layers are the product.

---

## 3. Key Concepts Glossary

| Concept | Meaning in TrustChain AI |
| --- | --- |
| **Provenance** | Knowing the exact origin (`source`, `timestamp`, `reliability`) of every evidence item. TrustChain overwrites LLM-returned metadata from the input context so the model cannot forge sources. |
| **Evidence** | Individual factual or policy statements (`E1`, `E2`, ...) provided directly or retrieved via BM25 (`filename#p<page>`). |
| **Reliability** | A `[0.0, 1.0]` trust score per source. Blended with learned `Beta(alpha, beta)` posterior mean once outcome feedback exists. |
| **Conflict** | Two evidence items making contradictory claims about the same rule (e.g., manual review required vs. auto-approval allowed). |
| **Confidence vs. Calibration** | *Confidence* is the stated certainty (`0.0–1.0`). *Calibration* means that across predictions with stated confidence `p`, observed accuracy is close to `p`. |
| **Missing Information** | Facts needed for a safe decision that are absent from the context (`missing_info`). |
| **Audit Trail** | An append-only JSONL record (`data/audit_log.jsonl`) capturing inputs, outputs, evidence, graph topology, usage, outcome, and dual error attribution. |
| **Evidence Graph** | A directed graph (`DiGraph`) linking Evidence $\rightarrow$ Reasoning Steps $\rightarrow$ `DECISION`, plus red dashed conflict edges. |
| **Error Attribution** | Post-mortem root-cause ranking when `outcome=False`, implemented via both **LLM-only** and **deterministic graph traversal**. |
| **Cross-Decision Lineage** | Bipartite index mapping each evidence `source` to every historical `decision_id` that relied on it (`audit/lineage.py`). |
| **Moving Average (EMA)** | Incremental update $\text{new} = 0.8 \cdot \text{old} + 0.2 \cdot \text{target}$ per `domain:decision_label` category. |
| **Beta Reliability** | Per-source conjugate Beta counts $(\alpha, \beta)$ updated by outcomes (`alpha += 1` when correct, `beta += 1` on blamed source when incorrect). |
| **Histogram Binning** | Post-hoc 5-bin calibration mapping stated confidence to empirical `calibration_split` accuracy (`data/calibration_map.json`). |
| **Hallucination** | When an LLM invents facts, citations, or evidence IDs (e.g., `"E99"`) not present in the context. |
| **Ablation Study** | Controlled experiment disabling/enabling safeguards step-by-step (Variants A $\rightarrow$ B $\rightarrow$ C $\rightarrow$ D $\rightarrow$ E) to measure what each layer actually contributes. |

---

## 4. BM25 Explained (How `ingest/retriever.py` Works Without Vector DBs)

When a user uploads `.txt`, `.md`, or text-based `.pdf` files (`ingest/loader.py`), `ingest/chunker.py` splits each page into overlapping ~150-word chunks (`source=<filename>#p<page>`, extracting `YYYY-MM-DD` from `Date:` / `Effective:` lines or text).

To retrieve the top-$k$ relevant chunks without an embedding model or vector DB, `ingest/retriever.py` implements **Okapi BM25** in pure Python:

$$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{\text{tf}(t, d) \cdot (k_1 + 1)}{\text{tf}(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

- **$\text{tf}(t, d)$**: Term frequency of query token $t$ in chunk $d$.
- **$\text{IDF}(t)$**: Inverse document frequency $\ln\left(1 + \frac{N - n(t) + 0.5}{n(t) + 0.5}\right)$ downweights ubiquitous words like `"the"` or `"policy"`.
- **Length normalization ($b = 0.75$)**: Prevents long chunks from unfairly dominating short, dense rule clauses.

### Two TrustChain Safeguards on Top of BM25
1. **Recency Tie-Break**: Equal BM25 scores sort newer `date` chunks ahead of older ones.
2. **Version-Family Preservation**: Standard top-$k$ retrieval can accidentally drop an older policy (`expense_policy_v1.txt`, 2022) if the newer version (`expense_policy_v2.txt`, 2025) matches a few extra keywords — hiding a real policy contradiction! TrustChain groups chunks by stripped family stem (`expense_policy`) and guarantees both the **oldest** and **newest** version chunks are retained in top-$k$ whenever the query touches that family.

---

## 5. Architecture Deep-Dive

```
  [Uploaded Docs (ingest/)] ---> BM25 + Family Preservation ---> [E1..Ek Context]
                                                                        |
  [Seeded / Benchmark Scenarios] ---------------------------------------+
                                                                        v
  engine/decision.py (run_decision_traced: Variants A / B / C / D / E)
     |-- A: Plain free-text regex
     |-- B: JSON-only (no provenance overwrite, no re-ask, no calibration)
     |-- C: B + Provenance overwrite + drop hallucinated IDs + Pydantic re-ask
     |-- D: C + Conflict backstop + 0.65 conflict cap + missing-info penalty
     +-- E: D + Category EMA + Beta source reliability + 5-bin calibration map
                                                                        |
         +--------------------------------------------------------------+
         |                                                              |
         v                                                              v
  engine/graph_builder.py                                       audit/audit.py
  (DiGraph -> viz/pyvis_render.py)                              (data/audit_log.jsonl)
         |                                                              |
         +-------------------> feedback/confidence_store.py <-----------+
                               (Category EMA + Beta(alpha,beta)
                                + LLM-only & Graph-based attribution)
                                        |
                                        v
                               audit/lineage.py
                               (impact_of_source in 0 LLM calls)
```

---

## 6. End-to-End Walkthrough: Scenario S2

1. **Input**: `S2` (`domain="vendor"`) asks if Vendor #889 (`$4,500`, SOC2 passed) can be auto-approved given `E1` (`policy_doc_v1`, 2022, manual verification) and `E2` (`policy_doc_v2`, 2025, auto-approval under `$5,000`).
2. **Prompting & LLM Call**: `engine/llm_client.py` calls Ollama (`chat_json_with_meta`), strips `<think>` or markdown fences, extracts JSON, and records `prompt_tokens`, `completion_tokens`, `latency_s`, `retries`, and `"estimated": False/True`.
3. **Provenance Overwrite (C+)**: `_reconcile_provenance` counts any unknown IDs (`hallucinated_ids_before_drop`), drops them, and overwrites `source`, `reliability`, and `timestamp` on `E1..E3` from the original context.
4. **Safety Nets (D+)**: `_apply_conflict_backstop` guarantees the `E1 <-> E2` conflict is present; `_calibrate_confidence` caps confidence at `0.65`, appends `"Confidence capped due to conflicting evidence"`, and subtracts `0.05` per `missing_info` item (down to `0.60`).
5. **Graph & Audit**: `build_graph()` creates blue ellipses (`E1`–`E3`, `borderWidth=3` on `E1`/`E2`), a red dashed bidirectional edge `E1 <-> E2`, gray reasoning boxes `R1..Rk`, and an amber `DECISION [APPROVE]` diamond (`0.4 <= 0.60 < 0.7`). `build_audit_record()` writes the JSONL line under a UUID4 `decision_id`.
6. **Feedback (`outcome=False`)**:
   - Category `vendor:APPROVE` updates `new = 0.8 * 0.7 + 0.2 * 0.0 = 0.56`.
   - Graph attribution walks backwards from `DECISION` and scores `E1` highest (`in_conflict` + `stale_vs_conflicting_source` + `low_reliability` + `cited_in_decision_step`).
   - LLM attribution runs once on the audit trail for comparison.
   - `source_reliability.json` increments `beta += 1` on the blamed source (`policy_doc_v1`).

---

## 7. Confidence & Learning Maths

### Stage-by-Stage Calibration
1. **Conflict Cap**: $c_1 = \min(c_{\text{llm}}, 0.65)$ if $|\text{conflicts}| \ge 1$, else $c_{\text{llm}}$.
2. **Missing-Info Penalty**: $c_2 = \max(0.05,\; c_1 - \min(0.15,\; 0.05 \times |\text{missing\_info}|))$.
3. **Category EMA Blend** (when `domain:label` exists in `confidence_db.json`):
   $$c_3 = 0.7 \cdot c_2 + 0.3 \cdot c_{\text{stored}}, \quad c_{\text{stored}}^{(t+1)} = 0.8 \cdot c_{\text{stored}}^{(t)} + 0.2 \cdot \mathbb{I}[\text{correct}]$$
4. **Post-Hoc 5-Bin Calibration** (Variant E): maps $c_3$ to the empirical accuracy of its 0.2-wide bin fitted on `calibration_split` (`data/calibration_map.json`).
5. **Beta Source Reliability**: For source $s$ with $(\alpha_s, \beta_s)$ initialized at $(2, 2)$ on first update:
   $$r_{\text{eff}}(s) = 0.6 \cdot r_{\text{declared}}(s) + 0.4 \cdot \frac{\alpha_s}{\alpha_s + \beta_s}$$

---

## 8. Evaluation Metrics Explained From Scratch (`benchmarks/metrics.py`)

TrustChain evaluates every variant across **9 metric families** in pure Python / NumPy:

1. **Accuracy vs. Macro-F1**:
   - *Accuracy* = fraction of scenarios where `pred_label == gold_label`. It can be misleading under class imbalance.
   - *Macro-F1* computes $F_1 = \frac{2 \cdot P \cdot R}{P + R}$ separately for `APPROVE`, `REJECT`, and `ESCALATE`, then averages them equally — exposing if a model ignores `ESCALATE`.
2. **Brier Score**:
   $$\text{Brier} = \frac{1}{N}\sum_{i=1}^N (c_i - y_i)^2 \quad (y_i \in \{0, 1\})$$
   Measures both accuracy and calibration together (0 is perfect; 0.25 is random guessing at `0.5`).
3. **Expected Calibration Error (ECE, 10 bins)**:
   Groups predictions into 10 confidence bins $B_1, \dots, B_{10}$ over $[0, 1]$ and measures the weighted gap between bin accuracy and bin confidence:
   $$\text{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{N} \left|\text{acc}(B_b) - \text{conf}(B_b)\right|$$
   A **Reliability Diagram** plots $(\text{conf}(B_b), \text{acc}(B_b))$ against the diagonal $y = x$; points below the diagonal mean overconfidence.
4. **AUROC of Confidence**:
   Probability that a randomly chosen *correct* decision has higher confidence than a randomly chosen *incorrect* decision (computed via Mann-Whitney $U$ rank statistic). `0.5` = random confidence ranking; `1.0` = perfect separation.
5. **Conflict Precision / Recall / F1**:
   Order-insensitive pair matching (`frozenset((Ea, Eb))`) across all scenarios.
6. **Missing-Info Recall & False-Alarm Rate**:
   Recall checks whether any expected keyword appears in `missing_info` when facts are missing; false-alarm rate checks how often `missing_info` is non-empty when nothing is actually missing.
7. **Hallucinated-ID Rate Before vs. Provenance Integrity After**:
   Counts fabricated IDs (`E99`) emitted by the LLM *before* `_reconcile_provenance` drops them, vs. the fraction of final outputs whose cited evidence matches input `source`, `reliability`, and `timestamp` 100%.
8. **Bootstrap 95% Confidence Intervals**:
   With $N = 60$ (or $N = 20$) scenarios, single point estimates are noisy. `bootstrap_ci` resamples $N$ indices with replacement $1000$ times (seeded) and takes the 2.5th and 97.5th percentiles to report honest uncertainty bands.

---

## 9. Ablation Study Design (Variants A $\rightarrow$ E)

An **ablation study** adds or removes one mechanism at a time while holding the prompt, model, and scenarios fixed:

| Variant | What Changes | What It Isolates |
| --- | --- | --- |
| **A (Plain)** | Free-text prompt + regex label/confidence parse | Baseline capability without JSON structure or safeguards |
| **B (JSON-only)** | Schema prompt + JSON parse, no overwrite or caps | Effect of structured prompting alone (exposes provenance drift) |
| **C (+Provenance)** | B + provenance overwrite + drop hallucinated IDs + Pydantic re-ask | Exact gain in provenance integrity and JSON validity |
| **D (Full)** | C + conflict backstop + 0.65 conflict cap + missing-info penalty | Effect of deterministic conflict detection & confidence caps |
| **E (Full+Feedback)** | D + learned category EMA + Beta source reliability + 5-bin calibration | Effect of experience-based calibration on held-out `eval_split` |

---

## 10. The Graph's Real Value: Attribution & Cross-Decision Lineage

Many prototypes draw a graph purely for eye candy. In TrustChain, the graph powers **two concrete algorithms**:

1. **Graph-Based Error Attribution (`attribute_error_graph`)**:
   Walks backwards from `DECISION` through reasoning nodes (`R*`) to cited evidence nodes (`E*`) and scores each suspect deterministically:
   $$\text{score}(e) = \mathbb{I}[\text{conflict}] + \mathbb{I}[\text{stale vs. conflict}] + (1 - r_e) + \mathbb{I}[\text{in final step}]$$
   This runs in **0 LLM tokens** (or cheap 1-sentence verbalization of only the top-2 suspects) and avoids sending the entire audit log back to the model.
2. **Cross-Decision Lineage (`audit/lineage.py`)**:
   Suppose we discover `policy_doc_v1` contained a legal flaw. `impact_of_source("policy_doc_v1")` queries the bipartite `source -> decision_ids` index in **0 LLM calls and <1 ms**, whereas a naive "no-graph" LLM baseline (`impact_of_source_llm_baseline`) must scan every audit record with an LLM call — costing $O(N)$ inference calls and thousands of tokens.

---

## 11. Resource Accounting

Local inference on laptops/workstations is constrained by latency, memory, and context length. TrustChain instruments every stage (`retrieval_s`, `prompt_build_s`, `llm_call_s`, `validation_s`, `graph_build_s`, `audit_write_s`), reads `prompt_tokens` and `completion_tokens` from Ollama's `usage` field (falling back to `len(chars) // 4` with `"estimated": true` if omitted), tracks retries and audit JSONL bytes per decision, and records peak process RSS memory (`psutil` or stdlib `resource`).

---

## 12. Limitations & Failure Modes

1. **Small Dataset ($N=60$)** & Synthetic Templates: Scenarios are deterministic templates, so bootstrap 95% CIs are relatively wide and results reflect structured policy tasks rather than messy open-world documents.
2. **LLM Nondeterminism**: Local models vary across runs even at `temperature=0.1`.
3. **Circular Self-Attribution**: LLM-only error attribution asks the same local model to critique its own mistake.
4. **Heuristic Confidence**: Conflict caps and missing-info penalties improve ranking/ECE on average, not exact Bayesian probabilities.
5. **No OCR**: `pypdf` only reads text-based PDFs; scanned image PDFs are rejected cleanly.

---

## 13. Study Questions (16) & Answers

1. Why is TrustChain AI not simply "plain RAG"?
2. Why does `ingest/retriever.py` preserve both the oldest and newest chunks of a document family?
3. What happens in `ingest/loader.py` if a user uploads a scanned image-only PDF?
4. Why does `DecisionOutput` have both `decision` (free text) and `decision_label` (`APPROVE`/`REJECT`/`ESCALATE`)?
5. How did the category key change from Phase 1 (`first 3 words`) to the upgraded version, and why?
6. Explain the difference between Variant B and Variant C in the ablation study.
7. Why must `hallucinated_ids_before_drop` be counted *before* `_reconcile_provenance()` runs?
8. What is the mathematical formula for Expected Calibration Error (ECE) with 10 bins?
9. Compare Brier score and AUROC: can a model have high AUROC (`0.9`) and still have a bad ECE (`0.35`)? Explain why.
10. Why do we split `dataset.json` 50/50 into `calibration_split` and `eval_split` before evaluating Variant E?
11. How does `Beta(alpha, beta)` source reliability updating work when a decision is marked `Correct` vs. `Incorrect`?
12. Why are bootstrap 95% confidence intervals important when evaluating on 20 or 60 scenarios?
13. Contrast **LLM-only** error attribution with **graph-based** error attribution in terms of cost and determinism.
14. What problem does `audit/lineage.py` (`impact_of_source`) solve, and why is it vastly cheaper than scanning audit records with an LLM?
15. Why does `engine/llm_client.py` attach `"estimated": true` when `response.usage` is missing?
16. In `benchmarks/report.py`, why is there an automated "What Did Not Improve" section?

### Answers

1. Retrieval is only an optional evidence front end; TrustChain's core product is inline provenance enforcement, conflict detection, confidence calibration, graph audit trails, and outcome-driven learning.
2. Standard BM25 could drop an older version if the newer version has slightly higher term frequency, hiding a real policy contradiction from the decision engine.
3. `load_document()` detects zero extracted characters and raises `UnreadableDocumentError` explaining that scanned PDFs have no OCR support.
4. Free-text explanations vary in phrasing across runs; benchmarks need a fixed 3-class label (`APPROVE`/`REJECT`/`ESCALATE`) to compute accuracy, macro-F1, and confusion matrices deterministically.
5. First-3-words keys fragmented feedback when the LLM phrased the same outcome differently; `f"{domain}:{decision_label}"` groups decisions cleanly by domain and action.
6. Variant B parses JSON without overwriting metadata, dropping hallucinated IDs, or re-asking on schema errors; Variant C adds provenance overwrite, hallucinated-ID drop, and Pydantic validation + single re-ask.
7. Because Variant C/D/E drop hallucinated IDs during provenance reconciliation — if you measured after dropping, you would never know how often the raw LLM actually hallucinated citations.
8. $\text{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{N} |\text{acc}(B_b) - \text{conf}(B_b)|$.
9. Yes! If a model assigns `0.99` to all correct cases and `0.85` to all incorrect cases, AUROC is `1.0` (perfect ranking), while ECE is high because `0.85` on 0%-accurate cases is severely overconfident.
10. Fitting histogram calibration and learning feedback on the same scenarios used for evaluation would overfit and leak test labels; evaluating Variant E on held-out `eval_split` measures genuine generalization.
11. On `Correct`, all supporting sources get `alpha += 1`; on `Incorrect`, blamed sources get `beta += 1`. Effective reliability blends `0.6 * declared + 0.4 * (alpha / (alpha + beta))`.
12. Small sample sizes have high sampling variance; 1000-resample bootstrap CIs expose whether a 3% accuracy difference could just be noise.
13. LLM-only sends the whole audit trail to Gemma (high token cost, stochastic); graph-based traverses graph edges from `DECISION` using deterministic scoring in 0 LLM tokens.
14. It finds every historical decision that relied on a newly discovered bad source in $O(1)$ index lookup (0 LLM calls) instead of $O(N)$ LLM scans over `audit_log.jsonl`.
15. To keep resource accounting honest: some local servers omit token counts, so character-based `len // 4` estimates must be clearly flagged as approximations.
16. Good engineering reports negative or flat results transparently (e.g., added token/latency overhead or cases where Variant D did not improve accuracy over C) instead of cherry-picking metrics.

---

## 14. Hands-On Exercises (10)

1. **Add a 7th Domain to `generate_dataset.py`**: Add 10 `procurement` scenarios covering all 6 scenario types and regenerate `benchmarks/data/dataset.json`.
2. **Test BM25 Version Preservation**: Upload `data/sample_docs/` in the **Documents** tab and test queries with `k=2` vs `k=6` to see how `expense_policy_v1.txt` and `expense_policy_v2.txt` are both kept.
3. **Run an Ablation Diff**: Run `python -m benchmarks.run --dry-run --variants A B C D E` and compare `B` vs `C` provenance integrity in `metrics.json`.
4. **Tune BM25 Parameters**: Change `k1` and `b` in `BM25Retriever` and measure retrieval quality on multi-page PDFs.
5. **Add Document-Age Reliability Decay**: Penalize `reliability` by `0.05` per year for documents older than 2 years in `engine/decision.py` and re-run `stale_trap` scenarios.
6. **Compare Two Local Models**: Pull a second model (e.g., `llama3.1`) in Ollama, run `benchmarks.run` with `--model gemma4` and `--model llama3.1`, and generate the multi-model comparison plot via `python -m benchmarks.report --run <id1> --compare <id2>`.
7. **Verbalized Graph Attribution**: Enable `verbalize_with_llm=True` in `attribute_error_graph()` and measure the extra tokens compared to full-audit `attribute_error_llm()`.
8. **Isotonic Calibration Upgrade**: Replace 5-bin histogram binning in `feedback/confidence_store.py` with pool-adjacent-violators isotonic regression in pure Python and compare `eval_split` ECE.
9. **Add a New Unit Test**: Write a `pytest` test verifying `update_confidence(did, False)` increments `beta` in `source_reliability.json` and records both `error_attribution_llm` and `error_attribution_graph`.
10. **Export Audit Report**: Add a download button in the **Audit Ledger** tab of `app.py` to export a decision's full trail as Markdown.

---

## 15. Suggested Reading Order & 1-Page Cheat-Sheet

### Reading Order
1. `engine/schemas.py` $\rightarrow$ `engine/llm_client.py` $\rightarrow$ `engine/decision.py`
2. `ingest/loader.py` $\rightarrow$ `ingest/chunker.py` $\rightarrow$ `ingest/retriever.py`
3. `engine/graph_builder.py` $\rightarrow$ `viz/pyvis_render.py`
4. `audit/audit.py` $\rightarrow$ `audit/lineage.py` $\rightarrow$ `feedback/confidence_store.py`
5. `benchmarks/generate_dataset.py` $\rightarrow$ `benchmarks/metrics.py` $\rightarrow$ `benchmarks/run.py` $\rightarrow$ `benchmarks/report.py`
6. `ui/styles.py` $\rightarrow$ `app.py` $\rightarrow$ `tests/test_trustchain.py`

### 1-Page Cheat-Sheet
- **Category Key**: `f"{domain}:{decision_label}"` (`APPROVE`, `REJECT`, `ESCALATE`)
- **Confidence Calibration**:
  1. Conflict cap: `min(conf, 0.65)`
  2. Missing-info penalty: `max(0.05, conf - min(0.15, 0.05 * len(missing_info)))`
  3. Category EMA blend (if seen): `0.7 * conf + 0.3 * stored` (`new = 0.8 * old + 0.2 * target`)
  4. 5-bin calibration map (Variant E)
- **Source Reliability**: `Beta(alpha, beta)` starting at `(2, 2)`; `effective = 0.6 * declared + 0.4 * (alpha / (alpha + beta))`
- **Essential Commands**:
  - `pytest` — offline unit tests (no Ollama)
  - `python -m benchmarks.generate_dataset` — deterministic 60 scenarios
  - `python -m benchmarks.run --dry-run` — mock end-to-end smoke test
  - `python -m benchmarks.run --limit 20` — live benchmark against Ollama
  - `python -m benchmarks.report --run <run_id>` — regenerate report & plots
  - `python test_phase1.py` — live S1–S5 verification
  - `streamlit run app.py` — launch dark-themed 6-tab UI
