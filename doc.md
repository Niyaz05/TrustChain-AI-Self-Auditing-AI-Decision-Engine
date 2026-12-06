# TrustChain AI — Student Study Guide

Welcome to the deep-dive study guide for **TrustChain AI**. Rather than treating an LLM like a magic oracle that returns an unverified answer, TrustChain wraps a local language model inside an engineering harness that enforces **hybrid deterministic rule checks**, **traceability**, **conflict detection**, **schema validation**, **graph attribution & lineage**, **benchmark evaluation**, and **outcome-driven calibration**.

---

## 1. The Problem: Why Explainable & Auditable AI Matters

Imagine an AI system rejects a mortgage application, approves a risky SaaS vendor contract, or denies a medical procedure. If the system only outputs `"Approved"` or `"Rejected"`, three serious failures follow:

1. **Black-Box Opacity**: Loan officers and compliance reviewers cannot tell *which* document or rule drove the outcome, or whether an outdated 2022 memo overrode a binding 2025 standard.
2. **Accountability Gaps**: High-stakes domains require a machine-readable audit record capturing the evidence, exact arithmetic checks, conflicts, missing facts, token/latency cost, and reasoning steps that existed at decision time.
3. **Arithmetic & Citation Failures**: Small local LLMs regularly miscompute ratios (`2100 / 5000 = 42%`), hallucinate rules or source IDs (`E99`), and output `0.90+` confidence even when citing contradictory policies.

**TrustChain AI** solves this with one core principle: **"RAG finds the documents. TrustChain makes the decision defensible."**

---

## 2. Hybrid Design: "LLM Reads, Code Computes, Code Verifies"

A language model must **never** perform exact arithmetic or threshold comparisons on financial data. TrustChain splits the work between what LLMs do well (reading unstructured text and explaining) and what deterministic Python code does reliably (math, verification, and labeling):

| Job | Performed By | Module |
| --- | --- | --- |
| Read unstructured policy text, extract rules with verbatim quotes | **LLM** (with regex fallback) | `rules/extract.py` |
| Verify every extracted rule quote & numeric value really exists in the chunk | **Code** | `rules/extract.py` |
| Parse applicant facts (`income`, `debt`, `score`, `loan`, `property`, `tenure`) & detect >10% document discrepancies | **Code** | `rules/applicant.py` |
| Compute exact DTI, LTV, credit score, tenure & conditional thresholds | **Code** | `rules/engine.py` |
| Resolve cross-version policy conflicts (prefer newer) & set `code_label` | **Code** | `rules/resolve.py` |
| Generate plain-language applicant decline/approval reasons | **Code Templates** | `rules/reasons.py` |
| Narrative explanation, soft concerns & missing-info suggestions | **LLM** | `engine/decision.py` |

---

## 3. Rule Extraction with Verbatim Quote Verification

If you ask an LLM `"What is the max DTI in this policy?"`, it might accidentally pull `40%` from memory instead of `45%` in the text, or invent a clause. TrustChain defends against this with a two-step gate (`verify_rule_against_chunk` in `rules/extract.py`):

1. **Verbatim Substring Check**: Normalize whitespace on both the LLM's `quote` and the cited evidence chunk (`E1`, `E2`, ...). If the quote is NOT an exact substring of the cited chunk, the rule is **rejected** with reason `"quote not found in E..."`.
2. **Numeric Grounding Check**: Confirm the claimed numeric `value` (e.g., `45`) literally appears inside `quote`. If the quote says `"Maximum DTI: 45%"` and the LLM extracted `value: 55`, the rule is **rejected** (`"value 55 not found in quote"`).

Rejected rules are never silently dropped—they are preserved in `audit_record["rejected_rules"]` so auditors can see every hallucinated rule the verifier caught.

---

## 4. DTI & LTV Explained From Scratch (Loan Math)

Two core underwriting ratios drive the loan demo (`rules/engine.py`):

1. **Debt-to-Income Ratio (DTI)**:
   $$\text{DTI (\%)} = \frac{\text{monthly\_debt}}{\text{monthly\_income}} \times 100$$
   - **L1 Clean Approval**: $\$1,800 / \$8,000 = \mathbf{22.5\%}$ $\rightarrow$ passes both 2022 v1 (`<= 40%`) and 2025 v2 (`<= 45%`).
   - **L2 Policy Conflict**: $\$2,100 / \$5,000 = \mathbf{42.0\%}$ $\rightarrow$ fails 2022 v1 (`42.0 > 40.0` $\rightarrow$ `REJECT`), passes 2025 v2 (`42.0 <= 45.0` $\rightarrow$ `APPROVE`).
   - **L3 Clear Rejection**: $\$2,400 / \$4,500 = \mathbf{53.3\%}$ $\rightarrow$ fails both policies (plus FICO `610 < 640`, LTV `90% > 85%`).
   - **Conditional Threshold**: `lending_policy_v2.txt` allows DTI up to `50%` if `credit_score >= 720`. Code checks `profile.credit_score >= 720` before choosing threshold `50%` vs `45%`.

2. **Loan-to-Value Ratio (LTV)**:
   $$\text{LTV (\%)} = \frac{\text{loan\_amount}}{\text{property\_value}} \times 100$$
   - **L1**: $\$280,000 / \$400,000 = \mathbf{70.0\%}$ (passes `<= 80%` and `<= 85%`).
   - **L3**: $\$270,000 / \$300,000 = \mathbf{90.0\%}$ (fails both `80%` and `85%`).

3. **Document Discrepancy (`L5`)**:
   If `application_form.txt` declares $\$9,000$ while `payslip.txt` verifies $\$5,200$, the relative difference is $\frac{|9000 - 5200|}{5200} = 73.1\% > 10\%$. `parse_applicant()` emits a code-detected `Conflict`, uses verified income (`5200`), and computes $\text{DTI} = 2500 / 5200 = \mathbf{48.1\%} > 45\% \rightarrow$ **REJECT**.

---

## 5. Conflict Resolution Policy & LLM/Code Disagreement

- **Cross-Policy Resolution (`rules/resolve.py`)**: When two policy versions share the same stem (`lending_policy_v1` vs `lending_policy_v2`) and yield different outcomes (`REJECT` vs `APPROVE`), TrustChain:
  1. Emits a code-detected `Conflict` (`detected_by="code"`).
  2. Applies `CONFLICT_POLICY = "prefer_newer"` (selecting the newer effective date `2025-02-10`).
  3. Caps confidence at **`0.65`**.
  4. Adds `"Formal confirmation that lending_policy_v1.txt is superseded"` to `missing_info` unless an evidence document explicitly states it.
- **Code Label Precedence & Disagreement**:
  - Missing required income proof (`L4`, no payslip/tax return) $\rightarrow$ **`ESCALATE`**.
  - Any hard threshold failure under the applicable policy $\rightarrow$ **`REJECT`**.
  - All checks pass $\rightarrow$ **`APPROVE`**.
  - If the LLM's own `decision_label` disagrees with `code_label`, TrustChain **keeps `code_label`**, sets `llm_disagreement = {"disagreed": True, "code_label": ..., "llm_label": ...}`, and caps confidence at **`0.60`**.

---

## 6. Retrieval vs. Auditing: Why TrustChain Is Not Plain RAG

| Dimension | Plain Chatbot | Standard RAG | TrustChain AI (Auditable Engine) |
| --- | --- | --- | --- |
| **Input** | Free-form prompt | Vector top-$k$ chunks | Structured docs OR version-preserving BM25 chunks |
| **Math & Thresholds** | LLM guesses | LLM guesses | Exact Python arithmetic (`rules/engine.py`) |
| **Provenance** | None | Model can misquote source/date | Post-LLM provenance overwrite + hallucinated-ID drop |
| **Conflict Handling** | Hides contradictions | Picks one chunk silently | Reports `Conflict`, caps confidence (`0.65`), flags missing confirmation |
| **Outcome Learning** | None | None | Category EMA + `Beta(alpha,beta)` source reliability + 5-bin calibration |
| **Impact Analysis** | None | None | $O(1)$ bipartite lineage (`audit/lineage.py`) |

In TrustChain, retrieval (`ingest/`) is strictly an optional front end supplying chunks (`E1..Ek`); the auditing, rule verification, and learning layers are the product.

---

## 7. Key Concepts Glossary

| Concept | Meaning in TrustChain AI |
| --- | --- |
| **Provenance** | Authoritative origin (`source`, `timestamp`, `reliability`) overwritten from the input context after LLM generation. |
| **Quote Verification** | Rejecting extracted LLM rules whose verbatim quote or numeric value does not appear in the cited chunk. |
| **Discrepancy Conflict** | Code-detected contradiction when self-declared form figures differ >10% from verified payslip/bank figures (`L5`). |
| **Code Check Node** | Teal hexagon (`source="rules_engine"`, `reliability=1.0`, `computed_by="code"`) in the evidence graph. |
| **LLM/Code Disagreement** | Explicit audit flag raised when the LLM's label contradicts deterministic `code_label` (keeps `code_label`, caps confidence at `0.60`). |
| **Confidence vs. Calibration** | Stated certainty vs. empirical accuracy frequency (measured by 10-bin ECE and Brier score). |
| **Beta Reliability** | Per-source conjugate counts $(\alpha, \beta)$ updated by reviewer outcomes (`alpha += 1` if confirmed; `beta += 1` on blamed source if overturned). |
| **Cross-Decision Lineage** | Bipartite `source -> decision_ids` index answering `"Which past decisions relied on this bad source?"` in 0 LLM calls. |
| **Ablation Study** | Step-by-step comparison of Variants **A** (Plain) $\rightarrow$ **B** (JSON) $\rightarrow$ **C** (+Provenance) $\rightarrow$ **D** (Full) $\rightarrow$ **E** (Full+Feedback) $\rightarrow$ **F** (Hybrid). |

---

## 8. BM25 Retrieval & Version-Family Preservation (`ingest/`)

`ingest/loader.py` extracts `.txt`, `.md`, and text-based `.pdf` files (`pypdf`, rejecting scanned PDFs with `UnreadableDocumentError`). `ingest/chunker.py` splits pages into ~150-word overlapping chunks (`source=<filename>#p<page>`) and extracts `YYYY-MM-DD` dates.

`ingest/retriever.py` implements **Okapi BM25** in pure Python:
$$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{\text{tf}(t, d) \cdot (k_1 + 1)}{\text{tf}(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

Crucially, naive top-$k$ retrieval can drop `lending_policy_v1.txt` when `lending_policy_v2.txt` scores slightly higher—hiding policy conflicts. TrustChain groups chunks by stripped family stem (`lending_policy`) and guarantees both the **oldest** and **newest** version chunks are retained in top-$k$.

---

## 9. Evaluation Metrics & Ablation Study Explained From Scratch

### Core Metrics (`benchmarks/metrics.py`)
1. **Accuracy vs. Macro-F1**: Accuracy measures overall agreement; Macro-F1 averages $F_1$ equally across `APPROVE`, `REJECT`, and `ESCALATE` so missing `ESCALATE` predictions cannot hide behind high overall accuracy.
2. **Loan Arithmetic / Threshold Accuracy**: Accuracy specifically on the `loan` scenarios where ratios (`DTI`, `LTV`) and conditional thresholds (`50% if score >= 720`) decide the label.
3. **Rule Verification Rate**: Fraction of LLM-extracted rules that passed verbatim quote + numeric value verification (`accepted / (accepted + rejected)`).
4. **Brier Score & 10-Bin ECE**:
   $$\text{Brier} = \frac{1}{N}\sum_{i=1}^N (c_i - y_i)^2, \qquad \text{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{N} \left|\text{acc}(B_b) - \text{conf}(B_b)\right|$$
5. **AUROC of Confidence**: Probability (via Mann-Whitney $U$) that a correct decision has higher confidence than an incorrect one.
6. **Bootstrap 95% CIs**: 1,000 seeded resamples with replacement quantify uncertainty on small datasets ($N=70$ or $N=20$).

### Ablation Variants (**A $\rightarrow$ F**)
- **A (Plain)**: Free-text prompt + regex label/confidence parse.
- **B (JSON-only)**: Schema prompt + JSON parse, no provenance overwrite or caps.
- **C (+Provenance)**: B + provenance overwrite + drop hallucinated IDs + Pydantic re-ask.
- **D (Full)**: C + conflict backstop + `0.65` conflict cap + missing-info penalty.
- **E (Full+Feedback)**: D + learned category EMA + Beta source reliability + 5-bin calibration evaluated on `eval_split` after learning on `calibration_split`.
- **F (Hybrid)**: D + LLM/regex rule extraction with quote verification + deterministic Python arithmetic checks + code decision label + plain-language applicant reasons.

---

## 10. Before vs. After the Graph (Honest Trade-Off)

TrustChain does **not** claim graphs compress audit logs—storing nodes and edges **increases** per-record JSON size (`audit_bytes_with_graph` > `audit_bytes_without_graph`). The real engineering payoff comes from what the graph enables **after** the decision:

1. **Error Attribution (`attribute_error_graph`)**: Walks backwards from `DECISION` $\rightarrow$ `R*` $\rightarrow$ `CHK_*` $\rightarrow$ `E*` scoring `(in conflict) + (stale vs conflict) + (1 - reliability) + (in final step)` in **0 LLM tokens**, vs. sending the full audit trail to Gemma (`attribute_error_llm`).
2. **Cross-Decision Lineage (`audit/lineage.py`)**: `impact_of_source(source)` answers which historical decisions relied on a newly discovered bad source in **$O(1)$ / 0 LLM calls**, whereas a no-graph baseline must scan every record with an LLM ($O(N)$ calls and $O(N)$ tokens as the audit log grows from 10 to 100+ decisions).

---

## 11. Study Questions (18) & Answers

1. Why does TrustChain separate `"LLM reads"` from `"code computes"`?
2. What two conditions must pass in `verify_rule_against_chunk()` before an extracted policy rule is accepted?
3. What happens to rules that fail quote verification?
4. Compute DTI and LTV for applicant `L2` (`income=5000, debt=2100, loan=300000, property=400000`), and explain why `v1` and `v2` disagree.
5. How does `rules/applicant.py` handle `L5` where `application_form.txt` declares `$9,000` and `payslip.txt` shows `$5,200`?
6. Why does `L4` resolve to `ESCALATE` even though the declared figures look healthy?
7. What happens if the LLM suggests `REJECT` on `L2` while deterministic code resolves `APPROVE`?
8. Why are applicant decline reasons generated from templates (`rules/reasons.py`) rather than an LLM?
9. Why is TrustChain AI not plain RAG?
10. How does `ingest/retriever.py` prevent an older policy version from disappearing in top-$k$ retrieval?
11. How did category keying improve over the original `"first 3 words"` key?
12. What is the difference between `Beta(alpha, beta)` source reliability learning and fine-tuning Gemma?
13. Why must `hallucinated_ids_before_drop` be logged before `_reconcile_provenance()` runs?
14. Explain the difference between Brier score, ECE, and AUROC.
15. Why does storing the evidence graph *increase* audit log bytes, and where does that storage cost pay off?
16. Contrast `impact_of_source()` with `impact_of_source_llm_baseline()` as audit log size grows from 10 to 100 decisions.
17. Why are 50/50 `calibration_split` and `eval_split` kept strictly separate for Variant E?
18. Why does the Live Decision Card enforce four explicit states (`idle`, `running`, `done`, `error`)?

### Answers
1. LLMs are unreliable at exact floating-point arithmetic, conditional thresholds, and strict comparisons; Python code executes those deterministically while the LLM handles unstructured text and narrative explanation.
2. (1) Whitespace-normalized `quote` must be a substring of the cited chunk; (2) the claimed numeric `value` must appear in `quote`.
3. They are logged in `audit_record["rejected_rules"]` with the failure reason (`"quote not found in E..."` or `"value ... not found"`).
4. $\text{DTI} = 2100/5000 = 42.0\%$, $\text{LTV} = 300000/400000 = 75.0\%$. Under `v1` (`max DTI 40%`), `42% > 40%` $\rightarrow$ `REJECT`; under `v2` (`max DTI 45%`), `42% <= 45%` $\rightarrow$ `APPROVE`.
5. Since $|9000 - 5200| / 5200 = 73.1\% > 10\%$, `parse_applicant` emits a code-detected `Conflict`, selects the higher-priority `payslip.txt` (`5200`), and evaluates DTI = `48.1%` $\rightarrow$ `REJECT`.
6. Missing required verified proof of income (`has_income_proof=False`) triggers deterministic escalation (`ESCALATE`) to a human loan officer.
7. Code keeps `code_label` (`APPROVE`), sets `llm_disagreement = {"disagreed": True, ...}`, caps confidence at `0.60`, and records the disagreement in the audit trail.
8. Templates guarantee deterministic, exact numbers/thresholds and consistent phrasing without LLM hallucination, paired with a decision-support disclaimer.
9. Retrieval only supplies chunks; TrustChain's product is inline provenance enforcement, arithmetic rule checks, conflict caps, graph audit trails, and outcome-driven reliability learning.
10. By grouping chunks by stripped filename stem (`document_family_stem`) and protecting both the oldest and newest version chunks inside top-$k$.
11. `f"{domain}:{decision_label}"` avoids splitting identical decisions across different phrasing variations.
12. `Beta(alpha, beta)` updates an external JSON lookup table of source trust counts; Gemma's neural weights are never modified.
13. Otherwise Variant C/D/E would drop fabricated IDs before counting them, hiding how often the raw LLM hallucinated.
14. Brier measures mean squared probability error; ECE measures calibration gap across 10 bins; AUROC measures rank separation between correct and incorrect predictions.
15. Serializing nodes and edges adds KB per record, which enables 0-token graph-based error attribution and $O(1)$ cross-decision lineage queries.
16. `impact_of_source()` stays constant at 0 LLM calls and ~1 ms, whereas `impact_of_source_llm_baseline()` scales linearly ($O(N)$ calls and tens of thousands of tokens).
17. Fitting histogram calibration on the evaluation set would overfit and leak test outcomes.
18. So the UI never renders a blank right-hand panel before a run, during execution, after tab switches/reruns, or on errors.

---

## 12. Hands-On Exercises (10)

1. **Edit Facts in Guided Demo**: Open `L2` in Guided Demo, increase `Monthly Debt` from `2100` to `2400` (`48%` DTI) in Editable Extracted Facts, and verify code switches `L2` from `APPROVE` to `REJECT`.
2. **Test Conditional DTI**: In `L2`, set `Monthly Debt = 2400` (`48%`) and `Credit Score = 730` (`>= 720`), and verify `lending_policy_v2.txt`'s conditional `50%` limit activates and approves.
3. **Break Quote Verification**: Write a unit test passing a paraphrased quote to `verify_rule_against_chunk()` and verify it lands in `rejected_rules`.
4. **Add a New Loan Policy Rule**: Add a `min_down_payment_pct` metric to `rules/schemas.py`, `rules/extract.py`, and `rules/engine.py`.
5. **Test Family Preservation**: Upload `lending_policy_v1.txt` and `lending_policy_v2.txt` in the **Documents** tab and test retrieval at `k=2`.
6. **Compare Attribution Methods**: Overturn `L5` in the **Audit Ledger** tab and inspect `error_attribution_graph` vs. `error_attribution_llm` token costs.
7. **Run Lineage Scaling**: Run `python -m benchmarks.run --dry-run` and inspect `lineage_scaling` in `benchmarks/results/dry_run/metrics.json`.
8. **Swap Conflict Policy**: Add a `CONFLICT_POLICY="require_manual"` option in `rules/resolve.py` that returns `ESCALATE` whenever v1 and v2 disagree.
9. **Compare Two Models**: Pull `llama3.1` in Ollama, run `benchmarks.run --model llama3.1`, and compare against `gemma4` with `python -m benchmarks.report --run <r1> --compare <r2>`.
10. **Extend `test_trustchain.py`**: Add a test verifying `audit_bytes_with_graph > audit_bytes_without_graph` on `build_audit_record()`.

---

## 13. Cheat-Sheet

- **Core Split**: LLM reads (`rules/extract.py`) $\rightarrow$ Code verifies quotes $\rightarrow$ Code computes (`rules/engine.py`) $\rightarrow$ Code resolves (`rules/resolve.py`) $\rightarrow$ LLM explains (`engine/decision.py`).
- **Loan Ratios**: $\text{DTI} = \text{debt}/\text{income} \times 100$; $\text{LTV} = \text{loan}/\text{property} \times 100$.
- **Caps**: Policy/discrepancy conflict cap = `0.65`; LLM/code disagreement cap = `0.60`.
- **Commands**: `pytest -v` | `python test_loan_demo.py` | `python test_phase1.py` | `python -m demo.record_cache` | `python -m benchmarks.run --dry-run` | `streamlit run app.py`
