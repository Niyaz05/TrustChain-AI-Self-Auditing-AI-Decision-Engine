# TrustChain AI: Student Study Guide

This guide explains TrustChain AI from the ground up. Rather than treating an LLM as an oracle that returns an unverified answer, TrustChain wraps a local model (Gemma via Ollama) in an engineering harness: **deterministic rule checks**, **traceability**, **conflict detection**, **schema validation**, **graph attribution and lineage**, **benchmark evaluation**, and **outcome-driven learning**.

---

## 0. The 60-Second Summary (read this first)

- **What it is:** decision support for high-stakes approvals (loans, claims, vendor and access approvals). A human stays accountable.
- **What it outputs:** a label (`APPROVE`, `REJECT`, `ESCALATE`), a confidence, the evidence used, conflicts, missing information, a graph, and an append-only audit record.
- **The core idea:** *the LLM reads, code computes, code verifies.* Gemma reads text and explains. Python does arithmetic, checks Gemma's quotes, and picks the label.
- **How it learns:** it never trains Gemma. It updates three JSON files from reviewer outcomes.
- **How it is evaluated:** a seeded 70-scenario dataset, six pipeline variants (A to F), and metrics such as accuracy, F1, ECE and Brier.
- **The most important honesty point:** the 70-scenario table in the README comes from a **mock LLM**. It proves the pipeline runs, not that Gemma is accurate. See Section 12.

**Suggested reading order of the source files:**
1. `data/sample_docs/loan/` (see what the inputs look like)
2. `engine/schemas.py`, `rules/schemas.py` (the data shapes)
3. `rules/applicant.py`, `rules/engine.py`, `rules/resolve.py` (the code that decides)
4. `rules/extract.py` (quote verification)
5. `engine/decision.py`, `engine/llm_client.py` (the LLM side and the safeguards)
6. `engine/graph_builder.py`, `viz/pyvis_render.py` (the graph)
7. `audit/audit.py`, `audit/lineage.py`, `feedback/confidence_store.py` (audit and learning)
8. `ui/decision_card.py`, `app.py` (the interface)
9. `benchmarks/metrics.py`, `benchmarks/run.py`, `benchmarks/report.py` (evaluation)

---

## 1. The Problem: Why Explainable and Auditable AI Matters

Imagine an AI rejects a mortgage application or approves a risky vendor contract. If it only says "Approved" or "Rejected", three failures follow:

1. **Black-box opacity.** Reviewers cannot tell which document or rule drove the outcome, or whether an outdated 2022 memo overrode a binding 2025 standard.
2. **Accountability gaps.** High-stakes domains need a record of the evidence, the exact arithmetic, conflicts, missing facts and cost, as they existed at decision time.
3. **Arithmetic and citation failures.** Small local LLMs miscompute ratios, invent rules or source IDs (for example `E99`), and report high confidence while citing contradictory policies.

TrustChain's pitch: **"RAG finds the documents. TrustChain makes the decision defensible."**

**Who uses it**

| User | What they get |
| --- | --- |
| Loan officer | A recommendation, the exact checks, conflict alerts, and sources |
| Compliance auditor | The JSONL trail, rejected LLM rules, and cross-decision lineage |
| Applicant | Plain-language reasons from templates |

"Defensible" is not "proven correct". The system makes a decision **checkable**: a reviewer can open the cited evidence, see the check, see what was unknown, and see which policy version was preferred.

---

## 2. Hybrid Design: "LLM Reads, Code Computes, Code Verifies"

A language model should not do exact arithmetic or threshold comparisons on financial data. The work is split:

| Job | Performed by | Module |
| --- | --- | --- |
| Read policy text, extract candidate rules with verbatim quotes | **LLM** (regex fallback) | `rules/extract.py` |
| Verify each extracted rule's quote and number exist in the cited chunk | **Code** | `rules/extract.py` |
| Parse applicant facts and flag >10% form-vs-payslip discrepancies | **Code** | `rules/applicant.py` |
| Compute DTI, LTV, score, tenure and conditional thresholds | **Code** | `rules/engine.py` |
| Resolve policy-version conflicts and set `code_label` | **Code** | `rules/resolve.py` |
| Generate applicant reasons | **Code templates** | `rules/reasons.py` |
| Narrative reasoning, soft concerns, missing-info prompts | **LLM** | `engine/decision.py` |

The audit record labels each step `code` or `llm`, and the UI shows the same chips during the live run. That split is also why the audit layer adds very little time: the LLM call dominates latency.

---

## 3. Rule Extraction with Verbatim Quote Verification

If you ask an LLM "What is the max DTI in this policy?", it may pull `40%` from memory when the text says `45%`. `verify_rule_against_chunk` in `rules/extract.py` applies two gates:

1. **Verbatim substring check.** After whitespace normalisation, the LLM's `quote` must be a substring of the cited chunk. Otherwise the rule is rejected with a reason like `"quote not found in E4"`.
2. **Numeric grounding check.** The claimed numeric `value` must literally appear inside the `quote`. If the quote says `Maximum DTI: 45%` but the LLM claims `55`, the rule is rejected.

Rejected rules are **kept** in `audit_record["rejected_rules"]`, not silently dropped, so auditors can see what the verifier caught.

---

## 4. DTI and LTV Explained From Scratch

**Debt-to-income (DTI)** answers "how much of monthly income already goes to debt?"

$$\text{DTI (\%)} = \frac{\text{monthly debt}}{\text{monthly income}} \times 100$$

**Loan-to-value (LTV)** answers "how much of the property's value is being borrowed?"

$$\text{LTV (\%)} = \frac{\text{loan amount}}{\text{property value}} \times 100$$

Lower is safer for the lender on both.

**Policy rules used in the demo**

| Rule | `lending_policy_v1` (2022-03-01) | `lending_policy_v2` (2025-02-10) |
| --- | --- | --- |
| Max DTI | 40% | 45% (50% if score >= 720) |
| Min credit score | 650 | 640 |
| Max LTV | 80% | 85% |
| Min employment | 2 years | 1 year |
| Income proof | payslip | 3 payslips or a tax return |

**The five demo cases**

| Case | Key numbers | v1 result | v2 result | Final |
| --- | --- | --- | --- | --- |
| L1 clean | $1,800 / $8,000 = **22.5%** DTI, score 760, LTV 70%, 5 yrs | pass | pass | `APPROVE` |
| L2 conflict | $2,100 / $5,000 = **42.0%** DTI, score 710, LTV 75%, 3 yrs | fail (42 > 40) | pass (42 <= 45) | `APPROVE` (prefer newer, conflict flagged) |
| L3 rejection | $2,400 / $4,500 = **53.3%** DTI, score 610, LTV 90%, 1.5 yrs | fail | fail | `REJECT` |
| L4 missing proof | no payslip, self-declared only | n/a | n/a | `ESCALATE` |
| L5 misleading | form $9,000, payslip $5,200, debt $2,500 | n/a | n/a | `REJECT` |

**L5 in detail.** The relative gap is $\frac{|9000 - 5200|}{5200} = 73.1\% > 10\%$, so `parse_applicant()` emits a code-detected conflict and uses the higher-reliability payslip. Then DTI $= 2500/5200 = 48.1\% > 45\%$, so `REJECT`. The declared figure would have given $2500/9000 = 27.8\%$ and a wrongful approval.

**Checks passed (live run):** L1 5/5, L2 5/5 (under v2), L3 2/5 (only tenure and income proof pass), L5 4/5 (only DTI fails).

---

## 5. Conflict Resolution and LLM/Code Disagreement

**Cross-policy resolution (`rules/resolve.py`).** When two versions of the same policy family give different outcomes:
1. Emit a code-detected `Conflict` (`detected_by="code"`).
2. Apply `CONFLICT_POLICY = "prefer_newer"` (the newer effective date wins).
3. Cap confidence at **0.65**.
4. Add `"Formal confirmation that <old policy> is superseded"` to `missing_info` unless a document says so.

**Label precedence (code):**
1. Missing required proof of income gives `ESCALATE`.
2. Any hard rule failure under the applicable policy gives `REJECT`.
3. All checks pass gives `APPROVE`.

**Disagreement.** If the LLM's own label differs from `code_label`, the code label is kept, `llm_disagreement` records both labels, and confidence is capped at **0.60**. In the live L4 run, Gemma also returned four invented evidence IDs (`E7` to `E10`); the provenance layer dropped them and the code label won.

---

## 6. Retrieval vs. Auditing: Why TrustChain Is Not Plain RAG

| Dimension | Plain chatbot | Standard RAG | TrustChain |
| --- | --- | --- | --- |
| Input | Free prompt | Top-k chunks | Structured docs or version-preserving BM25 chunks |
| Math and thresholds | LLM guesses | LLM guesses | Exact Python (`rules/engine.py`) |
| Provenance | None | Model can misquote | Overwritten from source after the LLM replies |
| Conflicts | Hidden | One chunk picked silently | Reported, confidence capped |
| After the answer | Nothing | Nothing | EMA, Beta reliability, calibration, attribution |
| Impact analysis | None | None | Lineage index, 0 LLM calls |

Retrieval (`ingest/`) is only a front end that supplies chunks `E1..Ek`.

---

## 7. Key Concepts Glossary

| Concept | Meaning here |
| --- | --- |
| **Provenance** | The authoritative `source`, `timestamp` and `reliability`, overwritten from input after the LLM replies |
| **Hallucinated ID** | An evidence ID (such as `E99`) cited by the LLM that is not in the context; dropped, but counted first |
| **Quote verification** | Rejecting extracted rules whose quote or number is not in the cited chunk |
| **Discrepancy conflict** | A code-detected >10% gap between a declared figure and a verified document (L5) |
| **Code check node** | Teal hexagon, `source="rules_engine"`, `reliability=1.0`, `computed_by="code"` |
| **LLM/code disagreement** | Flag raised when the LLM label differs from the code label; code wins, confidence capped at 0.60 |
| **Confidence vs. calibration** | Stated certainty vs. how often it is right |
| **Beta reliability** | Per-source counts $(\alpha,\beta)$ updated from reviewer outcomes |
| **Lineage** | Index from a source to every decision that used it |
| **Ablation** | Running the same data with features switched on one at a time |
| **Replay mode** | Showing a stored real run, always labelled as a replay |
| **Mock LLM** | A deterministic fake model used for `--dry-run` and tests; its scores are not model performance |

---

## 8. The Learning Loop With Worked Numbers

No model weights are trained or fine-tuned. Learning lives in three JSON files.

### 8.1 Per-category moving average (`data/confidence_db.json`)

Key: `f"{domain}:{decision_label}"` (for example `loan:APPROVE`). This replaced the older, fragile "first 3 words of the decision" key.

$$c^{(t+1)} = 0.8\,c^{(t)} + 0.2\,\text{target}, \quad c^{(0)}=0.7,\ \text{target}\in\{1,0\}$$

| Sequence | Result |
| --- | --- |
| 1 confirmed | $0.8(0.7)+0.2 = 0.76$ |
| 2 confirmed | $0.8(0.76)+0.2 = 0.808$ |
| 1 overturned | $0.8(0.7) = 0.56$ |
| 2 overturned | $0.448$ |
| 3 overturned | $0.3584$ |

**Blending into future decisions** (only if a stored value exists):

$$c_{\text{final}} = 0.7\,c_{\text{llm}} + 0.3\,c_{\text{stored}}$$

Example: $0.7(0.60) + 0.3(0.3584) = 0.5275$. With a single overturn from a confidence of 0.55, $0.7(0.55)+0.3(0.56) = 0.553$, which is barely different. The stored value only carries 30% weight, so the effect is real but gradual, and compounds over repeated outcomes.

### 8.2 Per-source Beta reliability (`data/source_reliability.json`)

Each source starts at $\text{Beta}(2,2)$, a posterior mean of 0.5. A confirmed decision adds 1 to $\alpha$ for cited sources. An overturned decision adds 1 to $\beta$ for the **blamed** source.

$$\text{posterior} = \frac{\alpha}{\alpha+\beta}, \qquad \text{effective} = 0.6\cdot\text{declared} + 0.4\cdot\text{posterior}$$

| Blames of `application_form.txt` (declared 0.65) | $(\alpha,\beta)$ | Posterior | Effective |
| --- | --- | --- | --- |
| 0 | (2, 2) | 0.500 | 0.590 |
| 1 | (2, 3) | 0.400 | 0.550 |
| 2 | (2, 4) | 0.333 | 0.523 |

### 8.3 Histogram-binning calibration (`data/calibration_map.json`)

Fit on the `calibration_split` (35 scenarios), applied to the `eval_split` (35 scenarios) for Variant E. Stated confidence is split into 5 equal bins. Each bin is replaced by the accuracy actually observed inside it. *Illustration:* if 10 decisions stated 0.6 to 0.8 and 6 were correct, that bin maps to 0.6.

The two splits must stay separate. Fitting on the evaluation set would leak the answers.

### 8.4 What is learned vs. not learned

Learned: category confidence, source trust, calibration map, human-readable attributions. **Not** learned: Gemma's weights, the prompts, or the declared reliabilities in the input files.

---

## 9. Error Attribution and Lineage

When a decision is overturned, the system asks "which evidence misled us?" two ways.

| Method | How | LLM tokens |
| --- | --- | --- |
| **Graph-based** (`attribute_error_graph`) | Walk back from `DECISION` through `R*`, `CHK_*`, `E*`. Score each evidence item by: in a conflict + stale relative to a newer conflicting source + (1 - reliability) + cited in the final step | **0** |
| **LLM-only** (`attribute_error_llm`) | Send the whole audit trail to Gemma | Hundreds or more |

The LLM-only method is circular: the same model that made the decision explains its own mistake.

**Lineage** (`audit/lineage.py`) is a bipartite index `source -> decision_ids`. `impact_of_source(source)` lists every past decision that used a source later found bad, with no LLM call. The no-graph baseline scans every record with an LLM.

---

## 10. BM25 Retrieval and Version-Family Preservation

`ingest/loader.py` reads `.txt`, `.md` and text-based `.pdf` (scanned PDFs are rejected: no OCR). `ingest/chunker.py` makes ~150-word overlapping chunks tagged `source=<file>#p<page>` plus a date. `ingest/retriever.py` implements Okapi BM25 in pure Python:

$$\text{BM25}(q,d)=\sum_{t\in q}\text{IDF}(t)\cdot\frac{\text{tf}(t,d)\,(k_1+1)}{\text{tf}(t,d)+k_1\left(1-b+b\frac{|d|}{\text{avgdl}}\right)}$$

Plain top-k can drop `lending_policy_v1` when `v2` scores higher, which hides the conflict. The retriever groups chunks by filename stem (the "family") and always keeps the oldest and newest versions.

---

## 11. Evaluation Metrics and the Ablation, From Scratch

| Metric | What it tells you |
| --- | --- |
| **Accuracy** | Share of decisions with the right label |
| **Macro-F1** | F1 averaged equally across `APPROVE`, `REJECT`, `ESCALATE`; exposes a missed class that accuracy hides |
| **Conflict P/R/F1** | Whether real conflicts were found, and whether false ones were invented |
| **Loan arithmetic accuracy** | Accuracy on loan scenarios, where ratios decide the label |
| **Rule verification rate** | Accepted rules / (accepted + rejected) |
| **Hallucinated-ID rate** | How often the raw LLM cited an ID not in the context, counted **before** the drop |
| **Brier score** | Mean squared gap between confidence and the 0/1 outcome (lower is better) |
| **ECE (10 bins)** | Average gap between stated confidence and actual accuracy per bin (lower is better) |
| **AUROC of confidence** | Chance that a correct decision has higher confidence than a wrong one |
| **Bootstrap 95% CI** | 1,000 seeded resamples; shows how uncertain a small-N number is |

$$\text{Brier}=\frac1N\sum_i (c_i-y_i)^2,\qquad \text{ECE}=\sum_{b=1}^{10}\frac{|B_b|}{N}\,\bigl|\text{acc}(B_b)-\text{conf}(B_b)\bigr|$$

**Reading an example.** Variant A live (N = 20) had accuracy 0.80 but macro-F1 0.60. Macro-F1 well below accuracy suggests a class is being predicted poorly (probably `ESCALATE`, though that is an inference, so check the confusion matrix). An ECE of 0.20 means stated confidence is off by about 20 points on average.

**The variants**

| Variant | What it adds |
| --- | --- |
| A Plain | Free-text prompt, regex parse. No schema or safeguards |
| B JSON-only | Schema prompt and JSON parse |
| C +Provenance | B + provenance overwrite, hallucinated-ID drop, Pydantic re-ask |
| D Full | C + conflict backstop, 0.65 cap, missing-info penalty |
| E Full+Feedback | D + learned category/source reliability + calibration, scored on `eval_split` |
| F Hybrid | D + rule extraction with quote verification + code checks + code label + template reasons |

---

## 12. Real Results: What Is Live and What Is Mock

This is the section to understand before you present.

### 12.1 Live `gemma4` results (real runs)

| Test | Result |
| --- | --- |
| `test_loan_demo.py` (Variant F) | L1 APPROVE (0.60, 5/5), L2 APPROVE (0.55, 1 conflict, 5/5), L3 REJECT (0.60, 2/5), L4 ESCALATE (0.50, LLM != code, 4 invented IDs dropped), L5 REJECT (0.60, 2 conflicts, 4/5) |
| `test_phase1.py` (S1 to S5) | S1 1.00 (0 conflicts), S2 0.60 (1 conflict), S3 0.95, S4 0.95, S5 0.60 |
| Variant A live, N = 20 | Accuracy 0.80, macro-F1 0.60, ECE 0.20, mean latency 14.89 s, 280.6 tokens in / 529.3 out |

Runtime note from the README: about 14 tokens/s on an Apple M5, roughly 15 to 45 s per decision. The Variant A figures imply about 35 tokens/s (529 tokens in 14.89 s), so either token counts were estimated or the throughput note differs by variant. Verify before quoting both.

Also note L1, a clean approval, is only 0.60 in the live run. Find out why (likely the disagreement cap or a penalty) by reading its audit record.

### 12.2 Mock LLM (pipeline harness) results (`--dry-run`, `benchmarks/results/dry_run/`)

| Variant | N | Accuracy (95% CI) | Conflict F1 | Provenance integrity | ECE (95% CI) |
| --- | ---: | --- | ---: | ---: | --- |
| A | 70 | 0.6429 [0.529, 0.743] | 0.0000 | 0.0000 | 0.2071 [0.093, 0.321] |
| B | 70 | 0.9000 [0.829, 0.957] | 0.8846 | 0.6286 | 0.0860 [0.067, 0.158] |
| C | 70 | 0.9000 [0.829, 0.957] | 0.8846 | 1.0000 | 0.0860 [0.067, 0.158] |
| D | 70 | 0.9000 [0.829, 0.957] | 0.9825 | 1.0000 | 0.1897 [0.127, 0.247] |
| D on the same scenarios as E | 35 | 0.8286 [0.686, 0.943] | 0.9655 | 1.0000 | 0.1426 [0.091, 0.253] |
| E | 35 | 0.8286 [0.686, 0.943] | 0.9655 | 1.0000 | 0.1469 [0.026, 0.271] |
| F | 70 | 0.9000 [0.829, 0.957] | 1.0000 | 1.0000 | 0.2019 [0.134, 0.258] |

- **Error Attribution (`dry_run`, `N=35`, Mock LLM (pipeline harness))**: LLM-Only (`N=35`) `Top-1 = 1.0`, `Top-2 = 1.0`, `Mean Tokens = 449.66`; Graph-Based (`N=35`) `Top-1 = 0.8`, `Top-2 = 1.0`, `Mean Tokens = 0.0`. Because `dry_run` directly returns the planted suspect ID, treat LLM-only numbers here as a harness check.

**Do not read these as Gemma's performance.** The mock is deterministic and exists to test the harness. They show that every metric, plot and scaling loop runs end to end. Three patterns are worth noticing for what they teach about metrics, not about the model:
- B, C, D and F have the same accuracy, so safeguards that don't change the label can't show up in accuracy. They show up in provenance integrity and conflict F1.
- Comparing D (`N=70`) to E (`N=35`) directly is apples-to-oranges; `D on the same scenarios as E` (`N=35`) matches E on accuracy (`0.8286 -> 0.8286`) and has overlapping 95% CIs on ECE (`0.1426 -> 0.1469`), so differences are **within noise**.
- D and F have higher point-estimate ECE than B because a deterministic confidence cap can make calibration look worse on this synthetic distribution, though their 95% CIs overlap (`difference within noise`). Reporting that honestly is the point of `## What Did Not Improve`.

To get real numbers, run: `python -m benchmarks.run --limit 20 --variants A B C D E F --out benchmarks/results/gemma4_live_20` (uses seeded stratified sampling across domains and scenario types, always including `loan`), then `python -m benchmarks.report --run gemma4_live_20`.

### 12.3 Lineage scaling (the graph's measurable benefit)

| Audit records | Graph index: LLM calls | No-graph LLM scan: calls | No-graph: tokens |
| ---: | ---: | ---: | ---: |
| 10 | 0 | 10 | 2,214 |
| 25 | 0 | 25 | 5,596 |
| 50 | 0 | 50 | 11,047 |
| 100 | 0 | 100 | 22,888 |

The graph index kept recall at 1.0. These figures come from the benchmark harness (dry-run). The zero-call side is true by construction, because a dictionary lookup does no LLM calls. The baseline token counts depend on the model used.

---

## 13. The Graph: Before vs. After (Honest Trade-Off)

TrustChain does **not** claim the graph saves storage. Saving nodes and edges makes each record larger (`audit_bytes_with_graph > audit_bytes_without_graph`). The payoff comes later:

1. **Attribution:** 0 tokens (graph traversal) vs. a full LLM call.
2. **Lineage:** 0 LLM calls vs. an O(N) scan as the log grows.
3. **Review:** a person can see a conflict at a glance. That is qualitative; there is no user study behind it.

**Reading the graph**

| Element | Meaning |
| --- | --- |
| Blue ellipse | Document evidence (bigger = higher reliability) |
| Teal hexagon | Code-computed check |
| Gray box | LLM reasoning step `R1, R2, ...` |
| Diamond | Decision, green >= 0.7, amber >= 0.4, red < 0.4 |
| Red dashed edge | Conflict, with a thicker border on both nodes |

---

## 14. Resource Accounting

Each decision records:
- latency per stage (retrieval, prompt build, LLM call, validation, graph, audit write)
- tokens in and out, from Ollama's `usage` field, or estimated and flagged `estimated: true`
- retries
- audit record bytes, with and without the graph
- peak memory

The UI shows a "Cost of this decision" tile. Expect the LLM call to dominate time. The audit layer (validation, graph, write) is typically a tiny fraction, which supports the claim that auditing is cheap relative to inference. Variants with longer prompts or retries cost more tokens than Variant A; the report should show that trade-off instead of hiding it.

---

## 15. UI Architecture and Design System

The app is a single Streamlit page with no sidebar. The visual layer is a token-driven design system in `ui/styles.py`, applied on top of Streamlit's widgets rather than replacing them. The goal is an audit instrument: calm, dense, readable, and explicit about state.

### 15.1 Navigation

Five top-level tabs, in task order:

1. **Guided Demo** (default)
2. **Decide**
3. **Evidence**
4. **Workspace**
5. **About**

**Workspace** nests three secondary tabs: **Documents**, **Audit ledger**, **Benchmarks**. This replaced the earlier seven top-level tabs (Guided Demo, Decide, Documents, Evidence Graph, Audit Ledger, Benchmarks, About). The reduction follows the OpenDesign hierarchy rule: reserve the primary tab row for the five jobs a user actually switches between, and group the administrative surfaces under one workspace.

The guided flow is shown as one connected five-step sequence: **Pick a case → Run live audit → Inspect the trail → Reviewer outcome → System learns**. Completed steps get a check glyph, the current step gets an accent number and underline, and upcoming steps stay muted. This uses uniform connectedness instead of five unrelated cards.

### 15.2 Design system (`ui/styles.py`)

The stylesheet is token-driven, so no widget hard-codes a colour or type size. It has thirteen sections: design tokens; canvas and base type; hero; status pills; guided-demo progress; section headers and panels; KPI tiles; decision badge and cost strip; reasoning stepper; graph legend; empty states; Streamlit widgets; motion and responsive rules.

The rules were taken from the OpenDesign repository (`https://github.com/nexu-io/open-design`). Only the guidance was consumed: the repository was sparse-cloned to inspect `craft/`, `design-systems/`, `design-templates/`, `skills/`, and `docs/`, and the app was refined directly rather than running the repository's Node application.

Tokens follow the OpenDesign craft rules used for this pass:

- **One accent.** `--tc-accent: #2C5BD6` with `--tc-accent-text: #8FB4FF` for text and focus rings. Accent is reserved for the primary action, the current step, and focus.
- **Semantic colour is reserved for state.** Success `#3DD68C`, warning `#F5B942`, danger `#FF7B7B`. Status colours never decorate neutral content.
- **Neutral ink surfaces.** Background `#0B0D12`, surface `#11151C`, raised surfaces `#161B24` / `#1D2430`. Hairline borders are `rgba(255,255,255,0.08)` and `0.16`; there is no glass blur.
- **Three-weight sans plus mono.** Inter / SF Pro for prose and controls; SF Mono for instrument labels, IDs, metrics, and tabular data. Type sizes are tokens from `0.6875rem` to `2.5rem`.
- **8-point spacing.** `--tc-gap: 8px`, `--tc-gap-lg: 24px`; radii are `6 / 10 / 14px`.
- **No decorative gradients.** The hero is a flat surface with a hairline border. There is no gradient headline, no glow, and no oversized decorative icon.
- **Explicit states.** Buttons, inputs, selects, expanders, uploaders, and tabs define hover, `:focus-visible`, active, and disabled treatments. Focus rings use the accent text colour with a 2px offset.
- **Reduced motion.** `prefers-reduced-motion: reduce` collapses animation and transition durations and disables smooth scrolling.

`.streamlit/config.toml` matches the tokens for the parts Streamlit paints before custom CSS loads: dark base, accent `#2C5BD6`, background `#0B0D12`, secondary background `#11151C`, text `#F2F5F9`, minimal toolbar, usage stats off. `ui/favicon.svg` and `ui/favicon.png` replace the default page icon.

### 15.3 Page shell, hero, and content rhythm

- The hero is now a two-column flat panel. The left column carries an eyebrow, the product name, a two-line value statement, and the `01 LLM reads · 02 Code computes · 03 Code verifies` pipeline strip. The right column is a metadata block: runtime status pill, model name, and audit-record count.
- The runtime pill is semantic: green `Ollama connected` when live, amber `Ollama offline · replay ready` when replay is the only option. It never says "live" for a replay.
- Section headers use a shared `_section(eyebrow, title, body)` helper: uppercase mono eyebrow, sentence-case title, one-line lead. Panel headers use `_panel_head(title, sub)`. This removed the one-off headings that had drifted in size and colour.
- **Streamlit widgets are no longer wrapped in raw HTML divs.** Earlier `.tc-card` wrappers around `st.*` calls broke widget layout because Streamlit mounts its own React roots. The replacement is native `st.columns(..., border=True)` and `st.container(border=True)`, which keeps widgets interactive and still gives a bordered surface.
- Labels are sentence case. Emoji feature icons and emoji checkmarks were removed; status is carried by text (`Pass`, `Fail`, `Pending`, `Overturned`) and CSS shapes (dot, hexagon, square, diamond, line, ring).

### 15.4 Decision card (`ui/decision_card.py`)

The card has four explicit states so it is never blank:

- **idle** — explains what a run will produce and offers `Run an example` when a replay is available.
- **running** — progress label and the stages being executed.
- **done** — decision badge (APPROVE / REJECT / ESCALATE), replay pill when applicable, the decision question as the headline, metadata caption, confidence gauge, KPI strip (evidence, checks passed, conflicts, missing info), cost strip (latency, tokens, audit bytes), conflict alert, reasoning stepper, code checks, and reviewer outcome.
- **error** — a readable failure message plus a retry path.

The gauge uses the shared Plotly theme and semantic bands. The KPI and cost strips use the mono type ramp, so numbers align and scan vertically. Review buttons are grouped under the reviewer outcome step. Pass/fail is text, not colour alone, so the card remains legible without colour perception.

### 15.5 Charts and evidence graphs

- `viz/theme.py` registers one Plotly template, `trustchain`, with the same ink, grid, legend, hover, and type tokens as the app. `app.py` calls `register_plotly_theme()`; `benchmarks/report.py` reuses the template and the shared `VARIANT_COLORS` palette instead of `plotly_dark` and local colour constants.
- `engine/graph_builder.py` and `viz/pyvis_render.py` use the same node palette: blue evidence, teal code checks, neutral reasoning steps, amber decision, red conflict edges, amber attribution suspects.
- The PyVis renderer was hardened for the new shell:
  - the light PyVis/Bootstrap card chrome is overridden to the app's dark surface and hairline border;
  - a deterministic `spring_layout(seed=42)` replaces live physics, so nodes do not drift out of frame between reruns;
  - `network.fit()` runs when the iframe first has a non-zero size and again when it becomes visible or resizes (hidden Streamlit tabs report `0x0`), so switching tabs no longer clips the graph;
  - node labels use a background-coloured halo so they stay readable where edges cross them.
- The graph legend uses CSS shapes rather than emoji or external icons.

### 15.6 Accessibility and interaction

- Every control has a visible keyboard focus ring; tab panels keep Streamlit's native keyboard behaviour.
- Status is never conveyed by colour alone: pills include text, decision badges include the label, and checks include `Pass` / `Fail`.
- The page is responsive at `900px`: the hero collapses to one column and metadata wraps below the title.
- Motion is limited to short fades and reduced-motion is honoured.
- Tables keep a bordered surface, mono uppercase column headers, and readable row height.

### 15.7 What changed in this refinement

| Area | Change | Files |
| --- | --- | --- |
| Design tokens | Replaced ad-hoc CSS with a 13-section token system: surfaces, accent, semantic states, type ramp, spacing, radii, focus, reduced motion | `ui/styles.py` |
| Theme bootstrap | Matched Streamlit's pre-paint palette to the tokens; minimal toolbar; page icon | `.streamlit/config.toml`, `ui/favicon.svg`, `ui/favicon.png` |
| Navigation | Seven top-level tabs reduced to five; Documents / Audit ledger / Benchmarks nested under Workspace | `app.py` |
| Hero | Flat two-column hero with eyebrow, value statement, pipeline strip, runtime/model/audit meta; removed gradient and emoji | `app.py`, `ui/styles.py` |
| Demo progress | Connected five-step bar with complete / current / upcoming states | `app.py`, `ui/styles.py` |
| Layout wrappers | Replaced broken HTML `div` cards around widgets with `st.columns(border=True)` and `st.container(border=True)` | `app.py` |
| Workspace actions | Stacked the sample-load and clear actions full-width so their labels no longer truncate in a narrow three-column row | `app.py` |
| Headings | Shared `_section` / `_panel_head` / `_status_pill` helpers; sentence-case labels | `app.py` |
| Decision card | Four explicit states, decision badge, metadata caption, KPI and cost strips, conflict alert, reasoning stepper, text Pass/Fail, themed gauge, hidden modebar | `ui/decision_card.py` |
| Reviewer outcome | Confirmed uses the success treatment; overturned uses the warning treatment, so the colour matches the meaning | `ui/decision_card.py` |
| Charts | One shared Plotly `trustchain` template and variant palette | `viz/theme.py`, `benchmarks/report.py`, `ui/decision_card.py`, `app.py` |
| Evidence graph | Dark chrome, deterministic layout, fit-on-visible, label halo; palette aligned with the app | `viz/pyvis_render.py`, `engine/graph_builder.py` |
| Copy and icons | Emoji feature icons and checkmarks removed; status shapes and text used instead | `app.py`, `ui/decision_card.py` |

### 15.8 Verification

- `./venv/bin/python -m py_compile app.py ui/styles.py ui/decision_card.py viz/theme.py viz/pyvis_render.py benchmarks/report.py engine/graph_builder.py` passes.
- Headless Chrome screenshots at `1440×1200` were taken for: home, decision-card idle state, decision-card done state (top, mid, lower), Workspace → Documents, Workspace → Audit ledger, Workspace → Benchmarks, and Evidence.
- The top-level tab selection, nested Workspace tabs, and the connected step bar render with the intended selected/unselected treatment.
- The Evidence graph fits all 18 nodes after the visibility fix; switching tabs and resizing no longer clips nodes.
- The only console noise is a PyVis-generated `Unexpected identifier 'Streamlit'` page error from the graph's embedded HTML; it does not block rendering. Streamlit's `use_container_width` deprecation warnings remain and are UI-neutral.

### 15.9 Replay and human-in-the-loop behaviour

- **Replay mode:** plays a recorded real run from `data/demo_cache/`, labelled "Replay of a recorded real run". Created by `python -m demo.record_cache`. A replay is never presented as live.
- **Human in the loop:** extracted applicant facts can be edited and the case re-run from the same card.

---

## 16. Limitations (and How to Say Them Honestly)

1. **Small N.** 70 scenarios (35 per split) gives wide 95% CIs, around 20 points.
2. **Synthetic, rule-derived labels.** Loan labels come from the same rules logic the hybrid variant uses, so the benchmark measures how well a variant reads and applies rules, not real borrower outcomes. This also biases it toward Variant F.
3. **Heuristic confidence.** The 0.65 and 0.60 caps and the 0.05 missing-info penalty are safety heuristics, not calibrated probabilities.
4. **Circular attribution.** LLM-only attribution uses the model that made the decision.
5. **No ground truth for inputs.** The system trusts declared reliabilities and text. Bad documents produce a well-audited bad decision.
6. **Not legal compliance.** Outputs are not FCRA/ECOA adverse-action notices.
7. **Feedback delay and bias.** Real loan outcomes take months, and reviewer feedback can encode bias.
8. **No OCR.** Scanned PDFs are rejected.
9. **Mock vs live.** Only the live runs say anything about Gemma.

---

## 17. Study Questions (24) and Answers

1. Why does TrustChain separate "LLM reads" from "code computes"?
2. What two conditions must hold in `verify_rule_against_chunk()` before a rule is accepted?
3. Where do rules that fail quote verification go?
4. Compute DTI and LTV for L2 (income 5000, debt 2100, loan 300000, property 400000). Why do v1 and v2 disagree?
5. How is L5 handled when the form says $9,000 and the payslip $5,200?
6. Why does L4 become `ESCALATE` even though the declared figures look healthy?
7. The LLM says `REJECT` for L2 but code says `APPROVE`. What happens?
8. Why are applicant reasons generated from templates?
9. Why is TrustChain not plain RAG?
10. How does the retriever stop an older policy version from vanishing from top-k?
11. Why is `f"{domain}:{decision_label}"` a better category key than the first three words of the decision?
12. How is Beta source reliability different from fine-tuning Gemma?
13. Why must the hallucinated-ID count be recorded before the overwrite step?
14. Explain Brier score, ECE and AUROC in one sentence each.
15. Why does storing the graph make records larger, and where does it pay off?
16. Contrast `impact_of_source()` with the LLM scan baseline as the log grows from 10 to 100 records.
17. Why are `calibration_split` and `eval_split` kept separate for Variant E?
18. Why does the Decision Card have four explicit states?
19. The 70-scenario table shows B, C, D and F with equal accuracy. Does that mean the safeguards do nothing?
20. Why is the README's 70-scenario ablation table not evidence of Gemma's accuracy?
21. After one overturned `loan:APPROVE` decision, why does re-running L2 change confidence only slightly?
22. A Beta source starts at (2, 2) and is blamed once. What is its posterior and effective reliability if declared reliability is 0.65?
23. Variant A has accuracy 0.80 and macro-F1 0.60. What does the gap suggest?
24. Why is it wrong to say "TrustChain proves the decision is correct"?

### Answers

1. LLMs are unreliable at exact arithmetic and strict comparisons. Code is deterministic there, while the LLM handles unstructured text and narrative.
2. The whitespace-normalised quote must be a substring of the cited chunk, and the claimed number must appear inside the quote.
3. They are stored in `audit_record["rejected_rules"]` with a reason.
4. DTI = 2100/5000 = 42.0%, LTV = 300000/400000 = 75.0%. v1 allows 40% (fail), v2 allows 45% (pass).
5. The gap is 73.1%, above 10%, so a code-detected conflict is emitted, the payslip is trusted, DTI = 2500/5200 = 48.1%, and the result is `REJECT`.
6. Required proof of income is missing, which triggers deterministic escalation to a human.
7. Code keeps `APPROVE`, sets `llm_disagreement`, and caps confidence at 0.60.
8. Templates give exact numbers and consistent wording with no hallucination risk, plus a decision-support disclaimer.
9. Retrieval only supplies evidence. The product is provenance enforcement, rule checks, conflict handling, the audit trail and learning.
10. It groups chunks by filename stem and always retains the oldest and newest.
11. It avoids splitting equivalent decisions across different phrasings.
12. Beta counts live in an external JSON file and change how trusted a source is. Gemma's weights never change.
13. Otherwise the drop would hide how often the raw model hallucinated.
14. Brier is mean squared probability error. ECE is the average confidence-versus-accuracy gap across bins. AUROC is the chance a correct decision outranks a wrong one by confidence.
15. Serialising nodes and edges adds bytes. It pays off in 0-token attribution and 0-call lineage lookups.
16. The index stays at 0 LLM calls. The scan grows linearly (10 to 100 calls, about 2,200 to 22,900 tokens in the harness).
17. Fitting calibration on the evaluation data would leak outcomes and overstate performance.
18. So the card is never blank before a run, during a run, after a rerun, or on an error.
19. No. Safeguards that fix provenance or flag conflicts do not change the label, so they appear in provenance integrity and conflict F1, not accuracy.
20. It was produced with a deterministic mock LLM to test the harness, not by running Gemma.
21. The stored value has only 30% weight in the blend, so 0.7(0.55)+0.3(0.56) is about 0.553. Repeated outcomes compound.
22. Posterior = 2/5 = 0.40. Effective = 0.6(0.65) + 0.4(0.40) = 0.55.
23. At least one class (probably `ESCALATE`) is being predicted poorly. Check the confusion matrix to confirm.
24. The LLM's internal reasoning cannot be verified. The system makes the cited evidence, checks and conflicts inspectable, and a human remains accountable.

---

## 18. Hands-On Exercises (12)

1. **Edit facts live.** In Guided Demo, open L2, raise monthly debt from 2100 to 2400 (48%), and confirm the label flips to `REJECT`.
2. **Conditional DTI.** Set debt 2400 and score 730. Confirm v2's 50% limit applies and the case is approved.
3. **Break quote verification.** Write a test passing a paraphrased quote to `verify_rule_against_chunk()` and confirm it lands in `rejected_rules`.
4. **Add a rule.** Add a `min_down_payment_pct` metric to `rules/schemas.py`, `rules/extract.py` and `rules/engine.py`.
5. **Family preservation.** Upload both lending policies in Documents and retrieve at `k=2`.
6. **Compare attribution.** Overturn L5 and compare graph-based and LLM-only tokens and time.
7. **Lineage scaling.** Run `python -m benchmarks.run --dry-run` and inspect `lineage_scaling` in `metrics.json`.
8. **New conflict policy.** Add `CONFLICT_POLICY="require_manual"` that returns `ESCALATE` whenever versions disagree.
9. **Two models.** Pull `llama3.1`, run the benchmark with `--model llama3.1`, and compare against `gemma4` with `python -m benchmarks.report --run <r1> --compare <r2>`.
10. **Graph size.** Add a test asserting `audit_bytes_with_graph > audit_bytes_without_graph`.
11. **Investigate L1.** Open the audit record for L1 and explain exactly why a clean approval scored 0.60.
12. **Live vs mock.** Run the live benchmark for Variants A to F and write a paragraph comparing it with the dry-run table, noting where they disagree.

---

## 19. Cheat-Sheet

- **Core split:** LLM reads (`rules/extract.py`), code verifies quotes, code computes (`rules/engine.py`), code resolves (`rules/resolve.py`), LLM explains (`engine/decision.py`).
- **Ratios:** DTI = debt / income x 100. LTV = loan / property x 100.
- **Caps and penalties:** policy or discrepancy conflict 0.65, LLM/code disagreement 0.60, missing info 0.05 per item (max 0.15).
- **Learning formulas:** EMA `new = 0.8*old + 0.2*target` (start 0.7). Beta `(2,2)` start, effective `0.6*declared + 0.4*posterior`. Blend `0.7*llm + 0.3*stored`.
- **Graph colours:** blue ellipse = evidence, teal hexagon = code check, gray box = reasoning, red dashed = conflict, diamond = decision.
- **Key live numbers:** loan demo 5/5 labels correct. S1 1.00, S2 0.60. Variant A live N=20: acc 0.80, F1 0.60, ECE 0.20, 14.89 s.
- **Key honesty point:** the 70-scenario ablation table is mock-LLM, not Gemma.
- **Commands:**
  - `pytest -v`
  - `streamlit run app.py`
  - `python test_loan_demo.py`
  - `python test_phase1.py`
  - `python -m demo.record_cache`
  - `python -m benchmarks.generate_dataset --seed 42`
  - `python -m benchmarks.run --dry-run`
  - `python -m benchmarks.run --limit 20 --variants A B C D E F --out benchmarks/results/gemma4_live_20`
  - `python -m benchmarks.report --run <run_id>`