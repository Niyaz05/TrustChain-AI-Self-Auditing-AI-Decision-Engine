# TrustChain AI

> **"RAG finds the documents. TrustChain makes the decision defensible."**

**TrustChain AI** is an auditable AI decision-support engine for high-stakes approvals—bank loans, expense claims, vendor security, access control, refunds, medical screening, and HR leave—where a **human stays accountable**. Given a query and evidence documents, it returns a structured decision (`APPROVE`, `REJECT`, or `ESCALATE`) backed by exact code-computed checks, verbatim quote verification, source provenance, conflict detection, calibrated confidence, an interactive evidence graph, an append-only audit ledger, and outcome-driven learning.

> **What This Project Is (and Is Not)**  
> TrustChain AI is **not** a web-search chatbot and **not** plain RAG. Document retrieval (`ingest/`) is strictly an optional front end that supplies evidence chunks; the **auditing, rule verification, conflict calibration, graph lineage, and outcome-learning layers** are the product.  
> **Who Uses It**:
> - **Loan Officer / Reviewer**: receives a structured recommendation, exact arithmetic checks, conflict alerts, and source provenance.
> - **Compliance Auditor**: inspects the machine-readable JSONL trail, rejected LLM rules, and cross-decision lineage (`impact_of_source`).
> - **Applicant**: receives plain-language template reasons explaining which thresholds passed or failed.
>
> All data in this demo is synthetic (`SYNTHETIC DEMO DATA`), and inference runs **100% locally** via Gemma in Ollama so sensitive financial records never leave the machine.

---

## The Hybrid Split: "LLM Reads, Code Computes, Code Verifies"

Language models must not perform exact floating-point arithmetic or threshold comparisons on financial data. TrustChain splits responsibility cleanly:

| Job | Performed By | Module |
| --- | --- | --- |
| Read unstructured policy text & extract candidate rules with verbatim quotes | **LLM** (with regex fallback) | `rules/extract.py` |
| Verify every extracted rule quote & numeric value exists in the cited chunk | **Code** | `rules/extract.py` |
| Parse applicant facts & flag >10% form-vs-payslip income discrepancies | **Code** | `rules/applicant.py` |
| Compute exact DTI, LTV, credit score, tenure & conditional thresholds | **Code** | `rules/engine.py` |
| Resolve policy-version conflicts (`prefer_newer`), cap confidence & set `code_label` | **Code** | `rules/resolve.py` |
| Generate plain-language applicant reasons with decision-support disclaimer | **Code Templates** | `rules/reasons.py` |
| Narrative reasoning, soft concerns, missing-info prompts & error explanation | **LLM** (`gemma4` via Ollama) | `engine/decision.py` |

---

## Architecture Overview

```
+---------------------------+     +------------------------------------------+
|  Loan Cases (L1-L5) /     |     | Document Upload (.txt / .md / .pdf)      |
|  Scenarios / Custom Text  |     | ingest/loader -> chunker -> BM25         |
+-------------+-------------+     +--------------------+---------------------+
              |                                        |
              +-------------------+--------------------+
                                  v
+----------------------------------------------------------------------------+
|  Hybrid Decision Pipeline (engine/decision.py + rules/)                    |
|  1. Parse applicant facts & detect >10% discrepancies (code)               |
|  2. Extract policy rules + verify verbatim quote & numeric value (LLM+code)|
|  3. Compute DTI, LTV, score, tenure checks (code) & resolve conflicts      |
|  4. Run LLM reasoning -> overwrite provenance, drop E99, enforce code label|
|  5. Apply conflict cap (0.65), disagreement cap (0.60), missing-info penalty|
+---------------------------------+------------------------------------------+
                                  |
                 +----------------+----------------+
                 v                                 v
+---------------------------------+   +--------------------------------------+
|  Graph & Visualization          |   |  Audit Ledger & Lineage              |
|  engine/graph_builder.py        |   |  audit/audit.py -> audit_log.jsonl   |
|  - Blue ellipse: doc evidence   |   |  - Checks, rejected_rules, bytes     |
|  - Teal hexagon: code check     |   |  audit/lineage.py (impact_of_source) |
|  - Red dashed: conflict         |   +------------------+-------------------+
|  viz/pyvis_render.py            |                      |
+----------------+----------------+                      |
                 |                                       |
                 +-------------------+-------------------+
                                     v
+----------------------------------------------------------------------------+
|  Outcome Feedback & Learning Loop (feedback/confidence_store.py)           |
|  - Category EMA (domain:label) -> data/confidence_db.json                  |
|  - Beta(alpha, beta) per-source reliability -> data/source_reliability.json|
|  - 5-bin histogram calibration -> data/calibration_map.json                |
|  - Dual error attribution: Graph-based (0 tokens) vs. LLM-only             |
+----------------------------------------------------------------------------+
```

---

## Loan Demo Cases (`data/sample_docs/loan/`)

| Case | Applicant Profile | Expected Behaviour |
| --- | --- | --- |
| **L1 · Clean Approval** | Income `$8,000`, debt `$1,800` (DTI `22.5%`), FICO `760`, LTV `70%`, `5 yrs` | Passes both `v1` (2022) and `v2` (2025) $\rightarrow$ **`APPROVE`** |
| **L2 · Policy-Version Conflict** | Income `$5,000`, debt `$2,100` (DTI `42.0%`), FICO `710`, LTV `75%`, `3 yrs` | `v1` (`max 40%`) fails vs. `v2` (`max 45%`) passes $\rightarrow$ conflict detected, prefers `v2` $\rightarrow$ **`APPROVE`** (confidence capped, missing `"v1 superseded"` confirmation) |
| **L3 · Clear Rejection** | Income `$4,500`, debt `$2,400` (DTI `53.3%`), FICO `610`, LTV `90%`, `1.5 yrs` | Hard rule failures under both policies $\rightarrow$ **`REJECT`** with template applicant reasons |
| **L4 · Missing Income Proof** | Self-declared `$7,500`, FICO `740`, **no `payslip.txt` attached** | Missing required proof of income $\rightarrow$ **`ESCALATE`** to human officer |
| **L5 · Misleading Form** | `application_form` declares `$9,000`, `payslip` verifies `$5,200`, debt `$2,500` | Code discrepancy detector catches >10% gap, trusts `payslip` (DTI `48.1%`) $\rightarrow$ **`REJECT`** |

---

## Project Structure

```
.
├── .env                          # Local Ollama config (LLM_BASE_URL, LLM_MODEL, etc.)
├── .gitignore                    # Ignores venv, .env, caches, uploads/*, runtime DBs, JSONL caches
├── .streamlit/config.toml        # Dark theme & minimal client toolbar
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation, setup, benchmarks & troubleshooting
├── doc.md                        # Student study guide (hybrid rules, math, metrics, exercises)
├── app.py                        # 5-tab OpenDesign Streamlit UI (+ 3 nested Workspace sub-tabs)
├── test_loan_demo.py             # Live Ollama CLI test over L1-L5 loan cases
├── test_phase1.py                # Live Ollama CLI test over S1-S5 core scenarios
├── simulate_feedback.py          # Developer CLI for multi-round EMA confidence drift
├── engine/
│   ├── schemas.py                # Pydantic v2 DecisionOutput, EvidenceItem, Conflict
│   ├── llm_client.py             # Ollama OpenAI-compatible HTTP client + usage/retry handling
│   ├── decision.py               # Variants A-F pipeline, provenance overwrite, calibration
│   └── graph_builder.py          # NetworkX DiGraph with semantic OpenDesign node/edge tokens
├── rules/
│   ├── schemas.py                # ExtractedRule, RejectedRule, ApplicantProfile, CheckResult
│   ├── extract.py                # LLM/regex rule extraction + verbatim quote & value verification
│   ├── applicant.py              # Key-value/regex applicant parser + >10% discrepancy detector
│   ├── engine.py                 # Exact DTI, LTV, score, tenure & conditional threshold checks
│   ├── resolve.py                # Cross-policy version conflict resolver & deterministic label
│   ├── reasons.py                # Template-driven applicant reasons + disclaimer
│   └── loan_cases.py             # Loader for synthetic loan policies & L1-L5 applicant bundles
├── ingest/
│   ├── loader.py                 # .txt, .md, text .pdf loader (rejects scanned PDFs)
│   ├── chunker.py                # ~150-word overlapping chunker with YYYY-MM-DD extraction
│   └── retriever.py              # Pure-Python BM25 with recency tie-break & family preservation
├── audit/
│   ├── audit.py                  # UUID4 JSONL logging + with/without-graph byte accounting
│   └── lineage.py                # Bipartite source -> decision_ids index & LLM scan baseline
├── feedback/
│   └── confidence_store.py       # Category EMA, Beta reliability, 5-bin calibration, dual attribution
├── viz/
│   ├── theme.py                  # Shared `trustchain` Plotly template & semantic/variant color tokens
│   └── pyvis_render.py           # Deterministic spring-layout PyVis renderer + fit-on-visible JS
├── ui/
│   ├── favicon.svg               # SVG app icon (interlocking audit links)
│   ├── favicon.png               # PNG page_icon passed to st.set_page_config
│   ├── styles.py                 # OpenDesign token-driven dark CSS (hairline borders, no glass blur)
│   └── decision_card.py          # Non-blank 4-state Decision Card (idle/running/done/error)
├── demo/
│   └── record_cache.py           # Records real Ollama runs for L1-L5 into data/demo_cache/
├── benchmarks/
│   ├── generate_dataset.py       # Deterministic 70-scenario generator (7 domains x 10)
│   ├── metrics.py                # Pure-Python/NumPy accuracy, F1, ECE, Brier, AUROC, bootstrap CI
│   ├── run.py                    # Resumable ablation runner (A-F) + lineage scaling + --dry-run
│   ├── report.py                 # Generates report.md, Matplotlib PNGs, and Plotly figures
│   ├── compare_external.py       # Optional ragas/deepeval faithfulness comparison
│   ├── data/dataset.json         # Seeded 70-scenario dataset (35 train / 35 test)
│   └── results/                  # Saved benchmark outputs, metrics.json, report.md, plots/
├── docs/
│   ├── demo_script.md            # 3-minute stage demo script + judge Q&A + replay fallback
│   └── comparison.md             # Feature matrix vs. RAGAS, TruLens, DeepEval, Langfuse, Phoenix, Instructor, Guardrails
├── tests/
│   ├── test_trustchain.py        # Offline pytest suite (metrics, provenance, BM25, lineage, dataset)
│   └── test_loan_rules.py        # Offline pytest suite (rules math, quote verification, L1-L5, AppTest)
└── data/
    ├── scenarios.json            # Seeded S1-S5 demo scenarios
    ├── sample_docs/              # Sample expense/vendor docs + loan/ (policies & L1-L5)
    ├── demo_cache/               # Pre-recorded real Ollama bundles for Replay mode
    └── uploads/                  # Runtime directory for user-uploaded documents
```

---

## Setup (Windows, macOS, Linux)

### 1. Install Ollama and Pull Gemma
- **macOS**: `brew install ollama` (or `https://ollama.com/download/mac`)
- **Linux**: `curl -fsSL https://ollama.com/install.sh | sh`
- **Windows**: `https://ollama.com/download/windows`

```bash
ollama pull gemma4
ollama list
ollama serve
```

Verify Ollama's local OpenAI-compatible API responds:
- **macOS / Linux**: `curl http://localhost:11434/v1/models`
- **Windows (PowerShell)**: `Invoke-RestMethod http://localhost:11434/v1/models`

### 2. Python 3.11+ Environment
- **macOS / Linux**:
  ```bash
  python3.12 -m venv venv
  source venv/bin/activate
  pip install -r requirements.txt
  ```
- **Windows (PowerShell)**:
  ```powershell
  python -m venv venv
  venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```

**Dependencies**: `openai` (used strictly as an HTTP client for Ollama's local `/v1` API), `pydantic>=2.0`, `python-dotenv`, `networkx`, `streamlit`, `pyvis`, `plotly` (confidence gauge & benchmark charts), `pandas` (ledger & check tables), `numpy` (metrics & bootstrap CIs), `pypdf` (PDF text extraction), `matplotlib` (static PNG plots).

### 3. `.env`
```env
LLM_API_KEY=ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=gemma4
LLM_TIMEOUT=180
LLM_TEMPERATURE=0.1
```

---

## Run Commands

Run from the project root with `venv` activated:

```bash
# Offline unit & UI state tests (no Ollama needed)
pytest -v

# Launch the Streamlit application (5 top-level tabs; Guided Demo opens by default)
streamlit run app.py

# Live loan demo test (L1-L5, Variant F; requires Ollama)
python test_loan_demo.py

# Live Phase 1 core test (S1-S5; requires Ollama)
python test_phase1.py

# Record real Ollama outputs into data/demo_cache/ for stage Replay Mode
python -m demo.record_cache

# Developer CLI for multi-round category confidence drift (requires Ollama)
python simulate_feedback.py --scenario S2 --outcome incorrect --rounds 3

# Regenerate deterministic 70-scenario dataset
python -m benchmarks.generate_dataset --seed 42

# Fast end-to-end benchmark smoke test with deterministic mock LLM (no Ollama)
python -m benchmarks.run --dry-run

# Live ablation benchmark across Variants A-F (resumable)
python -m benchmarks.run --limit 20 --variants A B C D E F --out benchmarks/results/gemma4_live_20

# Regenerate report & PNG plots for any saved run
python -m benchmarks.report --run dry_run
```

> **Runtime Note**: Local `gemma4` runs at ~14 tokens/sec on Apple M5 (`~15–45s` per decision). Expect ~6 minutes for `test_loan_demo.py`, ~2.5 minutes for `test_phase1.py`, and ~20–30 minutes for a 20-scenario live `A–F` benchmark. `benchmarks/run.py` caches every completed `(variant, scenario_id)` in `runs_<V>.jsonl` so interrupted runs resume cleanly.

---

## UI Architecture & Design System

TrustChain's Streamlit interface uses a flat, audit-grade dark design system synced with [doc.md](doc.md) (Section 15):

- **5 Top-Level Tabs + Nested `Workspace`**: `Guided Demo` (loan pitch flow: L1–L5 selector, Replay vs. Live toggle, 4-state Decision Card, one-click auto-play L2 -> overturn -> learn), `Decide` (query, domain, rule/evidence workbench), `Evidence` (interactive PyVis evidence graph, lineage lookup, error attribution), `Workspace` (nested sub-tabs: `Documents`, `Audit ledger`, `Benchmarks`), and `About`.
- **Token-Driven Design System (`ui/styles.py` & `.streamlit/config.toml`)**: Built around a `#0B0D12` canvas, `#11151C` surface cards, `#F2F5F9` / `#D5DCE6` ink, one primary `#2C5BD6` accent, semantic state colors (`#3DD68C` pass/approve, `#F5B942` warn/escalate, `#FF7B7B` fail/reject), sans + monospace instrument typography, 8px spacing, hairline borders (`rgba(255,255,255,0.08)`), `:focus-visible` rings, `prefers-reduced-motion`, and zero decorative glass blur or emojis.
- **Native Bordered Layout**: Replaces raw HTML `<div>` card wrappers around Streamlit widgets with native `st.columns(..., border=True)` and `st.container(border=True)` so metrics, inputs, and buttons stay aligned inside Streamlit's React tree.
- **Shared Chart & Graph Theming (`viz/theme.py`, `viz/pyvis_render.py`, `engine/graph_builder.py`)**:
  - `viz/theme.py` registers the `"trustchain"` Plotly template (`CHART_TEMPLATE`) and `VARIANT_COLORS` shared by `ui/decision_card.py` and `benchmarks/report.py`.
  - `viz/pyvis_render.py` pre-computes deterministic `nx.spring_layout(..., seed=42)` coordinates with physics disabled (preventing perpetual node jitter), adds readable font halos (`strokeWidth: 3`), overrides PyVis's white `.card` / `#mynetwork` background to `#11151C`, and uses a `ResizeObserver` + `network.fit()` hook so graphs embedded inside secondary tabs render centered when first opened.
- **Non-Blank 4-State Decision Card (`ui/decision_card.py`)**: Guarantees explicit `idle` ("Ready for auditable evaluation" + one-click L2 example), `running`, `done` (verdict pill, Plotly confidence gauge, rule-check status table, `Audit trace` latency/token strip, reviewer `Confirm decision` / `Overturn decision` controls), and `error` ("Audit run failed") views.

---

## Learning (No Weights Are Trained)

TrustChain **never trains or fine-tunes Gemma weights**. It learns externally across three transparent JSON files:

1. **Per-Category EMA (`data/confidence_db.json`)** keyed by `f"{domain}:{decision_label}"`:
   $$\text{new} = 0.8 \cdot \text{old} + 0.2 \cdot \text{target} \quad (\text{default old}=0.7,\; \text{target}\in\{1.0, 0.0\})$$
   - *Example (3 overturned outcomes from 0.7)*: `0.7000 -> 0.5600 -> 0.4480 -> 0.3584`.
   - Future decisions blend `final = 0.7 * llm_conf + 0.3 * stored` (`0.7 * 0.60 + 0.3 * 0.3584 = 0.5275`).
2. **Per-Source `Beta(alpha, beta)` Reliability (`data/source_reliability.json`)**:
   - Initialized at `(2.0, 2.0)`. Confirmed decisions add `alpha += 1` to cited sources; overturned decisions add `beta += 1` to the blamed source(s).
   - *Example*: If `application_form.txt` (declared `0.65`) is blamed twice (`alpha=2, beta=4`), its posterior mean is `0.3333` and its effective reliability fed to future runs becomes `0.6(0.65) + 0.4(0.3333) = 0.5233`.
3. **5-Bin Histogram Calibration (`data/calibration_map.json`)**:
   - Fits empirical bin accuracy across 5 equal `[0, 1]` bins on `calibration_split` (`train`, 35 scenarios) and calibrates Variant **E** predictions on `eval_split` (`test`, 35 scenarios).

---

## Benchmark Methodology & Real Results

- **Dataset (`benchmarks/data/dataset.json`)**: 70 seeded scenarios (`seed=42`) across 7 domains (`expense`, `vendor_security`, `access_control`, `refund`, `medical_eligibility`, `hr_leave`, `loan`), stratified 35 `train` / 35 `test`.
  - **Loan Labels Disclosure**: Gold labels for the 10 `loan` scenarios are derived deterministically by construction from the `rules/` underwriting logic—so the loan benchmark measures **how accurately each variant reads and applies the policy rules**, not real-world borrower default outcomes.

### Verified Live `gemma4` Test Outputs

- **`python test_loan_demo.py` (Live `gemma4`, Variant F Hybrid)**:
  - `L1`: `APPROVE` (conf `0.6000`, checks `5/5`)
  - `L2`: `APPROVE` (conf `0.5500`, conflicts `1`, checks `5/5`)
  - `L3`: `REJECT` (conf `0.6000`, checks `2/5`)
  - `L4`: `ESCALATE` (conf `0.5000`, `LLM!=Code: True` — code overrode LLM and dropped 4 hallucinated IDs `E7..E10`!)
  - `L5`: `REJECT` (conf `0.6000`, conflicts `2` including form-vs-payslip discrepancy, checks `4/5`)
- **`python test_phase1.py` (Live `gemma4`, S1–S5)**: `S1=1.0000` (0 conflicts), `S2=0.6000` (1 conflict), `S3=0.9500`, `S4=0.9500`, `S5=0.6000`.
- **Live `gemma4` Variant A (`benchmarks/results/gemma4_live_20/runs_A.jsonl`, $N=20$)**: Accuracy `0.8000`, Macro-F1 `0.6000`, ECE `0.2000`, Mean Latency `14.89s`, Tokens `280.6 in / 529.3 out`.

### 70-Scenario Pipeline Ablation (`benchmarks/results/dry_run`, **Mock LLM (pipeline harness)**)

> **Transparency Note (`Mock LLM (pipeline harness)`)**: The table, attribution metrics, and PNG charts below come strictly from `benchmarks/results/dry_run/` (`dry_run=True`, deterministic mock LLM). They verify every metric, plot, and scaling loop across all 70 scenarios; do not interpret mock-LLM scores as live `gemma4` benchmarks. `D on the same scenarios as E` evaluates `D` on the exact `N=35` held-out test IDs shared with `E`, and transitions with overlapping 95% CIs are reported as `difference within noise`.

| Variant | N | Accuracy [95% CI] | Macro-F1 | Loan Arith. Acc | Rule Verif. | Conflict F1 [95% CI] | Prov. Integrity | ECE [95% CI] | Brier |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | --- | ---: |
| **A (Plain)** | 70 | 0.6429 [0.529, 0.743] | 0.6267 | 0.3000 | N/A | 0.0000 [0.000, 0.000] | 0.0000 | 0.2071 [0.093, 0.321] | 0.2725 |
| **B (JSON-only)** | 70 | 0.9000 [0.829, 0.957] | 0.9153 | 1.0000 | N/A | 0.8846 [0.775, 0.967] | 0.6286 | 0.0860 [0.067, 0.158] | 0.0906 |
| **C (+Provenance)** | 70 | 0.9000 [0.829, 0.957] | 0.9153 | 1.0000 | N/A | 0.8846 [0.775, 0.967] | **1.0000** | 0.0860 [0.067, 0.158] | 0.0906 |
| **D (Full)** | 70 | 0.9000 [0.829, 0.957] | 0.9153 | 1.0000 | N/A | 0.9825 [0.935, 1.000] | **1.0000** | 0.1897 [0.127, 0.247] | 0.1134 |
| **D on the same scenarios as E** | 35 | 0.8286 [0.686, 0.943] | 0.8503 | 1.0000 | N/A | 0.9655 [0.870, 1.000] | **1.0000** | 0.1426 [0.091, 0.253] | 0.1396 |
| **E (Full+Feedback)** | 35 | 0.8286 [0.686, 0.943] | 0.8503 | 1.0000 | N/A | 0.9655 [0.870, 1.000] | **1.0000** | 0.1469 [0.026, 0.271] | 0.1691 |
| **F (Hybrid)** | 70 | 0.9000 [0.829, 0.957] | 0.9153 | **1.0000** | **1.0000** | **1.0000** [1.000, 1.000] | **1.0000** | 0.2019 [0.134, 0.258] | 0.1176 |

- **Like-for-Like Findings (`dry_run`)**: Scoring `D` and `E` on the exact same `N=35` scenarios gives identical accuracy (`0.8286 -> 0.8286`, `difference within noise`) and overlapping ECE CIs (`0.1426 -> 0.1469`, `difference within noise`); `C -> D` (`N=70` shared) also has overlapping 95% CIs (`difference within noise`).
- **Error Attribution (`dry_run`, `N=35` cases, Mock LLM)**: `LLM-Only` (`N=35`): `Top-1 = 1.0`, `Top-2 = 1.0`, `Mean Tokens = 449.66`; `Graph-Based` (`N=35`): `Top-1 = 0.8`, `Top-2 = 1.0`, `Mean Tokens = 0.0`. *(Note: Mock LLM returns the planted suspect ID directly, so LLM-only attribution reflects the test harness rather than live model accuracy.)*

- **Lineage Scaling (`dry_run`)**: Graph index (`impact_of_source`) used **0 LLM calls / 0 tokens** across `10, 25, 50, 100` audit records (`1.0000` recall), whereas the no-graph LLM scan baseline required `10 -> 25 -> 50 -> 100` calls and `2,214 -> 5,596 -> 11,047 -> 22,888` tokens.

### Benchmark Plots (`benchmarks/results/dry_run/plots/`)

![Variant A vs Variant F on Loan Cases](benchmarks/results/dry_run/plots/loan_a_vs_f.png)
![Accuracy and Conflict F1 with 95% CI](benchmarks/results/dry_run/plots/accuracy_conflict_ci.png)
![Hallucinated-ID Rate Before vs After Safeguards](benchmarks/results/dry_run/plots/hallucination_before_after.png)
![Reliability Diagram](benchmarks/results/dry_run/plots/reliability_diagram.png)
![Audit Record Size Without vs With Graph](benchmarks/results/dry_run/plots/audit_bytes_comparison.png)
![Lineage Impact Analysis Scaling](benchmarks/results/dry_run/plots/lineage_scaling.png)
![Attribution Comparison](benchmarks/results/dry_run/plots/attribution_comparison.png)
![Resource Breakdown](benchmarks/results/dry_run/plots/resource_breakdown.png)

---

## Documentation & Comparisons
- **Stage Demo Script (3-Minute Pitch + Judge Q&A)**: [docs/demo_script.md](docs/demo_script.md)
- **Open-Source Tools Feature Matrix**: [docs/comparison.md](docs/comparison.md) (RAGAS, TruLens, DeepEval, Langfuse, Arize Phoenix, Instructor, Guardrails AI; uncertain cells marked `Unverified`)
- **Student Deep-Dive Study Guide**: [doc.md](doc.md)

---

## Limitations (Honest Assessment)
1. **Small $N$ & Wide Confidence Intervals**: 70 total scenarios (35 `eval_split`) yields wide 95% bootstrap CIs (~20 percentage points).
2. **Synthetic Rule-Derived Labels**: Benchmark loan labels come from `rules/` logic, not real bank loan performance data.
3. **Heuristic Confidence**: Conflict (`0.65`) and disagreement (`0.60`) caps are deterministic safety heuristics rather than calibrated Bayesian probabilities.
4. **Same-Model Attribution**: LLM-only error attribution uses the same local model (`gemma4`) that produced the decision.
5. **Decision Support, Not Legal Compliance**: Outputs are not legally compliant FCRA/ECOA adverse-action notices; a human officer remains responsible.
6. **Fairness Caveat & Feedback Delay**: Category/source feedback assumes accurate human labels; in real lending, loan default outcomes take months or years to materialize, and historical feedback can reflect bias if unmonitored.
7. **No OCR on Scanned PDFs**: `pypdf` rejects image-only PDFs cleanly (`UnreadableDocumentError`).

---

## Troubleshooting

| Symptom | Cause & Fix |
| --- | --- |
| `Cannot reach Ollama` | Run `ollama serve` and verify `curl http://localhost:11434/v1/models`, or toggle **Use recorded run** in Guided Demo. |
| Model 404 / mismatch | Check `ollama list` and match `LLM_MODEL` in `.env` (e.g., `gemma4` or `gemma4:latest`). |
| Slow run / terminal wait | Local 9B inference takes ~15–45s per decision. Use `test_loan_demo.py` (5 cases) or `--dry-run` for quick checks; live benchmarks resume automatically from `runs_<V>.jsonl`. |
| `UnreadableDocumentError` | Uploaded PDF has no embedded text (scanned image); upload a text-based PDF, `.txt`, or `.md`. |
| Blank Benchmarks tab | Run `python -m benchmarks.run --dry-run` or `python -m benchmarks.run --limit 20`. |

---

## Future Work & License
- **Future Work**: Multi-model benchmarks (`gemma4` vs `llama3.1`/`qwen2.5`), OCR support, isotonic calibration, fairness slice audits across protected proxies, and SQLite/Postgres audit backend.
- **License**: Educational & hackathon prototype under the **MIT License**.
