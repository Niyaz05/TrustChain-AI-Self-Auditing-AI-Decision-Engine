# TrustChain AI

**TrustChain AI** is an **auditable AI decision engine** powered by local Gemma via Ollama. Given a query plus evidence, it returns a structured decision (`APPROVE`, `REJECT`, or `ESCALATE`) backed by source provenance, conflict detection, calibrated confidence, missing-information tracking, an interactive evidence graph, an append-only JSONL audit ledger, and outcome-driven reliability learning with error attribution.

> **What This Project Is (and Is Not)**:  
> TrustChain AI is **not** a web-search chatbot and **not** plain RAG. Local BM25 retrieval (`ingest/`) is strictly an optional front end that supplies evidence chunks; the **auditing, provenance enforcement, conflict calibration, graph lineage, and learning layers** are the core product.

---

## Key Features

- **Provenance Grounding & Hallucination Filtering**: Overwrites every returned evidence item's `source`, `reliability`, and `timestamp` from the authoritative context after the LLM responds, dropping any fabricated IDs (`E99`) and logging pre-safeguard hallucination rates.
- **Deterministic Conflict & Calibration Safety Nets**: Prompts for contradictory rules across document versions, backs them up with a deterministic version-conflict detector, caps confidence at `0.65` on conflicts, and subtracts bounded penalties (`0.05` per gap, max `0.15`) for missing information.
- **Document Upload & Version-Aware BM25 (`ingest/`)**: Loads `.txt`, `.md`, and text-based `.pdf` files (`pypdf`), extracts `YYYY-MM-DD` dates, chunks with `source=<filename>#p<page>`, and runs pure-Python BM25 that preserves both the newest and oldest version of any document family.
- **Evidence Graph, Dual Attribution & Cross-Decision Lineage**: Builds a NetworkX `DiGraph` rendered via dark-themed PyVis (`viz/pyvis_render.py`). Powers both **graph-based error attribution** (0 LLM tokens) and **$O(1)$ cross-decision lineage** (`audit/lineage.py`: `impact_of_source`).
- **Outcome Learning Without Weight Training**: Updates per-category EMA (`domain:decision_label`), `Beta(alpha, beta)` per-source reliability (`data/source_reliability.json`), and a 5-bin histogram calibration map (`data/calibration_map.json`).
- **60-Scenario Benchmark & Ablation Suite (`benchmarks/`)**: Evaluates Variants **A** (Plain) $\rightarrow$ **B** (JSON-only) $\rightarrow$ **C** (+Provenance) $\rightarrow$ **D** (Full) $\rightarrow$ **E** (Full+Feedback) across accuracy, macro-F1, conflict F1, ECE, Brier, AUROC, attribution accuracy, lineage token cost, and 95% bootstrap CIs.
- **Custom Dark Glass UI (`app.py`)**: Hero header with live status chips and 6 horizontal tabs (**Decide | Documents | Evidence Graph | Audit Ledger | Benchmarks | About**), with the default Streamlit sidebar hidden.

---

## Architecture Overview

```
+-----------------------+     +------------------------------------------+
|  Seeded / Benchmark   |     | Document Upload (.txt / .md / .pdf)      |
|  Scenarios / Custom   |     | ingest/loader -> chunker -> BM25         |
+-----------+-----------+     +--------------------+---------------------+
            |                                      |
            +------------------+-------------------+
                               v
+------------------------------------------------------------------------+
|  Decision Engine (engine/decision.py + engine/llm_client.py)           |
|  - Variants A (Plain) / B (JSON) / C (+Prov) / D (Full) / E (+Feedback)|
|  - Provenance overwrite + hallucinated-ID drop + Pydantic re-ask       |
|  - Conflict backstop + 0.65 conflict cap + missing-info penalty        |
+------------------------------+-----------------------------------------+
                               |
              +----------------+----------------+
              v                                 v
+---------------------------+     +--------------------------------------+
|  Graph & Visualization    |     |  Audit & Cross-Decision Lineage      |
|  engine/graph_builder.py  |     |  audit/audit.py -> audit_log.jsonl   |
|  viz/pyvis_render.py      |     |  audit/lineage.py (impact_of_source) |
+-------------+-------------+     +------------------+-------------------+
              |                                      |
              +----------------+---------------------+
                               v
+------------------------------------------------------------------------+
|  Feedback, Calibration & Attribution (feedback/confidence_store.py)    |
|  - Category EMA (domain:label) -> data/confidence_db.json              |
|  - Beta(alpha,beta) source reliability -> data/source_reliability.json |
|  - 5-bin histogram calibration -> data/calibration_map.json            |
|  - Dual error attribution: LLM-only vs. deterministic graph traversal  |
+------------------------------------------------------------------------+
```

---

## Project Structure

```
.
├── .env                          # Local Ollama connection & model config (never hardcoded)
├── .gitignore                    # Ignores venv, .env, caches, uploads/*, and runtime DBs
├── .streamlit/
│   └── config.toml               # Dark theme & minimal client toolbar configuration
├── requirements.txt              # Core + allowed analytics/PDF/plot dependencies
├── README.md                     # Project overview, setup, benchmarks, and troubleshooting
├── doc.md                        # Student study guide (metrics, BM25, ablation, exercises)
├── app.py                        # 6-tab dark-themed Streamlit web application
├── test_phase1.py                # Live Ollama smoke & regression test across S1-S5
├── simulate_feedback.py          # CLI simulator for multi-round confidence drift
├── engine/
│   ├── __init__.py               # Engine package marker
│   ├── schemas.py                # Pydantic v2 models (EvidenceItem, Conflict, DecisionOutput)
│   ├── llm_client.py             # Local Ollama OpenAI-compatible HTTP wrapper + token usage
│   ├── decision.py               # Variants A-E pipeline, provenance grounding, calibration
│   └── graph_builder.py          # Builds NetworkX DiGraph (evidence -> reasoning -> DECISION)
├── ingest/
│   ├── __init__.py               # Ingest package marker
│   ├── loader.py                 # Loads .txt, .md, text .pdf; rejects scanned/unreadable PDFs
│   ├── chunker.py                # ~150-word overlapping chunks with YYYY-MM-DD date extraction
│   └── retriever.py              # Pure-Python BM25 with recency tie-break & family preservation
├── audit/
│   ├── __init__.py               # Audit package marker
│   ├── audit.py                  # UUID4 JSONL audit logging with atomic file updates
│   └── lineage.py                # Bipartite source -> decision_ids index & LLM scan baseline
├── feedback/
│   ├── __init__.py               # Feedback package marker
│   └── confidence_store.py       # Category EMA, Beta reliability, 5-bin calibration, dual attribution
├── viz/
│   ├── __init__.py               # Visualization package marker
│   └── pyvis_render.py           # In-memory PyVis HTML rendering (light/dark + suspect highlight)
├── ui/
│   ├── __init__.py               # UI package marker
│   └── styles.py                 # Custom dark glass CSS design system (hides sidebar/chrome)
├── benchmarks/
│   ├── __init__.py               # Benchmarks package marker
│   ├── generate_dataset.py       # Seeded generator for 60 scenarios (6 domains x 10)
│   ├── metrics.py                # Pure-Python/NumPy accuracy, F1, ECE, Brier, AUROC, bootstrap CI
│   ├── run.py                    # Resumable ablation runner (A-E) with --dry-run support
│   ├── report.py                 # Generates report.md, Matplotlib PNGs, and Plotly figures
│   ├── compare_external.py       # Optional ragas/deepeval faithfulness comparison hook
│   ├── data/dataset.json         # Deterministic 60-scenario benchmark dataset (30 train / 30 test)
│   └── results/                  # Saved benchmark runs, metrics.json, report.md, and plots/
├── docs/
│   └── comparison.md             # Feature matrix comparing TrustChain vs. open-source LLM tools
├── tests/
│   └── test_trustchain.py        # Offline pytest suite using deterministic mock LLM
└── data/
    ├── scenarios.json            # Five seeded demo scenarios (S1-S5) for the UI & Phase 1 test
    ├── sample_docs/              # 3 shipped sample docs (v1/v2 conflict + vendor security)
    ├── uploads/                  # Runtime directory for uploaded user documents
    ├── audit_log.jsonl           # Runtime append-only decision ledger
    ├── confidence_db.json        # Runtime per-category EMA confidence store
    ├── source_reliability.json   # Runtime Beta(alpha,beta) source reliability store
    └── calibration_map.json      # Runtime 5-bin calibration map
```

---

## Prerequisites & Setup

### 1. Install Ollama and Pull Gemma

- **macOS**: `brew install ollama` (or download from `https://ollama.com/download/mac`)
- **Linux**: `curl -fsSL https://ollama.com/install.sh | sh`
- **Windows**: Download installer from `https://ollama.com/download/windows`

Pull the model and confirm the exact tag:

```bash
ollama pull gemma4
ollama list
```

Start the local server (if not running as a background service):

```bash
ollama serve
```

Verify the OpenAI-compatible local endpoint:

- **macOS / Linux**: `curl http://localhost:11434/v1/models`
- **Windows (PowerShell)**: `Invoke-RestMethod http://localhost:11434/v1/models`

### 2. Python 3.11+ Environment & Dependencies

Create a virtual environment from the project root and install `requirements.txt`:

- **macOS / Linux**:
  ```bash
  python3.12 -m venv venv
  source venv/bin/activate
  pip install -r requirements.txt
  ```
- **Windows (PowerShell)**:
  ```powershell
  python -m venv venv
  .venv\Scripts\Activate.ps1   # or venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```

**Dependency Rationale**:
- `openai`, `pydantic>=2.0`, `python-dotenv`, `networkx`, `streamlit`, `pyvis`: core client (`openai` is used strictly as an HTTP client for Ollama's local `/v1` API—no OpenAI cloud service is used), validation, env loading, graphs, and UI.
- `plotly`: interactive radial confidence gauge and benchmark charts in the UI.
- `pandas`: filterable Audit Ledger, chunk tables, and source reliability leaderboard.
- `numpy`: pure-NumPy AUROC, ECE, Brier score, and 1,000-resample bootstrap CIs.
- `pypdf`: text extraction from uploaded text-based `.pdf` policy documents.
- `matplotlib`: static PNG benchmark charts saved to `benchmarks/results/<run_id>/plots/` for offline reports and this README.

### 3. Configure `.env`

```env
LLM_API_KEY=ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=gemma4
LLM_TIMEOUT=180
LLM_TEMPERATURE=0.1
```

---

## Run Commands

Run all commands from the project root with your virtual environment activated:

```bash
# 1. Offline unit tests (no Ollama required)
pytest -v

# 2. Live 5-scenario Phase 1 check (requires Ollama)
python test_phase1.py

# 3. Launch the dark-themed 6-tab Streamlit UI
streamlit run app.py

# 4. Feedback learning loop CLI simulation (requires Ollama)
python simulate_feedback.py --scenario S2 --outcome incorrect --rounds 3

# 5. Regenerate deterministic 60-scenario benchmark dataset
python -m benchmarks.generate_dataset --seed 42

# 6. End-to-end benchmark smoke test with deterministic mock LLM (no Ollama)
python -m benchmarks.run --dry-run

# 7. Live benchmark run against local Ollama (resumable; see runtime note below)
python -m benchmarks.run --limit 20 --out benchmarks/results/gemma4_live_20

# 8. Regenerate report.md & PNG plots for any run ID
python -m benchmarks.report --run dry_run

# 9. Optional external evaluator check (skips gracefully if ragas/deepeval not installed)
python -m benchmarks.compare_external --run dry_run
```

> **Expected Local Inference Runtime**: On Apple Silicon / consumer GPUs (~14 tok/s on `gemma4`), each JSON decision takes ~15–35s. A 20-scenario live run across Variants `A`, `B` (reused by `C`/`D` in paired mode), `E` (`eval_split`), attribution, and lineage takes roughly **15–20 minutes**; a full 60-scenario live run takes **~45–60 minutes**. Because `benchmarks/run.py` caches every completed `(variant, scenario_id)` immediately in `runs_<V>.jsonl`, interrupted runs resume cleanly where they left off.

---

## Learning (No Weights Are Trained)

TrustChain AI **never fine-tunes or modifies neural network weights** inside Gemma. All adaptation happens externally through three inspectable mechanisms stored in JSON files:

### 1. Per-Category Confidence Moving Average (`data/confidence_db.json`)
Decisions are keyed by `category = f"{domain}:{decision_label}"` (e.g., `vendor:APPROVE`). On feedback ($\text{target} = 1.0$ if correct, $0.0$ if incorrect; unseen prior $\text{old} = 0.7$):

$$\text{new} = 0.8 \times \text{old} + 0.2 \times \text{target}$$

- **Worked example (3 Incorrect rounds from `0.7`)**:
  - Round 1: $0.8(0.7000) + 0.2(0.0) = \mathbf{0.5600}$
  - Round 2: $0.8(0.5600) + 0.2(0.0) = \mathbf{0.4480}$
  - Round 3: $0.8(0.4480) + 0.2(0.0) = \mathbf{0.3584}$
- Future decisions in that category blend `final = 0.7 * llm_conf + 0.3 * stored` (e.g., $0.7(0.60) + 0.3(0.3584) = \mathbf{0.5275}$).

### 2. Per-Source Beta Reliability (`data/source_reliability.json`)
Each evidence source maintains Beta counts $(\alpha, \beta)$ initialized at $(2.0, 2.0)$ on first feedback:
- **Correct outcome**: every cited source gets $\alpha \leftarrow \alpha + 1$.
- **Incorrect outcome**: blamed source(s) identified by attribution get $\beta \leftarrow \beta + 1$.
- **Worked example**: If `policy_doc_v1` (declared reliability $0.70$) is blamed twice ($\alpha=2, \beta=4$), its posterior mean is $\frac{2}{2+4} = 0.3333$, and its effective reliability fed to the LLM becomes:
  $$r_{\text{eff}} = 0.6(0.70) + 0.4(0.3333) = 0.4200 + 0.1333 = \mathbf{0.5533}$$

### 3. Post-Hoc 5-Bin Histogram Calibration (`data/calibration_map.json`)
Using `calibration_split` (`train`, 30 scenarios), stated confidences are bucketed into 5 equal bins (`[0.0,0.2)` ... `[0.8,1.0]`). Each bin maps future Variant **E** confidences on `eval_split` (`test`, 30 scenarios) to the observed empirical accuracy in that bin (falling back to bin midpoint if empty).

### 4. Dual Error Attribution & Cross-Decision Lineage
When a decision is marked **Incorrect**:
- **LLM-only (`error_attribution_llm`)**: Sends the full audit trail to Gemma to return suspect IDs and explanation.
- **Graph-based (`error_attribution_graph`)**: Traverses `DECISION` $\leftarrow$ reasoning nodes $\leftarrow$ evidence deterministically in **0 LLM tokens**, scoring each node by `(in conflict) + (stale vs. conflicting source) + (1 - reliability) + (cited in final decision step)`.
- **Lineage (`audit/lineage.py`)**: `impact_of_source(source)` queries a bipartite `source -> decision_ids` index in **0 LLM calls**, compared against `impact_of_source_llm_baseline()` which scans audit records with $O(N)$ LLM calls.

---

## Benchmark Methodology, Metrics & Results

### Dataset & Metric Definitions
- **Dataset (`benchmarks/data/dataset.json`)**: 60 deterministic scenarios (`seed=42`) across 6 domains (`expense`, `vendor_security`, `access_control`, `refund`, `medical_eligibility`, `hr_leave`) $\times$ 6 scenario types (`clean_agreement`, `version_conflict`, `stale_trap`, `missing_fact`, `rule_violation`, `misleading_high_rel`), split 50/50 stratified into 30 `train` (`calibration_split`) and 30 `test` (`eval_split`).
- **Metrics**:
  - **Accuracy & Macro-F1**: Exact match and class-balanced F1 over `APPROVE` / `REJECT` / `ESCALATE`.
  - **Conflict F1**: Order-insensitive pair match against `gold_conflicts`.
  - **Halluc. Before vs. Prov. Integrity**: Fraction of runs emitting unknown IDs before safeguards vs. fraction matching ground-truth `source`, `reliability`, and `timestamp` after safeguards.
  - **ECE (10 bins) & Brier Score**: Calibration error and proper scoring rule against correctness.
  - **AUROC**: Rank discrimination of confidence between correct vs. incorrect decisions.
  - **Bootstrap 95% CI**: 1,000 seeded resamples over scenario indices.

### Verified Live `gemma4` Results (`test_phase1.py` & Partial `gemma4_live_20`)

1. **`python test_phase1.py` (Live `gemma4`, S1–S5)**:
   - `S1` (Clean approval): Confidence `1.0000`, Conflicts `0`
   - `S2` (Version conflict): Confidence `0.6000`, Conflicts `1` (**`S2 < S1` PASSED**)
   - `S3` (Rule violation): Confidence `0.9500`, Conflicts `0`
   - `S4` (Refund window): Confidence `0.9500`, Conflicts `0`
   - `S5` (Medical guideline update): Confidence `0.6000`, Conflicts `1`
2. **Live `gemma4` Variant A (`benchmarks/results/gemma4_live_20/runs_A.jsonl`, $N=20$)**:
   - Accuracy = `0.8000`, Macro-F1 = `0.6000` (plain prompt predicted `REJECT` instead of `ESCALATE` on missing-fact scenarios), ECE = `0.2000`, Brier = `0.2000`, Mean Latency = `14.89s`, Mean Tokens In/Out = `280.6 / 529.3`.
   - *(Note: Variant B reached `8/20` cached runs in `benchmarks/results/gemma4_live_20/` before the long session was paused; resume anytime with `python -m benchmarks.run --limit 20 --out benchmarks/results/gemma4_live_20`.)*

### Pipeline Ablation Table (`benchmarks/results/dry_run`, Deterministic Mock LLM, $N=60$)

> **Transparency Note**: The table and PNG plots below come from the verified end-to-end `python -m benchmarks.run --dry-run` run (`dry_run=True`, deterministic mock LLM simulating small-model hallucinations, missed conflicts, and schema retries). They validate the full ablation, calibration, attribution, and lineage pipeline—do **not** mistake `dry_run` scores for live `gemma4` capability.

| Variant | N | Accuracy [95% CI] | Macro-F1 | Conflict F1 [95% CI] | Halluc. Before | Prov. Integrity | ECE [95% CI] | Brier | AUROC | Tokens In/Out |
| --- | ---: | --- | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| **A (Plain)** | 60 | 0.7000 [0.600, 0.817] | 0.6869 | 0.0000 [0.000, 0.000] | 0.0000 | 0.0000 | 0.1500 [0.050, 0.267] | 0.2325 | 0.5000 | 216 / 10 |
| **B (JSON-only)** | 60 | 0.8833 [0.800, 0.950] | 0.9007 | 0.8837 [0.760, 0.973] | 0.1333 | 0.6167 | 0.1027 [0.068, 0.182] | 0.1009 | 0.6860 | 1223 / 238 |
| **C (+Provenance)** | 60 | 0.8833 [0.800, 0.950] | 0.9007 | 0.8837 [0.760, 0.973] | 0.1333 | **1.0000** | 0.1027 [0.068, 0.182] | 0.1009 | 0.6860 | 1223 / 238 |
| **D (Full)** | 60 | 0.8833 [0.800, 0.950] | 0.9007 | **1.0000** [1.000, 1.000] | 0.1333 | **1.0000** | 0.1873 [0.116, 0.261] | 0.1206 | 0.6213 | 1223 / 238 |
| **E (Full+Feedback)** | 30 | 0.8667 [0.733, 0.967] | 0.8857 | **1.0000** [1.000, 1.000] | 0.2000 | **1.0000** | **0.0741** [0.021, 0.207] | 0.1146 | 0.6538 | 1221 / 239 |

- **Eval Split Calibration (`dry_run`)**: ECE improved from `0.2040` (before) $\rightarrow$ `0.0741` (after feedback + 5-bin calibration); Brier improved from `0.1306` $\rightarrow$ `0.1146`.
- **Attribution (`dry_run`, 30 misleading cases)**: LLM-Only Top-1 = `1.0000` (`417.5` mean tokens) vs. Graph-Based Top-1 = `0.8000`, Top-2 = `1.0000` (`0.0` tokens).
- **Lineage (`dry_run`, target=`expense_policy_v1`)**: `impact_of_source` = `0` LLM calls, `0` tokens, `0.0009s` vs. LLM scan baseline = `60` LLM calls, `12,719` tokens.

### Benchmark Plots (`benchmarks/results/dry_run/plots/`)

![Accuracy and Conflict F1 with 95% CI](benchmarks/results/dry_run/plots/accuracy_conflict_ci.png)
![Hallucinated-ID Rate Before vs After Safeguards](benchmarks/results/dry_run/plots/hallucination_before_after.png)
![Reliability Diagram](benchmarks/results/dry_run/plots/reliability_diagram.png)
![Learning Curve](benchmarks/results/dry_run/plots/learning_curve.png)
![Attribution Comparison](benchmarks/results/dry_run/plots/attribution_comparison.png)
![Resource Breakdown](benchmarks/results/dry_run/plots/resource_breakdown.png)
![Confusion Matrix](benchmarks/results/dry_run/plots/confusion_matrix.png)
![Per-Type Accuracy Heatmap](benchmarks/results/dry_run/plots/per_type_heatmap.png)

---

## Comparison with Open-Source Tools

See [docs/comparison.md](docs/comparison.md) for the full feature matrix comparing TrustChain AI against **RAGAS**, **TruLens**, **DeepEval**, **Langfuse**, **Arize Phoenix**, **Instructor**, and **Guardrails AI**. Those tools primarily evaluate RAG quality, trace observability spans, or validate schemas—none combines inline provenance overwrite, conflict calibration, graph attribution, cross-decision lineage, and outcome-driven reliability learning in a single local-only engine.

---

## Limitations (Honest Assessment)

1. **Small Dataset ($N=60$) & Wide Confidence Intervals**: With 60 synthetic scenarios (30 in `eval_split`), 95% bootstrap CIs span ~20–25 percentage points; results demonstrate mechanism behavior rather than universal statistical dominance.
2. **Synthetic Template Scenarios**: Scenarios are deterministic templates rather than noisy enterprise corpora.
3. **Heuristic Confidence & Uncalibrated Caps**: The `0.65` conflict cap can initially push ECE *up* if the model's decisions are actually right on conflicted cases (as seen in `C -> D` ECE `0.1027 -> 0.1873` in `dry_run`), which is precisely why **Variant E's** 5-bin calibration step is needed to recalibrate ECE down (`0.0741`).
4. **Same-Model Attribution**: LLM-only error attribution asks the same local model (`gemma4`) to critique its own mistake, so it can inherit the original blind spot.
5. **No OCR on Scanned PDFs**: `pypdf` extracts embedded text only; image-only PDFs are rejected with `UnreadableDocumentError`.
6. **File-Based Storage**: Uses local JSON/JSONL files rather than a concurrent multi-user database.

---

## Troubleshooting

| Issue | Resolution |
| --- | --- |
| `Cannot reach Ollama at http://localhost:11434/v1` | Run `ollama serve` and verify `curl http://localhost:11434/v1/models`. |
| `LLM_MODEL` mismatch / 404 | Run `ollama list` and set `LLM_MODEL` in `.env` to the exact tag (e.g., `gemma4` or `gemma4:latest`). |
| Slow local responses / `ReadTimeout` | Local 9B+ models take ~15–35s/call on consumer hardware; raise `LLM_TIMEOUT=300` in `.env` if needed. |
| `UnreadableDocumentError` on PDF | The PDF is scanned/image-only or encrypted; upload a text-based PDF, `.txt`, or `.md` file. |
| Blank PyVis graph in Streamlit | Ensure `vis-network` CDN assets are reachable in the browser or re-run the decision so `st.session_state` refreshes. |
| Benchmarks tab empty | Run `python -m benchmarks.run --dry-run` or `python -m benchmarks.run --limit 20`. |

---


## Future Work

This project is a research-grade prototype. The following enhancements would move it toward production readiness:

1.  **Richer Retrieval:** Replace the pure-Python BM25 retriever with a hybrid system that combines BM25 with a local embedding model (e.g., `nomic-embed-text`) for better semantic search.
2.  **Advanced Calibration:** Replace the 5-bin histogram method with **pool-adjacent-violators (PAV) isotonic regression** for more accurate and granular confidence calibration.
3.  **Multi-Model Consensus:** Extend the decision engine to support a "quorum" of different local models (e.g., `gemma` + `llama`), where the final decision and confidence are derived from their agreement.
4.  **Enhanced Document Ingestion:** Add OCR fallback (e.g., using `pytesseract` or `pdf2image`) to process scanned, image-only PDFs, which are currently rejected.
5.  **Scalable Storage:** Migrate the JSONL-based audit ledger and JSON-based learning stores to a transactional database (e.g., SQLite or PostgreSQL) to support concurrent users and more complex queries.
6.  **Signed Audit Exports:** Implement cryptographically signed (e.g., using `cryptography` or `gpg`) PDF or Markdown exports of the audit trail for legal and regulatory compliance.
- **License**: Educational and research prototype provided under the **MIT License**.
