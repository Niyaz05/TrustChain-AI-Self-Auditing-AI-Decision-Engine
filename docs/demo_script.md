# TrustChain AI — 3-Minute Stage Demo Script

> **Pitch Line**: *"RAG finds the documents. TrustChain makes the decision defensible."*  
> **Scope**: All applicant files and lending policies in this demo are synthetic (`SYNTHETIC DEMO DATA`). Inference runs 100% locally via Gemma in Ollama so sensitive financial records never leave the machine.

---

## Pre-Stage Checklist (30 Seconds Before)
1. Ensure Ollama is running (`ollama serve`) and `gemma4` is loaded (`ollama list`).
2. Start the app from the project root: `streamlit run app.py`.
3. Confirm the hero banner shows **● Ollama Connected** and **Model: gemma4** (if offline or on a slow venue Wi-Fi/laptop, see the **Replay Fallback** below).

---

## Live 3-Minute Stage Script

### 0:00 – 0:30 | Hook & Framing (Hero Banner + Guided Demo Tab)
- **What to show**: Point to the dark **Guided Demo** tab (no cluttered sidebar, 5-step horizontal progress bar at the top).
- **What to say**:
  > *"Standard RAG chatbots find documents, then ask an LLM to do math and guess an approval. In high-stakes lending, a guess isn't defensible. TrustChain flips the split: **the LLM reads unstructured policy text, Python computes the exact ratios and verifies every rule quote, and a human reviewer stays accountable.**"*

### 0:30 – 1:30 | Act 1: Policy-Version Conflict (`L2`)
- **What to click**:
  1. Under **Step 1 · Pick a Loan Case**, select **L2 · Policy-Version Conflict** (`Income $5,000, debt $2,100 (DTI 42%), FICO 710, LTV 75%, 3 yrs`).
  2. Briefly expand **Case File Documents & Editable Extracted Facts** to show every extracted field carries its exact source (`payslip.txt`, `credit_report.txt`) and can be edited by a loan officer.
  3. Click **▶ Run live audit**.
- **What happens on screen**:
  - Live stage status ticks through `[CODE]` fact parsing $\rightarrow$ `[LLM]`/`[CODE]` rule extraction + verbatim quote verification $\rightarrow$ `[CODE]` exact arithmetic (`2100/5000 = 42.0%`) $\rightarrow$ `[CODE]` conflict resolution $\rightarrow$ `[LLM]` narrative reasoning.
  - The PyVis graph builds progressively: blue document nodes $\rightarrow$ teal hexagon code-check nodes $\rightarrow$ red dashed conflict edge (`E1 <-> E2`) $\rightarrow$ gray reasoning chain $\rightarrow$ amber `DECISION [APPROVE]` diamond.
- **Expected result on the Live Decision Card**:
  - Badge: **APPROVE** (amber confidence gauge capped around **0.60**).
  - Red conflict banner: `lending_policy_v1.txt (2022, max 40% DTI -> REJECT)` vs. `lending_policy_v2.txt (2025, max 45% DTI -> APPROVE)`.
  - Info banner: `Formal confirmation that lending_policy_v1.txt is superseded`.
  - **Checks Table**: exact formula `(monthly_debt / monthly_income) * 100 = 42.0` vs. limit `45.0` (`computed_by = code`).
  - **Applicant Reasons**: plain-language template statements + decision-support disclaimer.

### 1:30 – 2:20 | Act 2: Reviewer Overturns & System Learns
- **What to click**:
  1. Scroll to **Reviewer Outcome** on the Decision Card.
  2. Enter an optional note (e.g. `"Borrower strained; v1 manual review should have applied"`), then click **❌ Reviewer overturned: loan later defaulted or decision wrong**.
- **What happens on screen**:
  - **System Learns (Before → After)** panel appears:
    - Category EMA (`loan:APPROVE`) drops `0.7000 -> 0.5600` (`-0.1400`).
    - Source Reliability Leaderboard updates Beta($\alpha, \beta$) posterior for the blamed source.
    - **Dual Error Attribution** compares **Graph-Based Attribution** (0 LLM tokens, <0.01s) vs. **LLM-Only Attribution** (hundreds of tokens).
    - **Lineage metric** shows how many past decisions relied on that source (`0` LLM calls via `audit/lineage.py`).
  3. Click **🔄 Re-run the same case with updated reliability** to show the new blended confidence drop visibly without touching any model weights.

### 2:20 – 3:00 | Act 3: Misleading Document Trap (`L5`) + Benchmarks Tab
- **What to click**:
  1. Under **Step 1**, select **L5 · Misleading Application Form** (`Form declares $9,000 vs payslip $5,200; debt $2,500`) and click **▶ Run live audit** (or switch to **Benchmarks** tab if tight on time).
- **What to say**:
  > *"Here the applicant self-declared $9,000/month on the form—which would make DTI 27.8% and trick a naive prompt into approving. Our discrepancy detector catches the >10% mismatch against the verified payslip ($5,200), emits a red code conflict, computes verified DTI = 48.1%, and **REJECTS** with plain-language decline reasons."*
- **Closing click**: Open the **Benchmarks** tab briefly to show the **Variant A vs. Variant F on Loan Cases** chart and **Lineage Scaling** chart.

---

## Fallback Script (Replay Mode When Ollama Is Offline or Slow)
1. In **Guided Demo**, ensure **Use recorded run (Replay mode when offline/slow)** is toggled **ON**.
2. Select **L2** and click **▶ Run live audit** (or click **⚡ Auto-play demo (L2 → Overturn → Learn)**).
3. Point explicitly to the amber chip on the Decision Card: **`Replay of a recorded real run (gemma4)`** — explaining clearly that these are real pre-recorded Gemma 4 outputs from `data/demo_cache/` so the deterministic code checks, progressive graph, reviewer outcome, and Beta reliability learning loop all execute live on stage with zero latency risk.
4. Proceed identically through **Reviewer overturned** $\rightarrow$ **System Learns** $\rightarrow$ **L5**.

---

## Likely Judge Questions & Honest Answers

1. **"Why trust an LLM with a bank loan at all?"**
   - *Answer*: We don't let the LLM approve loans or do arithmetic. In Variant F (`Hybrid`), Python parses numeric fields, verifies every extracted policy rule against a verbatim substring quote, computes exact DTI/LTV/score checks, and determines the final `APPROVE`/`REJECT`/`ESCALATE` label. If the LLM disagrees, code keeps the deterministic label, flags `llm_disagreement`, and caps confidence at `0.60`. Missing proof always triggers `ESCALATE` to a human loan officer.
2. **"What happens if the LLM hallucinates a rule or a source?"**
   - *Answer*: Two hard gates stop it: `verify_rule_against_chunk()` rejects any rule whose verbatim quote or numeric threshold isn't in the cited chunk (logged in `rejected_rules`), and `_reconcile_provenance()` drops any fabricated evidence ID (`E99`) and overwrites `source`, `reliability`, and `timestamp` from the authoritative input context.
3. **"Is the system training or fine-tuning Gemma when a reviewer overturns a decision?"**
   - *Answer*: No weights are trained. It updates three inspectable JSON structures: a `domain:label` moving average (`confidence_db.json`), per-source `Beta(alpha, beta)` counts (`source_reliability.json`), and a 5-bin histogram calibration map (`calibration_map.json`).
4. **"Why store the graph inside the audit log if it increases JSON byte size?"**
   - *Answer*: We report that trade-off honestly in the **Evidence Graph** and **Benchmarks** tabs—adding the graph increases per-record storage by a few KB, while cutting post-hoc error attribution to **0 LLM tokens** and cross-decision impact lineage (`impact_of_source`) to **$O(1)$ lookup / 0 LLM calls** instead of scanning $N$ records with an LLM.
5. **"Are these real bank loans or legally compliant adverse-action notices?"**
   - *Answer*: No—all documents are synthetic demo data, loan benchmark gold labels come from the rules engine's own logic, and applicant-facing reasons include a clear disclaimer that TrustChain is decision support for human review, not legal compliance advice.
