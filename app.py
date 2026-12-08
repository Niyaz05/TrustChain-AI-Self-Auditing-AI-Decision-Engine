"""TrustChain AI interactive web application (Guided Demo + Hybrid Loan Audit + Benchmarks)."""

import html as html_lib
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from audit.audit import (
    append_audit_record,
    build_audit_record,
    get_audit_record,
    load_all_audit_records,
)
from audit.lineage import impact_of_source
from benchmarks.report import (
    RESULTS_ROOT,
    build_ablation_rows,
    build_plotly_figures,
    format_run_mode_chip,
    load_metrics,
    load_variant_runs,
)
from demo.record_cache import load_cached_demo_case
from engine.decision import run_decision_traced
from engine.graph_builder import build_graph
from engine.llm_client import LLMConnectionError, LLMJSONError, get_llm_config, ping
from engine.schemas import Conflict, DecisionOutput, EvidenceItem
from feedback.confidence_store import (
    attribute_error_graph,
    load_source_reliability_db,
    update_confidence,
)
from ingest.chunker import chunk_pages
from ingest.loader import (
    DEFAULT_UPLOADS_DIR,
    UnreadableDocumentError,
    clear_knowledge_base,
    load_document,
    save_uploaded_file,
)
from ingest.retriever import BM25Retriever, chunks_to_context
from rules.applicant import parse_applicant
from rules.loan_cases import LOAN_CASE_META, load_loan_case
from ui.decision_card import render_decision_card
from ui.styles import inject_styles
from viz.pyvis_render import render_graph
from viz.theme import register_plotly_theme

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
SCENARIOS_PATH = PROJECT_ROOT / "data" / "scenarios.json"
SAMPLE_DOCS_DIR = PROJECT_ROOT / "data" / "sample_docs"
LOAN_SAMPLE_DIR = SAMPLE_DOCS_DIR / "loan"

DOMAINS = [
    "general",
    "loan",
    "expense",
    "vendor_security",
    "access_control",
    "refund",
    "medical_eligibility",
    "hr_leave",
]


def load_demo_scenarios() -> List[Dict[str, Any]]:
    """Load seeded S1-S5 demo scenarios."""
    if not SCENARIOS_PATH.exists():
        return []
    data = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else []


def _rebuild_kb_index() -> None:
    """Re-chunk all stored documents in data/uploads/ with current reliability sliders."""
    reliabilities: Dict[str, float] = st.session_state.setdefault("doc_reliabilities", {})
    all_chunks: List[Dict[str, Any]] = []
    docs_meta: List[Dict[str, Any]] = []

    if DEFAULT_UPLOADS_DIR.exists():
        for file_path in sorted(DEFAULT_UPLOADS_DIR.iterdir()):
            if not file_path.is_file() or file_path.name == ".gitkeep":
                continue
            rel = float(reliabilities.get(file_path.name, 0.7))
            reliabilities[file_path.name] = rel
            try:
                pages = load_document(file_path)
                chunks = chunk_pages(pages, reliability=rel)
                all_chunks.extend(chunks)
                docs_meta.append(
                    {
                        "filename": file_path.name,
                        "pages": len(pages),
                        "chunks": len(chunks),
                        "reliability": rel,
                    }
                )
            except UnreadableDocumentError as exc:
                st.warning(str(exc))

    st.session_state["kb_chunks"] = all_chunks
    st.session_state["kb_docs_meta"] = docs_meta


def _load_sample_loan_documents() -> int:
    """Copy sample loan policies + L2 applicant bundle into data/uploads/ and index."""
    if not LOAN_SAMPLE_DIR.exists():
        return 0
    count = 0
    for fname, default_rel in (
        ("lending_policy_v1.txt", 0.72),
        ("lending_policy_v2.txt", 0.94),
        ("regulatory_guidelines.md", 0.96),
    ):
        fp = LOAN_SAMPLE_DIR / fname
        if fp.exists():
            save_uploaded_file(fp.name, fp.read_bytes())
            st.session_state["doc_reliabilities"].setdefault(fp.name, default_rel)
            count += 1
    l2_dir = LOAN_SAMPLE_DIR / "applicants" / "L2"
    if l2_dir.exists():
        for fp in sorted(l2_dir.iterdir()):
            if fp.is_file():
                save_uploaded_file(fp.name, fp.read_bytes())
                st.session_state["doc_reliabilities"].setdefault(
                    fp.name, 0.95 if "payslip" in fp.name else 0.75
                )
                count += 1
    _rebuild_kb_index()
    return count


def _load_general_sample_documents() -> int:
    """Copy top-level sample expense/vendor documents into data/uploads/."""
    if not SAMPLE_DOCS_DIR.exists():
        return 0
    count = 0
    for sample in sorted(SAMPLE_DOCS_DIR.iterdir()):
        if sample.is_file():
            save_uploaded_file(sample.name, sample.read_bytes())
            st.session_state["doc_reliabilities"].setdefault(sample.name, 0.75)
            count += 1
    _rebuild_kb_index()
    return count


def _record_to_nx_graph(record: Dict[str, Any]) -> nx.DiGraph:
    """Rebuild a NetworkX graph from an audit record."""
    decision = DecisionOutput(
        decision=record.get("decision", ""),
        decision_label=record.get("decision_label", "ESCALATE"),
        confidence=float(record.get("confidence_at_decision", 0.5)),
        domain=record.get("domain", "general"),
        reasoning_path=record.get("reasoning_path", []),
        evidence=[EvidenceItem(**ev) for ev in record.get("evidence", [])],
        conflicts=[Conflict(**c) for c in record.get("conflicts_detected", [])],
        missing_info=record.get("missing_info", []),
        policy_constraints=record.get("policy_constraints", []),
        usage=record.get("usage", {}),
        checks=record.get("checks", []),
    )
    return build_graph(decision)


def _format_audit_markdown(rec: Dict[str, Any]) -> str:
    """Render an audit record as a standalone Markdown audit report for download."""
    lines = [
        f"# TrustChain AI Audit Report (`{rec.get('decision_id')}`)",
        "",
        f"- **Timestamp (UTC)**: `{rec.get('timestamp')}`",
        f"- **Domain / Category**: `{rec.get('domain')}` / `{rec.get('category')}`",
        f"- **Query**: {rec.get('input_query')}",
        f"- **Decision Label**: **{rec.get('decision_label')}**",
        f"- **Decision**: {rec.get('decision')}",
        f"- **Confidence at Decision**: `{rec.get('confidence_at_decision')}`",
        "",
        "## Evidence & Provenance",
    ]
    for ev in rec.get("evidence", []):
        lines.append(
            f"- **[{ev.get('id')}]** `{ev.get('source')}` (date=`{ev.get('timestamp')}`, "
            f"rel=`{ev.get('reliability')}`, by=`{ev.get('computed_by') or 'context'}`): {ev.get('content')}"
        )
    if rec.get("checks"):
        lines.extend(["", "## Deterministic Code Checks"])
        for c in rec["checks"]:
            lines.append(
                f"- **{c.get('name')}** (`{c.get('policy_source')}`): `{c.get('formula')}` = "
                f"`{c.get('result_value')}` (limit `{c.get('threshold')}`) -> **{'PASS' if c.get('passed') else 'FAIL'}**"
            )
    if rec.get("conflicts_detected"):
        lines.extend(["", "## Conflicts Detected"])
        for cf in rec["conflicts_detected"]:
            lines.append(
                f"- **{cf.get('evidence_a')} ↔ {cf.get('evidence_b')}** [{cf.get('detected_by', 'llm')}]: {cf.get('description')}"
            )
    if rec.get("missing_info"):
        lines.extend(["", "## Missing Information"])
        for m in rec["missing_info"]:
            lines.append(f"- {m}")
    if rec.get("applicant_reasons"):
        lines.extend(["", "## Applicant-Facing Reasons"])
        for r in rec["applicant_reasons"]:
            lines.append(f"- {r}")
    lines.extend(["", "## Reasoning Path"])
    for idx, step in enumerate(rec.get("reasoning_path", []), start=1):
        lines.append(f"{idx}. {step}")
    if rec.get("outcome") is not None:
        lines.extend(
            [
                "",
                "## Post-Decision Outcome & Attribution",
                f"- **Reviewer Outcome**: `{'Confirmed' if rec.get('outcome') else 'Overturned'}`",
                f"- **Post-Decision Category Confidence**: `{rec.get('post_decision_confidence')}`",
                f"- **Attribution**: {rec.get('error_attribution')}",
            ]
        )
    return "\n".join(lines) + "\n"


def _init_session_state() -> None:
    defaults = {
        "decision_card_state": "idle",
        "decision_id": None,
        "audit_record": None,
        "graph_html": None,
        "card_error": "",
        "is_replay": False,
        "replay_meta": None,
        "last_case_id": "L2",
        "last_domain": "loan",
        "last_query": "",
        "last_context": None,
        "last_profile_overrides": None,
        "submitted_feedback_ids": set(),
        "learning_delta": None,
        "doc_reliabilities": {},
        "kb_chunks": [],
        "kb_docs_meta": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _status_pill(label: str, tone: str = "neutral") -> str:
    """Return a semantic status pill (tone: live | warn | danger | accent | neutral)."""
    return f'<span class="tc-status is-{tone}">{html_lib.escape(label)}</span>'


def _section(eyebrow: str, title: str, body: str = "") -> None:
    """Render the standard page/tab section header (eyebrow → title → lead)."""
    body_html = f"<p>{body}</p>" if body else ""
    st.markdown(
        f"""
        <div class="tc-section">
            <div class="tc-eyebrow">{html_lib.escape(eyebrow)}</div>
            <h2>{html_lib.escape(title)}</h2>
            {body_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _panel_head(title: str, sub: str = "") -> None:
    """Render a panel title + one-line description inside a bordered container."""
    sub_html = f'<div class="tc-panel-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="tc-panel-head">
            <div class="tc-panel-title">{html_lib.escape(title)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_hero_banner(model_name: str, ollama_up: bool) -> None:
    """Render the product hero: one dominant title, flat surface, status meta."""
    runtime = (
        _status_pill("Ollama connected", "live")
        if ollama_up
        else _status_pill("Ollama offline · replay ready", "warn")
    )
    try:
        record_count = len(load_all_audit_records())
    except Exception:  # pragma: no cover - ledger should never block the hero
        record_count = 0
    st.markdown(
        f"""
        <div class="tc-hero">
            <div class="tc-hero-main">
                <div class="tc-eyebrow"><span class="tc-dot"></span>Local auditable decision engine</div>
                <h1 class="tc-hero-title">TrustChain AI</h1>
                <p class="tc-hero-sub">
                    RAG finds the documents. TrustChain makes the decision defensible.
                    Every label, check, conflict and source is traceable on your machine.
                </p>
                <div class="tc-hero-flow" aria-label="Pipeline stages">
                    <span><b>01</b> LLM reads</span><span class="tc-flow-sep"></span>
                    <span><b>02</b> Code computes</span><span class="tc-flow-sep"></span>
                    <span><b>03</b> Code verifies</span>
                </div>
            </div>
            <div class="tc-hero-meta">
                <div class="tc-meta-row"><span class="tc-meta-label">Runtime</span>{runtime}</div>
                <div class="tc-meta-row"><span class="tc-meta-label">Model</span><span class="tc-meta-value">{html_lib.escape(model_name)}</span></div>
                <div class="tc-meta-row"><span class="tc-meta-label">Audit records</span><span class="tc-meta-value">{record_count}</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_progressive_graph(full_graph: nx.DiGraph, placeholder: Any, delay_s: float = 0.45) -> str:
    """Build and render the PyVis graph progressively across 4 stages."""
    ev_nodes = [n for n, d in full_graph.nodes(data=True) if d.get("node_type") == "evidence"]
    chk_nodes = [n for n, d in full_graph.nodes(data=True) if d.get("node_type") == "code_check"]
    r_nodes = [n for n, d in full_graph.nodes(data=True) if d.get("node_type") == "reasoning"]

    stages = [
        ev_nodes,
        ev_nodes + chk_nodes,
        ev_nodes + chk_nodes + r_nodes,
        list(full_graph.nodes()),
    ]
    final_html = ""
    for stage_nodes in stages:
        if not stage_nodes:
            continue
        sub = full_graph.subgraph(stage_nodes).copy()
        final_html = render_graph(sub, dark=True, height="420px")
        with placeholder:
            components.html(final_html, height=435)
        time.sleep(delay_s)
    return final_html


def _execute_guided_case(
    case_id: str,
    query: str,
    context: Any,
    *,
    profile_overrides: Optional[Dict[str, Any]] = None,
    use_replay: bool = False,
    progressive_graph_slot: Any = None,
    stage_slot: Any = None,
) -> bool:
    """Run a Guided Demo case (live hybrid or recorded replay) and update session_state."""
    st.session_state["decision_card_state"] = "running"
    st.session_state["card_error"] = ""
    st.session_state["last_case_id"] = case_id
    st.session_state["last_domain"] = "loan"
    st.session_state["last_query"] = query
    st.session_state["last_context"] = context
    st.session_state["last_profile_overrides"] = profile_overrides

    if use_replay and case_id in LOAN_CASE_META:
        cached = load_cached_demo_case(case_id)
        if cached is not None:
            record = dict(cached["audit_record"])
            # Give replayed run a fresh decision_id if none recorded in local ledger yet
            graph = _record_to_nx_graph(record)
            if get_audit_record(record["decision_id"]) is None:
                append_audit_record(record)
            if stage_slot is not None and record.get("stage_log"):
                with stage_slot:
                    for stg in record["stage_log"]:
                        actor_badge = "CODE" if stg.get("actor") == "code" else "LLM"
                        st.markdown(f"- `[{actor_badge}]` **{stg.get('stage')}** ({stg.get('duration_s')}s)")
            if progressive_graph_slot is not None:
                graph_html = _render_progressive_graph(graph, progressive_graph_slot, delay_s=0.35)
            else:
                graph_html = render_graph(graph, dark=True, height="420px")

            st.session_state["decision_card_state"] = "done"
            st.session_state["decision_id"] = record["decision_id"]
            st.session_state["audit_record"] = record
            st.session_state["graph_html"] = graph_html
            st.session_state["is_replay"] = True
            st.session_state["replay_meta"] = {
                "recorded_by_model": cached.get("recorded_by_model", "gemma4"),
                "recorded_at": cached.get("recorded_at", ""),
            }
            return True

    try:
        if stage_slot is not None:
            with stage_slot.status("Running Hybrid Audit Pipeline...", expanded=True) as status:
                st.write("`[CODE]` Extracting & verifying applicant facts + policy thresholds...")
                decision_obj, trace = run_decision_traced(
                    query=query,
                    context=context,
                    domain="loan",
                    variant="F",
                    use_feedback=True,
                    profile_overrides=profile_overrides,
                )
                for stg in trace.get("stage_log", []):
                    tag = "CODE" if stg.get("actor") == "code" else "LLM"
                    st.write(f"`[{tag}]` **{stg.get('stage')}** — `{stg.get('duration_s')}s`")
                t_g0 = time.perf_counter()
                graph = build_graph(decision_obj)
                g_dur = round(time.perf_counter() - t_g0, 4)
                st.write(f"`[CODE]` **Build evidence graph** — `{g_dur}s`")
                record = build_audit_record(query, decision_obj, graph)
                append_audit_record(record)
                st.write("`[CODE]` **Write audit record** — persisted to `data/audit_log.jsonl`")
                status.update(label="Hybrid Audit Complete", state="complete", expanded=False)
        else:
            decision_obj, _ = run_decision_traced(
                query=query,
                context=context,
                domain="loan",
                variant="F",
                use_feedback=True,
                profile_overrides=profile_overrides,
            )
            graph = build_graph(decision_obj)
            record = build_audit_record(query, decision_obj, graph)
            append_audit_record(record)

        if progressive_graph_slot is not None:
            graph_html = _render_progressive_graph(graph, progressive_graph_slot, delay_s=0.45)
        else:
            graph_html = render_graph(graph, dark=True, height="420px")

        st.session_state["decision_card_state"] = "done"
        st.session_state["decision_id"] = record["decision_id"]
        st.session_state["audit_record"] = record
        st.session_state["graph_html"] = graph_html
        st.session_state["is_replay"] = False
        st.session_state["replay_meta"] = None
        return True
    except (LLMConnectionError, LLMJSONError, Exception) as exc:
        logger.exception("Guided demo execution failed")
        st.session_state["decision_card_state"] = "error"
        st.session_state["card_error"] = str(exc)
        return False


def _render_guided_demo_tab(ollama_up: bool) -> None:
    cur_rec = st.session_state.get("audit_record")
    cur_state = st.session_state.get("decision_card_state", "idle")
    has_outcome = bool(
        cur_rec
        and (
            cur_rec.get("outcome") is not None
            or cur_rec.get("decision_id") in st.session_state["submitted_feedback_ids"]
        )
    )
    all_done = cur_state == "done" and has_outcome
    current_step = 5 if all_done else (3 if cur_state == "done" else 1)

    step_titles = [
        "Pick a case",
        "Run live audit",
        "Inspect the trail",
        "Reviewer outcome",
        "System learns",
    ]
    steps_html = []
    for idx, label in enumerate(step_titles, start=1):
        if all_done or idx < current_step:
            state, mark = "done", "✓"
        elif idx == current_step:
            state, mark = "active", str(idx)
        else:
            state, mark = "pending", str(idx)
        current_attr = ' aria-current="step"' if state == "active" else ""
        steps_html.append(
            f'<div class="tc-step is-{state}"{current_attr} role="listitem">'
            f'<span class="tc-step-n" aria-hidden="true">{mark}</span>'
            f'<span class="tc-step-label">{label}</span></div>'
        )
    st.markdown(
        '<div class="tc-steps" role="list" aria-label="Guided demo progress">'
        + "".join(steps_html)
        + "</div>",
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.0, 1.3], gap="large", border=True)

    with left_col:
        _panel_head(
            "Step 1 · Pick a loan case",
            "Each synthetic case isolates a different policy failure. Editable facts let you override extraction.",
        )

        case_options = list(LOAN_CASE_META.keys()) + ["UPLOAD"]
        case_labels = {
            k: f"{LOAN_CASE_META[k]['title']} — {LOAN_CASE_META[k]['subtitle']}"
            for k in LOAN_CASE_META
        }
        case_labels["UPLOAD"] = "Upload your own documents (uses Documents tab KB)"

        default_idx = (
            case_options.index(st.session_state["last_case_id"])
            if st.session_state.get("last_case_id") in case_options
            else 1
        )
        chosen_case = st.radio(
            "Loan application case",
            options=case_options,
            index=default_idx,
            format_func=lambda k: case_labels[k],
        )

        use_replay = st.toggle(
            "Use recorded run (replay mode when offline/slow)",
            value=not ollama_up,
            help="Replays a real recorded Gemma run from data/demo_cache/ with explicit replay labeling.",
        )

        profile_overrides: Dict[str, Any] = {}
        query = ""
        context: Any = []

        if chosen_case != "UPLOAD":
            case_bundle = load_loan_case(chosen_case)
            st.caption(f"**What this demonstrates:** {case_bundle['demonstrates']}")
            query = case_bundle["query"]
            context = case_bundle["context"]
            parsed_prof = parse_applicant(context)

            with st.expander("Case file documents & editable extracted facts", expanded=True):
                for item in context:
                    if not any(
                        p in item["source"].lower()
                        for p in ("policy", "regulatory")
                    ):
                        st.markdown(
                            f"**[{item['id']}] `{item['source']}`** (rel=`{item['reliability']}`): "
                            f"{item['text'][:180]}"
                        )
                st.markdown("**Editable extracted facts** · human-in-the-loop override")
                ec1, ec2 = st.columns(2)
                with ec1:
                    inc_src = parsed_prof.field_sources.get("monthly_income", {}).get("source", "none")
                    new_inc = st.number_input(
                        f"Monthly Income ({inc_src})",
                        min_value=0.0,
                        value=float(parsed_prof.monthly_income or 0.0),
                        step=100.0,
                        key=f"edit_inc_{chosen_case}",
                    )
                    debt_src = parsed_prof.field_sources.get("monthly_debt", {}).get("source", "none")
                    new_debt = st.number_input(
                        f"Monthly Debt ({debt_src})",
                        min_value=0.0,
                        value=float(parsed_prof.monthly_debt or 0.0),
                        step=50.0,
                        key=f"edit_debt_{chosen_case}",
                    )
                    score_src = parsed_prof.field_sources.get("credit_score", {}).get("source", "none")
                    new_score = st.number_input(
                        f"Credit Score ({score_src})",
                        min_value=300.0,
                        max_value=850.0,
                        value=float(parsed_prof.credit_score or 650.0),
                        step=5.0,
                        key=f"edit_score_{chosen_case}",
                    )
                with ec2:
                    loan_src = parsed_prof.field_sources.get("loan_amount", {}).get("source", "none")
                    new_loan = st.number_input(
                        f"Loan Amount ({loan_src})",
                        min_value=0.0,
                        value=float(parsed_prof.loan_amount or 0.0),
                        step=5000.0,
                        key=f"edit_loan_{chosen_case}",
                    )
                    prop_src = parsed_prof.field_sources.get("property_value", {}).get("source", "none")
                    new_prop = st.number_input(
                        f"Property Value ({prop_src})",
                        min_value=1.0,
                        value=float(parsed_prof.property_value or 100000.0),
                        step=5000.0,
                        key=f"edit_prop_{chosen_case}",
                    )
                    emp_src = parsed_prof.field_sources.get("employment_years", {}).get("source", "none")
                    new_emp = st.number_input(
                        f"Employment Years ({emp_src})",
                        min_value=0.0,
                        value=float(parsed_prof.employment_years or 0.0),
                        step=0.5,
                        key=f"edit_emp_{chosen_case}",
                    )
                new_proof = st.checkbox(
                    "Verified income proof attached (payslip / tax return)",
                    value=bool(parsed_prof.has_income_proof),
                    key=f"edit_proof_{chosen_case}",
                )

                # Only pass overrides if user actually changed a value from parsed_prof
                if abs(new_inc - float(parsed_prof.monthly_income or 0.0)) > 1e-3:
                    profile_overrides["monthly_income"] = new_inc
                if abs(new_debt - float(parsed_prof.monthly_debt or 0.0)) > 1e-3:
                    profile_overrides["monthly_debt"] = new_debt
                if abs(new_score - float(parsed_prof.credit_score or 650.0)) > 1e-3:
                    profile_overrides["credit_score"] = new_score
                if abs(new_loan - float(parsed_prof.loan_amount or 0.0)) > 1e-3:
                    profile_overrides["loan_amount"] = new_loan
                if abs(new_prop - float(parsed_prof.property_value or 100000.0)) > 1e-3:
                    profile_overrides["property_value"] = new_prop
                if abs(new_emp - float(parsed_prof.employment_years or 0.0)) > 1e-3:
                    profile_overrides["employment_years"] = new_emp
                if new_proof != bool(parsed_prof.has_income_proof):
                    profile_overrides["has_income_proof"] = new_proof
        else:
            if not st.session_state["kb_chunks"]:
                st.info("No documents uploaded yet. Upload files in the **Documents** tab or load sample loan docs below.")
                if st.button("Load Sample Loan Docs into KB", use_container_width=True):
                    n = _load_sample_loan_documents()
                    st.success(f"Loaded {n} loan documents.")
                    st.rerun()
            query = st.text_input(
                "Query over Uploaded Documents",
                value="Should loan application #L2 be approved?",
            )
            if st.session_state["kb_chunks"] and query.strip():
                hits = BM25Retriever(st.session_state["kb_chunks"]).retrieve(query, k=8)
                context = chunks_to_context(hits)
                st.caption(f"BM25 retrieved {len(context)} evidence chunks.")

        stage_slot = st.container()
        btn_c1, btn_c2 = st.columns(2)
        with btn_c1:
            run_live_clicked = st.button(
                "Run live audit", type="primary", use_container_width=True
            )
        with btn_c2:
            autoplay_clicked = st.button(
                "Auto-play demo: L2 → overturn → learn",
                use_container_width=True,
                help="Runs the policy-conflict case, records a reviewer overturn, and shows the learning delta.",
            )

    with right_col:
        _panel_head(
            "Step 2–5 · Live decision card",
            "Decision label, calibrated confidence, deterministic checks, then the audit trail and review loop.",
        )
        graph_placeholder = st.empty()

        if run_live_clicked:
            if not query or not context:
                st.warning("Please select a case or load documents first.")
            else:
                ok = _execute_guided_case(
                    chosen_case,
                    query,
                    context,
                    profile_overrides=profile_overrides or None,
                    use_replay=use_replay and not bool(profile_overrides),
                    progressive_graph_slot=graph_placeholder,
                    stage_slot=stage_slot,
                )
                if ok:
                    st.rerun()

        if autoplay_clicked:
            l2_bundle = load_loan_case("L2")
            ok = _execute_guided_case(
                "L2",
                l2_bundle["query"],
                l2_bundle["context"],
                use_replay=(not ollama_up or use_replay),
                progressive_graph_slot=graph_placeholder,
                stage_slot=stage_slot,
            )
            if ok and st.session_state.get("decision_id"):
                did = st.session_state["decision_id"]
                rec_now = get_audit_record(did)
                if rec_now and rec_now.get("outcome") is None:
                    update_confidence(did, False)
                    st.session_state["submitted_feedback_ids"].add(did)
                    st.session_state["learning_delta"] = {
                        "decision_id": did,
                        "category": rec_now.get("category", "loan:APPROVE"),
                        "old_cat_conf": 0.7,
                        "new_cat_conf": 0.56,
                        "source_deltas": [],
                        "reviewer_note": "Auto-play demo: reviewer overturned L2.",
                    }
                st.rerun()

        def _load_l2_cb() -> None:
            l2 = load_loan_case("L2")
            _execute_guided_case(
                "L2",
                l2["query"],
                l2["context"],
                use_replay=(not ollama_up or use_replay),
            )
            st.rerun()

        def _rerun_cb() -> None:
            q_r = st.session_state.get("last_query") or query
            c_r = st.session_state.get("last_context") or context
            cid_r = st.session_state.get("last_case_id") or chosen_case
            _execute_guided_case(
                cid_r,
                q_r,
                c_r,
                profile_overrides=st.session_state.get("last_profile_overrides"),
                use_replay=False if ollama_up else use_replay,
            )
            st.rerun()

        render_decision_card(
            st.session_state.get("decision_card_state", "idle"),
            st.session_state.get("audit_record"),
            key_prefix="guided",
            error_message=st.session_state.get("card_error", ""),
            is_replay=st.session_state.get("is_replay", False),
            replay_meta=st.session_state.get("replay_meta"),
            learning_delta=st.session_state.get("learning_delta"),
            on_load_example=_load_l2_cb,
            on_rerun=_rerun_cb,
        )

        # Step 3: Inspect the trail (rendered whenever card is done)
        active_rec = st.session_state.get("audit_record")
        if st.session_state.get("decision_card_state") == "done" and active_rec:
            st.divider()
            st.markdown("**Step 3 · Inspect the trail** — graph plus reverse provenance")
            if st.session_state.get("graph_html"):
                components.html(st.session_state["graph_html"], height=435)

            nodes_list = active_rec.get("evidence_graph", {}).get("nodes", [])
            if nodes_list:
                node_ids = [n["id"] for n in nodes_list]
                picked_node = st.selectbox(
                    "Inspect graph node (full text, source, reliability, reasoning usage)",
                    options=node_ids,
                    key=f"guided_node_pick_{active_rec['decision_id']}",
                )
                node_obj = next((n for n in nodes_list if n["id"] == picked_node), {})
                ev_match = next(
                    (e for e in active_rec.get("evidence", []) if e["id"] == picked_node), None
                )
                used_in = [
                    f"R{i}: {step}"
                    for i, step in enumerate(active_rec.get("reasoning_path", []), start=1)
                    if picked_node in step
                ]
                if ev_match:
                    st.markdown(
                        f"**{picked_node}** (`{ev_match.get('source')}` · date=`{ev_match.get('timestamp')}` · "
                        f"rel=`{ev_match.get('reliability')}`): {ev_match.get('content')}"
                    )
                else:
                    st.markdown(f"**{picked_node}**: {node_obj.get('title', '')}")
                if used_in:
                    st.caption("Used in reasoning steps: " + " | ".join(used_in))

            with st.expander("Why this decision? Chain from decision back to evidence"):
                st.markdown(
                    f"1. **Final label**: `{active_rec.get('decision_label')}` — {active_rec.get('decision')}"
                )
                for idx, step in enumerate(reversed(active_rec.get("reasoning_path", [])), start=2):
                    st.markdown(f"{idx}. ← {step}")
                for chk in active_rec.get("checks", []):
                    st.markdown(
                        f"- Code check `{chk['check_id']}` ({chk['name']}): `{chk['result_value']}` vs `{chk['threshold']}` (`{'Pass' if chk['passed'] else 'Fail'}`)"
                    )


def _render_decide_tab(scenarios: List[Dict[str, Any]], ollama_up: bool) -> None:
    left_col, right_col = st.columns([1.05, 1.25], gap="large", border=True)

    with left_col:
        _panel_head(
            "Decision input",
            "Choose a seeded scenario, paste your own evidence, or retrieve indexed documents with BM25.",
        )

        input_mode = st.radio(
            "Evidence source",
            options=["Seeded Demo Scenario", "Custom Text", "Use Uploaded Documents"],
            horizontal=True,
            key="decide_input_mode",
        )

        selected_query = ""
        selected_context: Any = ""
        selected_domain = "general"

        if input_mode == "Seeded Demo Scenario" and scenarios:
            labels = [f"{s['id']}: {s['title']}" for s in scenarios]
            choice = st.selectbox("Demo scenario (S1–S5)", options=labels)
            sc = scenarios[labels.index(choice)]
            selected_query = sc["query"]
            selected_context = sc["context"]
            selected_domain = sc.get("domain", "general")

            st.text_area("Scenario query", value=selected_query, height=75, disabled=True)
            preview = "\n".join(
                f"[{item['id']}] {item['source']} ({item.get('date', 'N/A')}, rel={item['reliability']}): {item['text']}"
                for item in selected_context
            )
            st.text_area("Context evidence", value=preview, height=150, disabled=True)

        elif input_mode == "Custom Text":
            selected_domain = st.selectbox("Domain", options=DOMAINS, index=0)
            selected_query = st.text_area(
                "Query",
                placeholder="Enter the decision question to evaluate...",
                height=80,
            )
            selected_context = st.text_area(
                "Evidence lines (one fact or rule per line)",
                placeholder="Meals up to $150 are auto-approved with receipt.\nReceipt for $120 submitted.",
                height=150,
            )

        else:
            selected_domain = st.selectbox("Domain", options=DOMAINS, index=1, key="decide_doc_domain")
            if not st.session_state["kb_chunks"]:
                st.info("No uploaded documents indexed yet.")
                if st.button("Load sample loan docs", key="decide_load_loan_docs"):
                    n = _load_sample_loan_documents()
                    st.success(f"Loaded {n} loan documents.")
                    st.rerun()

            selected_query = st.text_area(
                "Query over uploaded documents",
                placeholder="Example: Should loan application #L2 be approved?",
                height=85,
            )
            top_k = st.slider("Top-k retrieved chunks", min_value=2, max_value=10, value=6)
            if st.session_state["kb_chunks"] and selected_query.strip():
                retriever = BM25Retriever(st.session_state["kb_chunks"])
                hits = retriever.retrieve(selected_query, k=top_k)
                selected_context = chunks_to_context(hits)
                with st.expander(f"Retrieval preview · {len(hits)} chunks selected", expanded=True):
                    for ev in selected_context:
                        st.markdown(
                            f"**[{ev['id']}]** `{ev['source']}` (date=`{ev['date']}`, rel=`{ev['reliability']}`): {ev['text'][:180]}..."
                        )

        use_hybrid = st.checkbox(
            "Enable hybrid code rule verification (Variant F)",
            value=(selected_domain == "loan"),
        )

        if st.button("Run auditable decision", type="primary", use_container_width=True):
            if not str(selected_query).strip() or not selected_context:
                st.warning("Provide both a query and evidence context before running.")
            else:
                st.session_state["decision_card_state"] = "running"
                try:
                    with st.spinner("Gemma is analyzing evidence, checking conflicts, and verifying provenance..."):
                        variant_flag = "F" if use_hybrid else "D"
                        decision_obj, _ = run_decision_traced(
                            selected_query,
                            selected_context,
                            domain=selected_domain,
                            variant=variant_flag,
                            use_feedback=True,
                        )
                        graph = build_graph(decision_obj)
                        record = build_audit_record(selected_query, decision_obj, graph)
                        append_audit_record(record)
                        graph_html = render_graph(graph, dark=True)

                    st.session_state["decision_card_state"] = "done"
                    st.session_state["decision_id"] = record["decision_id"]
                    st.session_state["audit_record"] = record
                    st.session_state["graph_html"] = graph_html
                    st.session_state["is_replay"] = False
                    st.session_state["replay_meta"] = None
                    st.session_state["last_query"] = selected_query
                    st.session_state["last_context"] = selected_context
                    st.session_state["last_domain"] = selected_domain
                    st.rerun()
                except (LLMConnectionError, LLMJSONError, Exception) as exc:
                    logger.exception("Decision failure")
                    st.session_state["decision_card_state"] = "error"
                    st.session_state["card_error"] = str(exc)
                    st.rerun()

    with right_col:
        _panel_head(
            "Live decision card",
            "The four states are explicit: idle, running, done with provenance, or a recoverable error.",
        )

        def _load_l2_decide() -> None:
            l2 = load_loan_case("L2")
            _execute_guided_case(
                "L2", l2["query"], l2["context"], use_replay=(not ollama_up)
            )
            st.rerun()

        render_decision_card(
            st.session_state.get("decision_card_state", "idle"),
            st.session_state.get("audit_record"),
            key_prefix="decide",
            error_message=st.session_state.get("card_error", ""),
            is_replay=st.session_state.get("is_replay", False),
            replay_meta=st.session_state.get("replay_meta"),
            learning_delta=st.session_state.get("learning_delta"),
            on_load_example=_load_l2_decide,
        )


def _render_documents_tab() -> None:
    _section(
        "Workspace · knowledge base",
        "Local document knowledge base",
        "BM25 retrieval with version-family preservation. Every indexed chunk keeps its source, date, and reliability weight.",
    )
    col_up, col_ctrl = st.columns([1.3, 1.0], gap="large")

    with col_up:
        uploaded_files = st.file_uploader(
            "Upload .txt, .md, or text-based .pdf documents",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            new_added = 0
            for uf in uploaded_files:
                dest = DEFAULT_UPLOADS_DIR / Path(uf.name).name
                if not dest.exists() or dest.read_bytes() != uf.getvalue():
                    save_uploaded_file(uf.name, uf.getvalue())
                    st.session_state["doc_reliabilities"].setdefault(uf.name, 0.7)
                    new_added += 1
            if new_added > 0 or not st.session_state["kb_chunks"]:
                _rebuild_kb_index()

    with col_ctrl:
        if st.button("Load sample loan documents", use_container_width=True):
            n = _load_sample_loan_documents()
            st.success(f"Loaded {n} loan documents.")
            st.rerun()
        if st.button("Load expense / vendor documents", use_container_width=True):
            n = _load_general_sample_documents()
            st.success(f"Loaded {n} general policy docs.")
            st.rerun()
        if st.button("Clear knowledge base", use_container_width=True):
            removed = clear_knowledge_base()
            st.session_state["doc_reliabilities"] = {}
            st.session_state["kb_chunks"] = []
            st.session_state["kb_docs_meta"] = []
            st.info(f"Cleared {removed} files.")
            st.rerun()

    if DEFAULT_UPLOADS_DIR.exists():
        stored_files = [
            p for p in sorted(DEFAULT_UPLOADS_DIR.iterdir()) if p.is_file() and p.name != ".gitkeep"
        ]
    else:
        stored_files = []

    if stored_files:
        st.markdown("**Per-document reliability sliders**")
        changed = False
        for fp in stored_files:
            cur_val = float(st.session_state["doc_reliabilities"].get(fp.name, 0.7))
            new_val = st.slider(
                f"Reliability · `{fp.name}`",
                min_value=0.1,
                max_value=1.0,
                value=cur_val,
                step=0.05,
                key=f"rel_slider_{fp.name}",
            )
            if abs(new_val - cur_val) > 1e-6:
                st.session_state["doc_reliabilities"][fp.name] = new_val
                changed = True
        if changed or not st.session_state["kb_chunks"]:
            _rebuild_kb_index()

    chunks = st.session_state.get("kb_chunks", [])
    if chunks:
        st.markdown(f"**Indexed chunks · {len(chunks)}**")
        df_chunks = pd.DataFrame(
            [
                {
                    "chunk_id": c["chunk_id"],
                    "source": c["source"],
                    "date": c.get("date") or "N/A",
                    "reliability": c["reliability"],
                    "words": len(c["text"].split()),
                    "preview": c["text"][:140] + ("..." if len(c["text"]) > 140 else ""),
                }
                for c in chunks
            ]
        )
        st.dataframe(df_chunks, use_container_width=True, hide_index=True)

        st.markdown("**Test BM25 retrieval**")
        test_q = st.text_input(
            "Retrieval test query",
            value="lending policy maximum DTI credit score payslip",
        )
        if test_q.strip():
            hits = BM25Retriever(chunks).retrieve(test_q, k=6)
            for idx, h in enumerate(hits, start=1):
                st.markdown(
                    f"**E{idx}** · `{h['source']}` · date=`{h.get('date')}` · "
                    f"rel=`{h['reliability']}` · bm25=`{h['bm25_score']}` — {h['text'][:200]}"
                )
    else:
        st.info("Upload documents or click **Load Sample Loan Docs** to inspect chunks and test BM25 retrieval.")


def _render_graph_tab() -> None:
    _section(
        "Evidence",
        "Interactive evidence & attribution graph",
        "Follow a decision from document evidence through code checks and reasoning steps — then rank likely error sources without another LLM call.",
    )
    decision_id = st.session_state.get("decision_id")
    record = (
        (get_audit_record(decision_id) if decision_id else None)
        or st.session_state.get("audit_record")
    )

    if not record:
        st.info("Run a case in **Guided Demo** or **Decide** first to visualize its graph.")
    else:
        show_suspects = st.toggle("Show graph-based attribution suspects", value=False)
        graph = _record_to_nx_graph(record)
        highlight_ids: List[str] = []
        attr = None
        if show_suspects:
            attr = attribute_error_graph(record, verbalize_with_llm=False)
            highlight_ids = attr.get("suspects", [])[:2]

        st.markdown(
            """
            <div class="tc-legend" aria-label="Graph legend">
                <span class="tc-legend-item"><span class="tc-swatch tc-swatch-dot"></span>Document evidence</span>
                <span class="tc-legend-item"><span class="tc-swatch tc-swatch-hex"></span>Code rule check</span>
                <span class="tc-legend-item"><span class="tc-swatch tc-swatch-square"></span>Reasoning step</span>
                <span class="tc-legend-item"><span class="tc-swatch tc-swatch-diamond"></span>Decision</span>
                <span class="tc-legend-item"><span class="tc-swatch tc-swatch-line"></span>Conflict</span>
                <span class="tc-legend-item"><span class="tc-swatch tc-swatch-ring"></span>Attribution suspect</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        html_str = render_graph(graph, dark=True, highlight_ids=highlight_ids)
        components.html(html_str, height=480)

        col_det, col_sus = st.columns(2, gap="large")
        with col_det:
            st.markdown("**Node & provenance details**")
            ev_rows = record.get("evidence", [])
            if ev_rows:
                st.dataframe(pd.DataFrame(ev_rows), use_container_width=True, hide_index=True)
        with col_sus:
            st.markdown("**Graph-based suspect ranking**")
            if attr is None:
                attr = attribute_error_graph(record, verbalize_with_llm=False)
            ranked = attr.get("ranked", [])
            if ranked:
                st.dataframe(pd.DataFrame(ranked), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Before vs. after the graph")
    if record:
        bw = int(record.get("audit_bytes_without_graph", 0))
        bg = int(record.get("audit_bytes_with_graph", 0))
        c1, c2, c3 = st.columns(3)
        c1.metric("Audit bytes without graph", f"{bw:,} B")
        c2.metric("Audit bytes with graph", f"{bg:,} B", delta=f"+{max(0, bg - bw):,} B storage overhead")
        c3.metric("Graph attribution LLM cost", "0 tokens", delta="vs O(N) LLM scan")

    # Show benchmark graph-vs-no-graph figures if any run exists
    if RESULTS_ROOT.exists():
        run_dirs = sorted(
            [d for d in RESULTS_ROOT.iterdir() if d.is_dir() and (d / "metrics.json").exists()],
            key=lambda d: (load_metrics(d).get("dry_run", False), -(d / "metrics.json").stat().st_mtime),
        )
        if run_dirs:
            m = load_metrics(run_dirs[0])
            figs = build_plotly_figures(m)
            for key in ("attribution_comparison", "lineage_scaling", "audit_bytes_comparison"):
                if key in figs:
                    st.plotly_chart(figs[key], use_container_width=True, key=f"graph_tab_{key}")


def _render_audit_ledger_tab() -> None:
    _section(
        "Workspace · audit",
        "Audit ledger, outcomes & lineage",
        "Every decision is an append-only record. Filter the trail, record a reviewer outcome, and trace how a source influenced past decisions.",
    )
    records = load_all_audit_records()

    if not records:
        st.info("No audit records found in `data/audit_log.jsonl` yet.")
    else:
        f1, f2, f3 = st.columns(3)
        domains = ["ALL"] + sorted({str(r.get("domain", "general")) for r in records})
        labels = ["ALL", "APPROVE", "REJECT", "ESCALATE"]
        outcomes = ["ALL", "Pending", "Confirmed", "Overturned"]

        with f1:
            dom_f = st.selectbox("Filter domain", options=domains)
        with f2:
            lbl_f = st.selectbox("Filter label", options=labels)
        with f3:
            out_f = st.selectbox("Filter outcome", options=outcomes)

        filtered = []
        for r in reversed(records):
            if dom_f != "ALL" and r.get("domain", "general") != dom_f:
                continue
            if lbl_f != "ALL" and r.get("decision_label") != lbl_f:
                continue
            o = r.get("outcome")
            if out_f == "Pending" and o is not None:
                continue
            if out_f == "Confirmed" and o is not True:
                continue
            if out_f == "Overturned" and o is not False:
                continue
            filtered.append(r)

        if filtered:
            df = pd.DataFrame(
                [
                    {
                        "decision_id": r["decision_id"],
                        "timestamp": r.get("timestamp", "")[:19],
                        "domain": r.get("domain", "general"),
                        "label": r.get("decision_label", ""),
                        "confidence": r.get("confidence_at_decision"),
                        "conflicts": len(r.get("conflicts_detected", [])),
                        "outcome": "Pending" if r.get("outcome") is None else ("Confirmed" if r.get("outcome") else "Overturned"),
                        "query": (r.get("input_query") or "")[:70],
                    }
                    for r in filtered
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

            id_options = [r["decision_id"] for r in filtered]
            chosen_id = st.selectbox("Inspect decision record", options=id_options)
            selected_rec = get_audit_record(chosen_id)

            if selected_rec:
                dl1, dl2, _ = st.columns([1, 1, 2])
                with dl1:
                    st.download_button(
                        "Download audit record (JSON)",
                        data=json.dumps(selected_rec, indent=2, ensure_ascii=False),
                        file_name=f"trustchain_audit_{chosen_id[:8]}.json",
                        mime="application/json",
                        use_container_width=True,
                    )
                with dl2:
                    st.download_button(
                        "Download audit report (Markdown)",
                        data=_format_audit_markdown(selected_rec),
                        file_name=f"trustchain_report_{chosen_id[:8]}.md",
                        mime="text/markdown",
                        use_container_width=True,
                    )

                c_left, c_right = st.columns([1.2, 1.0], gap="large")
                with c_left:
                    with st.expander("Full audit record JSON", expanded=True):
                        st.json(selected_rec)
                with c_right:
                    st.markdown("**Reviewer outcome & dual error attribution**")
                    submitted = (
                        selected_rec.get("outcome") is not None
                        or chosen_id in st.session_state["submitted_feedback_ids"]
                    )
                    if not submitted:
                        b1, b2 = st.columns(2)
                        with b1:
                            c_ok = st.button("Confirm decision", key=f"led_ok_{chosen_id}", use_container_width=True)
                        with b2:
                            c_bad = st.button("Overturn decision", key=f"led_bad_{chosen_id}", use_container_width=True)
                        if c_ok or c_bad:
                            try:
                                with st.spinner("Updating confidence and attributing errors..."):
                                    update_confidence(chosen_id, bool(c_ok))
                                st.session_state["submitted_feedback_ids"].add(chosen_id)
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Could not update outcome: {exc}")
                    else:
                        out_str = "Reviewer confirmed" if selected_rec.get("outcome") else "Reviewer overturned"
                        st.success(
                            f"Outcome: **{out_str}** · post-decision category confidence: "
                            f"`{selected_rec.get('post_decision_confidence')}`"
                        )
                        if selected_rec.get("outcome") is False:
                            llm_attr = selected_rec.get("error_attribution_llm")
                            gr_attr = selected_rec.get("error_attribution_graph")
                            if gr_attr:
                                st.warning(f"**Graph-Based Attribution:** {gr_attr.get('summary')}")
                            if llm_attr:
                                st.error(f"**LLM-Only Attribution:** {llm_attr.get('summary')}")

    st.divider()
    col_rel, col_lin = st.columns(2, gap="large")
    with col_rel:
        st.markdown("**Source reliability leaderboard** · `data/source_reliability.json`")
        src_db = load_source_reliability_db()
        if src_db:
            rows = [
                {
                    "source": src,
                    "posterior_mean": info.get("posterior_mean"),
                    "alpha": info.get("alpha"),
                    "beta": info.get("beta"),
                    "updates": info.get("updates"),
                }
                for src, info in src_db.items()
                if isinstance(info, dict)
            ]
            rows.sort(key=lambda x: -(x["posterior_mean"] or 0.0))
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.caption("No source reliability updates recorded yet.")

    with col_lin:
        st.markdown("**Cross-decision lineage** · impact of this source")
        known_sources = sorted(
            {
                ev.get("source")
                for r in records
                for ev in r.get("evidence", [])
                if isinstance(ev, dict) and ev.get("source") and ev.get("source") != "rules_engine"
            }
        )
        if known_sources:
            target_src = st.selectbox("Select evidence source", options=known_sources)
            impacted = impact_of_source(target_src)
            st.caption(f"`{target_src}` influenced **{len(impacted)}** recorded decision(s) (0 LLM calls):")
            if impacted:
                st.dataframe(pd.DataFrame(impacted), use_container_width=True, hide_index=True)
        else:
            st.caption("Run at least one decision to populate source lineage.")


def _render_benchmarks_tab() -> None:
    _section(
        "Workspace · evaluation",
        "Benchmark suite & ablations",
        "Six pipeline variants (A–F) measured on the same seeded scenarios: accuracy, conflict F1, provenance integrity, calibration, and latency.",
    )
    if not RESULTS_ROOT.exists():
        st.info("No benchmark results found yet. Run: `python -m benchmarks.run --limit 20 --variants A B C D E F`")
        return

    run_dirs = sorted(
        [d for d in RESULTS_ROOT.iterdir() if d.is_dir() and (d / "metrics.json").exists()],
        key=lambda d: (load_metrics(d).get("dry_run", False), -(d / "metrics.json").stat().st_mtime),
    )
    if not run_dirs:
        st.info("No benchmark results found yet. Run: `python -m benchmarks.run --limit 20 --variants A B C D E F`")
        return

    names = [d.name for d in run_dirs]
    chosen_name = st.selectbox("Select Benchmark Run", options=names)
    selected_dir = RESULTS_ROOT / chosen_name
    metrics_data = load_metrics(selected_dir)
    runs_by_variant = load_variant_runs(selected_dir)

    mode_chip = format_run_mode_chip(metrics_data)
    chip_tone = "warn" if metrics_data.get("dry_run") else "live"
    st.markdown(
        f"{_status_pill(mode_chip, chip_tone)} &nbsp; "
        f"`model={metrics_data.get('model')}` &nbsp; · &nbsp; "
        f"`scenarios={metrics_data.get('scenario_count')}` &nbsp; · &nbsp; "
        f"`seed={metrics_data.get('seed')}`",
        unsafe_allow_html=True,
    )
    if metrics_data.get("dry_run"):
        st.warning("Viewing a **Mock LLM (pipeline harness)** benchmark (`dry_run=True`). Run `python -m benchmarks.run --limit 20 --variants A B C D E F` for live Ollama results.")

    ablation_rows = build_ablation_rows(metrics_data, runs_by_variant=runs_by_variant)
    table_rows = []
    for row_label, vm in ablation_rows:
        acc_ci = vm.get("bootstrap_ci_95", {}).get("accuracy")
        acc_ci_str = f"[{acc_ci[0]:.3f}, {acc_ci[1]:.3f}]" if acc_ci and len(acc_ci) >= 2 else "N/A"
        table_rows.append(
            {
                "Variant": row_label,
                "N": vm["count"],
                "Accuracy": vm["decision"]["accuracy"],
                "Acc 95% CI": acc_ci_str,
                "Macro-F1": vm["decision"]["macro_f1"],
                "Conflict F1": vm["conflict"]["conflict_f1"],
                "Loan Arith. Acc": vm.get("hybrid", {}).get("loan_arithmetic_accuracy"),
                "Rule Verif. Rate": vm.get("hybrid", {}).get("rule_verification_rate"),
                "Prov. Integrity": vm["provenance"]["provenance_integrity_rate"],
                "ECE": vm["calibration"]["ece"],
                "Brier": vm["calibration"]["brier_score"],
                "Latency (s)": vm["resources"]["latency_mean_s"],
            }
        )
    if table_rows:
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    attr = metrics_data.get("attribution", {})
    if attr and attr.get("llm_only") and attr.get("graph_based"):
        lo = attr["llm_only"]
        gb = attr["graph_based"]
        n_attr = attr.get("evaluated_cases", 0)
        st.markdown("##### Error attribution comparison")
        attr_df = pd.DataFrame(
            [
                {
                    "Method": "LLM-Only",
                    "N": lo.get("evaluated_cases", n_attr),
                    "Top-1": lo.get("top_1_accuracy"),
                    "Top-2": lo.get("top_2_accuracy"),
                    "Mean Tokens": lo.get("tokens_mean"),
                },
                {
                    "Method": "Graph-Based",
                    "N": gb.get("evaluated_cases", n_attr),
                    "Top-1": gb.get("top_1_accuracy"),
                    "Top-2": gb.get("top_2_accuracy"),
                    "Mean Tokens": gb.get("tokens_mean"),
                },
            ]
        )
        st.dataframe(attr_df, use_container_width=True, hide_index=True)
        if metrics_data.get("dry_run"):
            st.caption(
                "Note: Error attribution here ran against `Mock LLM (pipeline harness)`, whose responder returns the planted `misleading_evidence_id`; treat LLM-only numbers as a harness check rather than live model performance."
            )

    compare_runs = [load_metrics(d) for d in run_dirs[:2]] if len(run_dirs) >= 2 else None
    figs = build_plotly_figures(metrics_data, compare_runs=compare_runs)
    for key, fig in figs.items():
        st.plotly_chart(fig, use_container_width=True, key=f"bench_{chosen_name}_{key}")

    report_path = selected_dir / "report.md"
    if report_path.exists():
        with st.expander("Generated Markdown report · `report.md`"):
            st.markdown(report_path.read_text(encoding="utf-8"))


def _render_about_tab() -> None:
    _section(
        "About",
        "What TrustChain AI is — and is not",
        "Decision support for high-stakes approvals where a human stays accountable. Synthetic data, local inference, no black box.",
    )
    st.markdown(
        """
        **TrustChain AI** is decision support for high-stakes approvals (loans, claims, vendor/access approvals) where a **human stays accountable**.
        All demo data is synthetic, and inference runs 100% locally via Gemma in Ollama so sensitive applicant documents never leave your machine.

        > **"RAG finds the documents. TrustChain makes the decision defensible."**

        ### Hybrid architecture: LLM reads, code computes, code verifies
        | Job | Performed By |
        | --- | --- |
        | Read unstructured policy text & extract candidate rules with verbatim quotes | **LLM** (`rules/extract.py`, with regex fallback) |
        | Verify every extracted rule quote & numeric value exists in cited chunk | **Code** (`verify_rule_against_chunk`) |
        | Parse applicant facts & detect >10% document income discrepancies | **Code** (`rules/applicant.py`) |
        | Compute exact DTI, LTV, credit score, tenure, conditional thresholds | **Code** (`rules/engine.py`) |
        | Resolve cross-version policy conflicts (prefer newer, cap confidence) & label | **Code** (`rules/resolve.py`) |
        | Plain-language applicant decline/approval reasons | **Code Templates** (`rules/reasons.py`) |
        | Soft narrative synthesis, missing-info prompts & error explanation | **LLM** (`engine/decision.py`) |

        ### Why TrustChain is not plain RAG or a chatbot
        - **Plain chatbot**: no provenance, no arithmetic verification, no audit log, no learning loop.
        - **Plain RAG**: finds relevant chunks, but lets the LLM do math, skip outdated-version conflicts, and fabricate confidence.
        - **TrustChain AI**: enforces provenance overwrite, verifies rules against verbatim quotes, computes exact checks in Python, builds an evidence graph for attribution and $O(1)$ lineage, and learns per-source Beta reliability from real reviewer outcomes.
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="TrustChain AI",
        page_icon=str(PROJECT_ROOT / "ui" / "favicon.png"),
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_styles()
    register_plotly_theme()
    _init_session_state()

    cfg = get_llm_config()
    ollama_up = ping()
    _render_hero_banner(cfg["model"], ollama_up)

    scenarios = load_demo_scenarios()
    tab_demo, tab_decide, tab_graph, tab_workspace, tab_about = st.tabs(
        [
            "Guided Demo",
            "Decide",
            "Evidence",
            "Workspace",
            "About",
        ]
    )

    with tab_demo:
        _render_guided_demo_tab(ollama_up)
    with tab_decide:
        _render_decide_tab(scenarios, ollama_up)
    with tab_graph:
        _render_graph_tab()
    with tab_workspace:
        sub_docs, sub_ledger, sub_bench = st.tabs(
            ["Documents", "Audit ledger", "Benchmarks"]
        )
        with sub_docs:
            _render_documents_tab()
        with sub_ledger:
            _render_audit_ledger_tab()
        with sub_bench:
            _render_benchmarks_tab()
    with tab_about:
        _render_about_tab()

    st.markdown(
        '<div class="tc-footer">'
        "<span>TrustChain AI · local-first decision audit</span>"
        "<span>synthetic data · no cloud inference</span>"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
