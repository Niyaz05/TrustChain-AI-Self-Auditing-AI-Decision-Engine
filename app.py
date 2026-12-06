"""TrustChain AI interactive web application (dark glass hero + 6-tab layout)."""

import html as html_lib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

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
from benchmarks.report import RESULTS_ROOT, build_plotly_figures, load_metrics
from engine.decision import run_decision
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
from ui.styles import inject_styles
from viz.pyvis_render import render_graph

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
SCENARIOS_PATH = PROJECT_ROOT / "data" / "scenarios.json"
SAMPLE_DOCS_DIR = PROJECT_ROOT / "data" / "sample_docs"

DOMAINS = [
    "general",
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


def _load_sample_documents() -> int:
    """Copy sample documents from data/sample_docs/ into data/uploads/ and index them."""
    if not SAMPLE_DOCS_DIR.exists():
        return 0
    count = 0
    for sample in sorted(SAMPLE_DOCS_DIR.iterdir()):
        if sample.is_file():
            save_uploaded_file(sample.name, sample.read_bytes())
            st.session_state["doc_reliabilities"].setdefault(sample.name, 0.7)
            count += 1
    _rebuild_kb_index()
    return count


def _make_confidence_gauge(confidence: float, label: str) -> go.Figure:
    """Create a dark-themed Plotly radial gauge for decision confidence."""
    bar_color = "#10B981" if confidence >= 0.7 else ("#F59E0B" if confidence >= 0.4 else "#EF4444")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(confidence * 100, 1),
            number={"suffix": "%", "font": {"size": 28, "color": "#F8FAFC"}},
            title={"text": f"Calibrated Confidence ({label})", "font": {"size": 13, "color": "#94A3B8"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748B"},
                "bar": {"color": bar_color},
                "bgcolor": "rgba(15, 23, 42, 0.8)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.25)",
                "steps": [
                    {"range": [0, 40], "color": "rgba(239, 68, 68, 0.14)"},
                    {"range": [40, 70], "color": "rgba(245, 158, 11, 0.14)"},
                    {"range": [70, 100], "color": "rgba(16, 185, 129, 0.14)"},
                ],
            },
        )
    )
    fig.update_layout(
        height=210,
        margin=dict(l=20, r=20, t=35, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E5E7EB"},
    )
    return fig


def _record_to_nx_graph(record: Dict[str, Any]):
    """Rebuild a NetworkX graph from an audit record for rendering."""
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
    )
    return build_graph(decision)


def _init_session_state() -> None:
    defaults = {
        "decision_id": None,
        "audit_record": None,
        "graph_html": None,
        "submitted_feedback_ids": set(),
        "doc_reliabilities": {},
        "kb_chunks": [],
        "kb_docs_meta": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_hero_banner(model_name: str, ollama_up: bool) -> None:
    status_chip = (
        '<span class="tc-chip tc-chip-green">● Ollama Connected</span>'
        if ollama_up
        else '<span class="tc-chip tc-chip-red">● Ollama Offline</span>'
    )
    model_chip = f'<span class="tc-chip tc-chip-blue">Model: {html_lib.escape(model_name)}</span>'
    local_chip = '<span class="tc-chip tc-chip-gray">100% Local Audit Engine</span>'
    st.markdown(
        f"""
        <div class="tc-hero">
            <div>
                <div class="tc-hero-title">TrustChain AI</div>
                <div class="tc-hero-sub">
                    Auditable AI Decision Engine — Evidence Provenance, Conflict Detection,
                    Graph Lineage &amp; Outcome-Driven Learning
                </div>
            </div>
            <div class="tc-chips">
                {status_chip}
                {model_chip}
                {local_chip}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_decide_tab(scenarios: List[Dict[str, Any]]) -> None:
    left_col, right_col = st.columns([1.05, 1.25], gap="large")

    with left_col:
        st.markdown('<div class="tc-card">', unsafe_allow_html=True)
        st.subheader("1. Decision Input")

        input_mode = st.radio(
            "Evidence Source",
            options=["Seeded Demo Scenario", "Custom Text", "Use Uploaded Documents"],
            horizontal=True,
        )

        selected_query = ""
        selected_context: Any = ""
        selected_domain = "general"

        if input_mode == "Seeded Demo Scenario" and scenarios:
            labels = [f"{s['id']}: {s['title']}" for s in scenarios]
            choice = st.selectbox("Select Demo Scenario (S1-S5)", options=labels)
            sc = scenarios[labels.index(choice)]
            selected_query = sc["query"]
            selected_context = sc["context"]
            selected_domain = sc.get("domain", "general")

            st.text_area("Scenario Query", value=selected_query, height=75, disabled=True)
            preview = "\n".join(
                f"[{item['id']}] {item['source']} ({item.get('date', 'N/A')}, rel={item['reliability']}): {item['text']}"
                for item in selected_context
            )
            st.text_area("Context Evidence", value=preview, height=150, disabled=True)

        elif input_mode == "Custom Text":
            selected_domain = st.selectbox("Domain", options=DOMAINS, index=0)
            selected_query = st.text_area(
                "Query",
                placeholder="Enter the decision question to evaluate...",
                height=80,
            )
            selected_context = st.text_area(
                "Evidence Lines (one fact or rule per line)",
                placeholder="Meals up to $150 are auto-approved with receipt.\nReceipt for $120 submitted.",
                height=150,
            )

        else:
            selected_domain = st.selectbox("Domain", options=DOMAINS, index=1)
            if not st.session_state["kb_chunks"]:
                st.info("No uploaded documents indexed yet.")
                if st.button("Load 3 Sample Policy Docs"):
                    loaded_n = _load_sample_documents()
                    st.success(f"Loaded and indexed {loaded_n} sample documents.")
                    st.rerun()

            selected_query = st.text_area(
                "Query over Uploaded Documents",
                placeholder="Example: Can Employee #312's $420 client workshop travel claim be auto-approved?",
                height=85,
            )
            top_k = st.slider("Top-k Retrieved Chunks", min_value=2, max_value=10, value=6)
            if st.session_state["kb_chunks"] and selected_query.strip():
                retriever = BM25Retriever(st.session_state["kb_chunks"])
                hits = retriever.retrieve(selected_query, k=top_k)
                selected_context = chunks_to_context(hits)
                with st.expander(f"Retrieval Preview ({len(hits)} chunks selected)", expanded=True):
                    for ev in selected_context:
                        st.markdown(
                            f"**[{ev['id']}]** `{ev['source']}` (date=`{ev['date']}`, rel=`{ev['reliability']}`): {ev['text'][:180]}..."
                        )

        if st.button("Run Auditable Decision", type="primary", use_container_width=True):
            if not str(selected_query).strip() or not selected_context:
                st.warning("Provide both a query and evidence context before running.")
            else:
                try:
                    with st.spinner("Gemma is analyzing evidence, checking conflicts, and verifying provenance..."):
                        decision_obj = run_decision(
                            selected_query, selected_context, domain=selected_domain
                        )
                        graph = build_graph(decision_obj)
                        record = build_audit_record(selected_query, decision_obj, graph)
                        append_audit_record(record)
                        graph_html = render_graph(graph, dark=True)

                    st.session_state["decision_id"] = record["decision_id"]
                    st.session_state["audit_record"] = record
                    st.session_state["graph_html"] = graph_html
                    st.rerun()
                except LLMConnectionError as exc:
                    st.error(
                        f"Ollama unreachable: {exc} Start the local server with `ollama serve`."
                    )
                except LLMJSONError as exc:
                    st.error(
                        f"Model failed to return valid JSON: {exc}. Try running again or switching `LLM_MODEL` in `.env`."
                    )
                except Exception as exc:
                    logger.exception("Decision failure")
                    st.error(f"Decision error: {exc}")

        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="tc-card">', unsafe_allow_html=True)
        st.subheader("2. Live Decision Card")

        decision_id = st.session_state.get("decision_id")
        record = (
            (get_audit_record(decision_id) if decision_id else None)
            or st.session_state.get("audit_record")
        )

        if not record:
            st.info("Run a scenario, custom prompt, or document query on the left to inspect the auditable decision.")
        else:
            lbl = record.get("decision_label", "ESCALATE")
            conf = float(record.get("confidence_at_decision", 0.0))
            usage = record.get("usage", {})

            st.markdown(
                f'<span class="tc-badge-lg tc-badge-{html_lib.escape(lbl)}">{html_lib.escape(lbl)}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"#### {record.get('decision', '')}")

            st.plotly_chart(
                _make_confidence_gauge(conf, lbl),
                use_container_width=True,
                key=f"gauge_{record['decision_id']}",
            )

            ev_cnt = len(record.get("evidence", []))
            cf_cnt = len(record.get("conflicts_detected", []))
            ms_cnt = len(record.get("missing_info", []))
            tok_total = int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0))
            lat_s = float(usage.get("latency_s", 0.0))

            st.markdown(
                f"""
                <div class="tc-tile-grid">
                    <div class="tc-tile"><div class="tc-tile-label">Evidence</div><div class="tc-tile-value">{ev_cnt}</div></div>
                    <div class="tc-tile"><div class="tc-tile-label">Conflicts</div><div class="tc-tile-value">{cf_cnt}</div></div>
                    <div class="tc-tile"><div class="tc-tile-label">Missing Info</div><div class="tc-tile-value">{ms_cnt}</div></div>
                    <div class="tc-tile"><div class="tc-tile-label">Latency / Tok</div><div class="tc-tile-value">{lat_s:.1f}s · {tok_total}</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            conflicts = record.get("conflicts_detected", [])
            if conflicts:
                for c in conflicts:
                    st.error(
                        f"🔴 **Conflict ({c['evidence_a']} ↔ {c['evidence_b']}):** {c['description']}"
                    )

            missing = record.get("missing_info", [])
            if missing:
                for m in missing:
                    st.info(f"ℹ️ **Missing Info:** {m}")

            constraints = record.get("policy_constraints", [])
            if constraints:
                st.markdown("**Policy Constraints**")
                for rule in constraints:
                    st.markdown(f"- {rule}")

            st.markdown("**Reasoning Path**")
            steps = record.get("reasoning_path", [])
            if steps:
                step_html = "".join(
                    f'<div class="tc-step" data-step="R{i}">{html_lib.escape(step)}</div>'
                    for i, step in enumerate(steps, start=1)
                )
                st.markdown(f'<div class="tc-stepper">{step_html}</div>', unsafe_allow_html=True)

            # Inline quick feedback
            st.divider()
            already_submitted = (
                record.get("outcome") is not None
                or record["decision_id"] in st.session_state["submitted_feedback_ids"]
            )
            if not already_submitted:
                fb1, fb2 = st.columns(2)
                with fb1:
                    ok_btn = st.button("✅ Correct Outcome", key=f"dec_ok_{record['decision_id']}", use_container_width=True)
                with fb2:
                    bad_btn = st.button("❌ Incorrect Outcome", key=f"dec_bad_{record['decision_id']}", use_container_width=True)
                if ok_btn or bad_btn:
                    try:
                        with st.spinner("Updating category confidence, Beta reliability, and error attribution..."):
                            update_confidence(record["decision_id"], bool(ok_btn))
                        st.session_state["submitted_feedback_ids"].add(record["decision_id"])
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Feedback update failed: {exc}")
            else:
                out_lbl = "✅ Correct" if record.get("outcome") else "❌ Incorrect"
                st.success(
                    f"Recorded Outcome: **{out_lbl}** · Post-Decision Category Confidence: "
                    f"`{record.get('post_decision_confidence')}`"
                )
                if record.get("outcome") is False and record.get("error_attribution"):
                    st.warning(f"**Attribution:** {record.get('error_attribution')}")

        st.markdown("</div>", unsafe_allow_html=True)


def _render_documents_tab() -> None:
    st.subheader("Local Document Knowledge Base (BM25 + Version-Family Preservation)")
    col_up, col_ctrl = st.columns([1.4, 1.0], gap="large")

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
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Load Sample Docs", use_container_width=True):
                n = _load_sample_documents()
                st.success(f"Loaded {n} sample documents into knowledge base.")
                st.rerun()
        with c2:
            if st.button("Clear Knowledge Base", use_container_width=True):
                removed = clear_knowledge_base()
                st.session_state["doc_reliabilities"] = {}
                st.session_state["kb_chunks"] = []
                st.session_state["kb_docs_meta"] = []
                st.info(f"Cleared {removed} files from data/uploads/.")
                st.rerun()

    # Per-document reliability sliders
    if DEFAULT_UPLOADS_DIR.exists():
        stored_files = [
            p for p in sorted(DEFAULT_UPLOADS_DIR.iterdir()) if p.is_file() and p.name != ".gitkeep"
        ]
    else:
        stored_files = []

    if stored_files:
        st.markdown("**Per-Document Reliability Sliders**")
        changed = False
        for fp in stored_files:
            cur_val = float(st.session_state["doc_reliabilities"].get(fp.name, 0.7))
            new_val = st.slider(
                f"Reliability: `{fp.name}`",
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
        st.markdown(f"**Indexed Chunks ({len(chunks)})**")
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

        st.markdown("**Test BM25 Retrieval**")
        test_q = st.text_input(
            "Retrieval test query",
            value="client workshop travel claims auto-approved",
        )
        if test_q.strip():
            hits = BM25Retriever(chunks).retrieve(test_q, k=6)
            for idx, h in enumerate(hits, start=1):
                st.markdown(
                    f"**E{idx}** · `{h['source']}` · date=`{h.get('date')}` · "
                    f"rel=`{h['reliability']}` · bm25=`{h['bm25_score']}` — {h['text'][:200]}"
                )
    else:
        st.info("Upload documents or click **Load Sample Docs** to inspect chunks and test BM25 retrieval.")


def _render_graph_tab() -> None:
    st.subheader("Interactive Evidence, Reasoning & Attribution Graph")
    decision_id = st.session_state.get("decision_id")
    record = (
        (get_audit_record(decision_id) if decision_id else None)
        or st.session_state.get("audit_record")
    )

    if not record:
        st.info("Run a decision in the **Decide** tab first to visualize its evidence graph.")
        return

    show_suspects = st.toggle("Show graph-based attribution suspects", value=False)
    graph = _record_to_nx_graph(record)
    highlight_ids: List[str] = []
    attr = None
    if show_suspects:
        attr = attribute_error_graph(record, verbalize_with_llm=False)
        highlight_ids = attr.get("suspects", [])[:2]

    st.markdown(
        """
        <div class="tc-chips" style="margin-bottom:0.65rem;">
            <span class="tc-chip tc-chip-blue">● Blue Ellipse: Evidence (size = reliability)</span>
            <span class="tc-chip tc-chip-gray">■ Gray Box: Reasoning Step</span>
            <span class="tc-chip tc-chip-green">◆ Diamond: Decision (Green ≥0.7 / Amber ≥0.4 / Red &lt;0.4)</span>
            <span class="tc-chip tc-chip-red">- - Red Dashed: Conflict</span>
            <span class="tc-chip tc-chip-amber">◎ Gold Border: Attribution Suspect</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    html_str = render_graph(graph, dark=True, highlight_ids=highlight_ids)
    components.html(html_str, height=480)

    col_det, col_sus = st.columns(2, gap="large")
    with col_det:
        st.markdown("**Node & Provenance Details**")
        ev_rows = record.get("evidence", [])
        if ev_rows:
            st.dataframe(pd.DataFrame(ev_rows), use_container_width=True, hide_index=True)
    with col_sus:
        st.markdown("**Graph-Based Suspect Ranking**")
        if attr is None:
            attr = attribute_error_graph(record, verbalize_with_llm=False)
        ranked = attr.get("ranked", [])
        if ranked:
            st.dataframe(pd.DataFrame(ranked), use_container_width=True, hide_index=True)
        else:
            st.caption("No evidence nodes to score.")


def _render_audit_ledger_tab() -> None:
    st.subheader("Audit Ledger, Feedback, Source Reliability & Cross-Decision Lineage")
    records = load_all_audit_records()

    if not records:
        st.info("No audit records found in `data/audit_log.jsonl` yet. Run a decision in the **Decide** tab.")
    else:
        f1, f2, f3 = st.columns(3)
        domains = ["ALL"] + sorted({str(r.get("domain", "general")) for r in records})
        labels = ["ALL", "APPROVE", "REJECT", "ESCALATE"]
        outcomes = ["ALL", "Pending", "Correct", "Incorrect"]

        with f1:
            dom_f = st.selectbox("Filter Domain", options=domains)
        with f2:
            lbl_f = st.selectbox("Filter Label", options=labels)
        with f3:
            out_f = st.selectbox("Filter Outcome", options=outcomes)

        filtered = []
        for r in reversed(records):
            if dom_f != "ALL" and r.get("domain", "general") != dom_f:
                continue
            if lbl_f != "ALL" and r.get("decision_label") != lbl_f:
                continue
            o = r.get("outcome")
            if out_f == "Pending" and o is not None:
                continue
            if out_f == "Correct" and o is not True:
                continue
            if out_f == "Incorrect" and o is not False:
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
                        "outcome": "Pending" if r.get("outcome") is None else ("Correct" if r.get("outcome") else "Incorrect"),
                        "query": (r.get("input_query") or "")[:75],
                    }
                    for r in filtered
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

            id_options = [r["decision_id"] for r in filtered]
            chosen_id = st.selectbox("Inspect Decision Record", options=id_options)
            selected_rec = get_audit_record(chosen_id)

            if selected_rec:
                c_left, c_right = st.columns([1.2, 1.0], gap="large")
                with c_left:
                    with st.expander("Full Audit Record JSON", expanded=True):
                        st.json(selected_rec)
                with c_right:
                    st.markdown("**Record Outcome & Dual Error Attribution**")
                    submitted = (
                        selected_rec.get("outcome") is not None
                        or chosen_id in st.session_state["submitted_feedback_ids"]
                    )
                    if not submitted:
                        b1, b2 = st.columns(2)
                        with b1:
                            c_ok = st.button("✅ Correct", key=f"led_ok_{chosen_id}", use_container_width=True)
                        with b2:
                            c_bad = st.button("❌ Incorrect", key=f"led_bad_{chosen_id}", use_container_width=True)
                        if c_ok or c_bad:
                            try:
                                with st.spinner("Updating confidence and attributing errors..."):
                                    update_confidence(chosen_id, bool(c_ok))
                                st.session_state["submitted_feedback_ids"].add(chosen_id)
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Could not update outcome: {exc}")
                    else:
                        out_str = "✅ Correct" if selected_rec.get("outcome") else "❌ Incorrect"
                        st.success(
                            f"Outcome: **{out_str}** · Post-Decision Category Confidence: "
                            f"`{selected_rec.get('post_decision_confidence')}`"
                        )
                        if selected_rec.get("outcome") is False:
                            llm_attr = selected_rec.get("error_attribution_llm")
                            gr_attr = selected_rec.get("error_attribution_graph")
                            if llm_attr:
                                st.error(f"**LLM-Only Attribution:** {llm_attr.get('summary')}")
                            if gr_attr:
                                st.warning(f"**Graph-Based Attribution:** {gr_attr.get('summary')}")
                            if not llm_attr and not gr_attr and selected_rec.get("error_attribution"):
                                st.error(f"**Attribution:** {selected_rec.get('error_attribution')}")

    st.divider()
    col_rel, col_lin = st.columns(2, gap="large")
    with col_rel:
        st.markdown("**Source Reliability Leaderboard (`data/source_reliability.json`)**")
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
        st.markdown("**Cross-Decision Lineage (`Impact of This Source`)**")
        known_sources = sorted(
            {
                ev.get("source")
                for r in records
                for ev in r.get("evidence", [])
                if isinstance(ev, dict) and ev.get("source")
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
    st.subheader("Benchmark Suite & Ablation Results")
    if not RESULTS_ROOT.exists():
        st.info("No benchmark results found yet. Run: `python -m benchmarks.run --limit 20`")
        return

    run_dirs = sorted(
        [d for d in RESULTS_ROOT.iterdir() if d.is_dir() and (d / "metrics.json").exists()],
        key=lambda d: (d / "metrics.json").stat().st_mtime,
        reverse=True,
    )
    if not run_dirs:
        st.info("No benchmark results found yet. Run: `python -m benchmarks.run --limit 20`")
        return

    # Prefer real runs by default over dry_run
    real_first = sorted(
        run_dirs,
        key=lambda d: (load_metrics(d).get("dry_run", False), -(d / "metrics.json").stat().st_mtime),
    )
    names = [d.name for d in real_first]
    chosen_name = st.selectbox("Select Benchmark Run", options=names)
    selected_dir = RESULTS_ROOT / chosen_name
    metrics_data = load_metrics(selected_dir)

    if metrics_data.get("dry_run"):
        st.warning("Viewing a **dry-run (mock LLM)** benchmark. Run `python -m benchmarks.run --limit 20` for real Ollama results.")

    # Summary ablation table
    variants = metrics_data.get("variants", {})
    table_rows = []
    for v in ("A", "B", "C", "D", "E"):
        if v not in variants:
            continue
        vm = variants[v]
        table_rows.append(
            {
                "Variant": v,
                "N": vm["count"],
                "Accuracy": vm["decision"]["accuracy"],
                "Macro-F1": vm["decision"]["macro_f1"],
                "Conflict F1": vm["conflict"]["conflict_f1"],
                "Halluc. Before": vm["provenance"]["hallucinated_id_rate_before"],
                "Prov. Integrity": vm["provenance"]["provenance_integrity_rate"],
                "ECE": vm["calibration"]["ece"],
                "Brier": vm["calibration"]["brier_score"],
                "AUROC": vm["calibration"]["auroc"],
                "Latency (s)": vm["resources"]["latency_mean_s"],
                "Tokens In": vm["resources"]["tokens_in_mean"],
                "Tokens Out": vm["resources"]["tokens_out_mean"],
            }
        )
    if table_rows:
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    compare_runs = [load_metrics(d) for d in real_first[:2]] if len(real_first) >= 2 else None
    figs = build_plotly_figures(metrics_data, compare_runs=compare_runs)

    for key, fig in figs.items():
        st.plotly_chart(fig, use_container_width=True, key=f"bench_{chosen_name}_{key}")

    report_path = selected_dir / "report.md"
    if report_path.exists():
        with st.expander("Generated Markdown Report (`report.md`)"):
            st.markdown(report_path.read_text(encoding="utf-8"))


def _render_about_tab() -> None:
    st.subheader("What TrustChain AI Is (and Is Not)")
    st.markdown(
        """
        **TrustChain AI is an auditable AI decision engine** — not a web-search chatbot and not plain RAG.
        Retrieval in the **Documents** tab is only an optional front-end that supplies timestamped evidence chunks;
        the core product is the **auditing, verification, conflict resolution, and outcome-learning stack**:

        1. **Strict Provenance Grounding**: Every cited evidence item (`E1`, `E2`, ...) has its `source`, `reliability`, and `timestamp` overwritten from the authoritative context after the LLM responds, and any hallucinated IDs (`E99`) are dropped.
        2. **Deterministic Safety Nets**: Contradictory rules (including old vs. new document versions) are captured in `conflicts` with a deterministic backstop, confidence is capped (`<= 0.65`) on conflict, and missing facts apply a bounded penalty.
        3. **Evidence & Reasoning Graph**: Decisions are compiled into a NetworkX directed graph linking evidence $\\rightarrow$ reasoning steps $\\rightarrow$ decision, enabling deterministic graph-traversal error attribution and zero-token cross-decision impact lineage (`audit/lineage.py`).
        4. **Experience Calibration (No Weight Training)**: Outcomes update a per-category moving average (`confidence_db.json`), a Beta($\\alpha, \\beta$) per-source reliability ledger (`source_reliability.json`), and a 5-bin histogram calibration map (`calibration_map.json`).
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="TrustChain AI",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_styles()
    _init_session_state()

    cfg = get_llm_config()
    ollama_up = ping()
    _render_hero_banner(cfg["model"], ollama_up)

    scenarios = load_demo_scenarios()
    tab_decide, tab_docs, tab_graph, tab_ledger, tab_bench, tab_about = st.tabs(
        ["Decide", "Documents", "Evidence Graph", "Audit Ledger", "Benchmarks", "About"]
    )

    with tab_decide:
        _render_decide_tab(scenarios)
    with tab_docs:
        _render_documents_tab()
    with tab_graph:
        _render_graph_tab()
    with tab_ledger:
        _render_audit_ledger_tab()
    with tab_bench:
        _render_benchmarks_tab()
    with tab_about:
        _render_about_tab()


if __name__ == "__main__":
    main()
