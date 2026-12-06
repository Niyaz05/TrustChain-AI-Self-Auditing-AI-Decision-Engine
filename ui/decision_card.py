"""Shared non-blank Decision Card renderer supporting idle, running, done, and error states."""

import html as html_lib
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from audit.audit import get_audit_record
from audit.lineage import impact_of_source
from feedback.confidence_store import (
    format_category,
    get_category_confidence,
    load_source_reliability_db,
    update_confidence,
)


def make_confidence_gauge(confidence: float, label: str) -> go.Figure:
    """Create a dark-themed Plotly radial gauge for decision confidence."""
    bar_color = (
        "#10B981"
        if confidence >= 0.7
        else ("#F59E0B" if confidence >= 0.4 else "#EF4444")
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(confidence * 100, 1),
            number={"suffix": "%", "font": {"size": 26, "color": "#F8FAFC"}},
            title={
                "text": f"Calibrated Confidence ({label})",
                "font": {"size": 12, "color": "#94A3B8"},
            },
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
        height=195,
        margin=dict(l=18, r=18, t=30, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E5E7EB"},
    )
    return fig


def render_decision_card(
    card_state: str,
    record: Optional[Dict[str, Any]] = None,
    *,
    key_prefix: str = "card",
    error_message: str = "",
    is_replay: bool = False,
    replay_meta: Optional[Dict[str, Any]] = None,
    learning_delta: Optional[Dict[str, Any]] = None,
    on_load_example: Optional[Callable[[], None]] = None,
    on_rerun: Optional[Callable[[], None]] = None,
) -> None:
    """Render the Live Decision Card across 4 explicit states: idle, running, done, error."""
    if card_state == "running":
        st.markdown(
            """
            <div class="tc-skeleton">
                <span class="tc-chip tc-chip-blue">Running Hybrid Audit Pipeline...</span>
                <p style="color:#CBD5E1;margin-top:0.65rem;">
                    Executing deterministic rule extraction &amp; arithmetic checks alongside local LLM reasoning,
                    provenance verification, and confidence calibration.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if card_state == "error":
        safe_err = html_lib.escape(error_message or "Unknown execution error.")
        st.markdown(
            f"""
            <div class="tc-card" style="border-color:rgba(239,68,68,0.45);">
                <span class="tc-chip tc-chip-red">Audit Run Failed</span>
                <p style="color:#FCA5A5;margin-top:0.65rem;">{safe_err}</p>
                <p style="color:#94A3B8;font-size:0.85rem;">
                    Check that Ollama is running (<code>ollama serve</code>) and the tag in <code>.env</code> matches <code>ollama list</code>,
                    or toggle <b>Use recorded run</b> in Guided Demo to replay a verified local run.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if card_state == "idle" or not record:
        st.markdown(
            """
            <div class="tc-skeleton">
                <span class="tc-chip tc-chip-teal">Ready for Auditable Evaluation</span>
                <h4 style="color:#F8FAFC;margin:0.65rem 0 0.35rem 0;">Live Decision Card</h4>
                <p style="color:#CBD5E1;font-size:0.9rem;">
                    Run a case to inspect:
                </p>
                <ul style="color:#94A3B8;font-size:0.86rem;margin-bottom:0.4rem;">
                    <li><b>Decision Label</b> (APPROVE / REJECT / ESCALATE) computed by code rules</li>
                    <li><b>Code Checks Table</b> (exact DTI, LTV, score, tenure formulas &amp; E-IDs)</li>
                    <li><b>Conflicts &amp; Missing Info</b> with deterministic confidence caps</li>
                    <li><b>Applicant-Facing Reasons</b> &amp; <b>Resource Cost</b> breakdown</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if on_load_example is not None:
            if st.button(
                "Run an example (Load L2 Conflict Case)",
                key=f"{key_prefix}_load_l2_example",
                use_container_width=True,
            ):
                on_load_example()
        return

    # DONE state
    disk_record = get_audit_record(record["decision_id"]) if record.get("decision_id") else None
    rec = disk_record or record

    lbl = rec.get("decision_label", "ESCALATE")
    conf = float(rec.get("confidence_at_decision", 0.0))
    usage = rec.get("usage", {})
    checks = rec.get("checks", [])
    conflicts = rec.get("conflicts_detected", [])
    missing = rec.get("missing_info", [])
    disagree = rec.get("llm_disagreement")
    reasons = rec.get("applicant_reasons", [])
    stage_log = rec.get("stage_log", [])

    chips_html = f'<span class="tc-badge-lg tc-badge-{html_lib.escape(lbl)}">{html_lib.escape(lbl)}</span>'
    if is_replay:
        model_tag = (replay_meta or {}).get("recorded_by_model", "gemma4")
        chips_html += (
            f' <span class="tc-chip tc-chip-amber">Replay of a recorded real run ({html_lib.escape(str(model_tag))})</span>'
        )
    st.markdown(chips_html, unsafe_allow_html=True)
    st.markdown(f"#### {rec.get('decision', '')}")

    st.plotly_chart(
        make_confidence_gauge(conf, lbl),
        use_container_width=True,
        key=f"{key_prefix}_gauge_{rec['decision_id']}",
    )

    ev_cnt = len(rec.get("evidence", []))
    passed_cnt = sum(1 for c in checks if c.get("passed"))
    chk_text = f"{passed_cnt}/{len(checks)}" if checks else "N/A"
    st.markdown(
        f"""
        <div class="tc-tile-grid">
            <div class="tc-tile"><div class="tc-tile-label">Evidence</div><div class="tc-tile-value">{ev_cnt}</div></div>
            <div class="tc-tile"><div class="tc-tile-label">Checks Passed</div><div class="tc-tile-value">{chk_text}</div></div>
            <div class="tc-tile"><div class="tc-tile-label">Conflicts</div><div class="tc-tile-value">{len(conflicts)}</div></div>
            <div class="tc-tile"><div class="tc-tile-label">Missing Info</div><div class="tc-tile-value">{len(missing)}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Cost of this decision tile (time, tokens, trace size, code-vs-LLM split)
    lat_s = float(usage.get("latency_s", 0.0))
    p_tok = int(usage.get("prompt_tokens", 0))
    c_tok = int(usage.get("completion_tokens", 0))
    est_tag = " (est.)" if usage.get("estimated") else ""
    b_with = int(rec.get("audit_bytes_with_graph", 0))
    b_no = int(rec.get("audit_bytes_without_graph", 0))
    code_s = sum(float(s.get("duration_s", 0.0)) for s in stage_log if s.get("actor") == "code")
    llm_s = sum(float(s.get("duration_s", 0.0)) for s in stage_log if s.get("actor") == "llm")
    st.markdown(
        f"""
        <div class="tc-tile" style="text-align:left;margin-bottom:0.75rem;">
            <div class="tc-tile-label">Cost of This Decision</div>
            <div style="font-size:0.84rem;color:#E2E8F0;margin-top:0.25rem;">
                <b>Latency:</b> {lat_s:.2f}s (Code {code_s:.3f}s vs LLM {llm_s:.2f}s) &nbsp;|&nbsp;
                <b>Tokens:</b> {p_tok} in / {c_tok} out{est_tag} &nbsp;|&nbsp;
                <b>Audit Trace:</b> {b_with:,} B ({b_no:,} B without graph)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if disagree and disagree.get("disagreed"):
        st.warning(
            f"⚠️ **LLM / Code Disagreement Recorded:** LLM suggested `{disagree.get('llm_label')}`, "
            f"while deterministic rules resolved `{disagree.get('code_label')}`. "
            f"Kept `{disagree.get('code_label')}` and capped confidence at `0.60`."
        )

    for c in conflicts:
        det_tag = f"[{c.get('detected_by', 'llm')}] " if c.get("detected_by") else ""
        st.error(
            f"🔴 **Conflict {det_tag}({c['evidence_a']} ↔ {c['evidence_b']}):** {c['description']}"
        )

    for m in missing:
        st.info(f"ℹ️ **Missing Info:** {m}")

    if checks:
        st.markdown("**Deterministic Code Checks (`rules_engine`)**")
        chk_rows = []
        for c in checks:
            inp_str = ", ".join(
                f"{k}={v.get('value')} ({v.get('evidence_id') or 'doc'})"
                for k, v in (c.get("inputs") or {}).items()
            )
            chk_rows.append(
                {
                    "Check": c.get("name"),
                    "Policy": str(c.get("policy_source", "")).split("#", 1)[0],
                    "Formula": c.get("formula"),
                    "Inputs": inp_str,
                    "Result": c.get("result_value"),
                    "Limit": c.get("threshold"),
                    "Status": "✅ PASS" if c.get("passed") else "❌ FAIL",
                    "Computed By": c.get("computed_by", "code"),
                }
            )
        st.dataframe(pd.DataFrame(chk_rows), use_container_width=True, hide_index=True)

    if reasons:
        with st.expander("Applicant-Facing Reasons (Plain-Language Templates)", expanded=True):
            for r_txt in reasons:
                st.markdown(f"- {r_txt}")

    steps = rec.get("reasoning_path", [])
    if steps:
        st.markdown("**Reasoning Path**")
        step_html = "".join(
            f'<div class="tc-step" data-step="R{i}">{html_lib.escape(step)}</div>'
            for i, step in enumerate(steps, start=1)
        )
        st.markdown(f'<div class="tc-stepper">{step_html}</div>', unsafe_allow_html=True)

    rejected_rules = rec.get("rejected_rules", [])
    if rejected_rules:
        with st.expander(f"Rejected LLM Rules ({len(rejected_rules)} failed quote verification)"):
            st.dataframe(pd.DataFrame(rejected_rules), use_container_width=True, hide_index=True)

    # Reviewer Outcome & System Learns panel
    st.divider()
    st.markdown("**Reviewer Outcome**")
    submitted = (
        rec.get("outcome") is not None
        or rec["decision_id"] in st.session_state.get("submitted_feedback_ids", set())
    )

    if not submitted:
        reason_note = st.text_input(
            "Optional reviewer note",
            placeholder="e.g. Borrower later defaulted or policy exception verified...",
            key=f"{key_prefix}_note_{rec['decision_id']}",
        )
        fb1, fb2 = st.columns(2)
        with fb1:
            ok_btn = st.button(
                "✅ Reviewer confirmed",
                key=f"{key_prefix}_ok_{rec['decision_id']}",
                use_container_width=True,
            )
        with fb2:
            bad_btn = st.button(
                "❌ Reviewer overturned: loan later defaulted or decision wrong",
                key=f"{key_prefix}_bad_{rec['decision_id']}",
                use_container_width=True,
            )
        if ok_btn or bad_btn:
            outcome_val = bool(ok_btn)
            cat_key = rec.get("category") or format_category(
                rec.get("domain", "general"), lbl
            )
            old_cat_conf = get_category_confidence(
                rec.get("decision", ""),
                default=0.7,
                category=cat_key,
            )
            old_src_db = load_source_reliability_db()
            try:
                with st.spinner("Updating category confidence, Beta source reliability & attribution..."):
                    update_confidence(rec["decision_id"], outcome_val)
                new_cat_conf = get_category_confidence(
                    rec.get("decision", ""),
                    default=0.7,
                    category=cat_key,
                )
                new_src_db = load_source_reliability_db()
                updated_rec = get_audit_record(rec["decision_id"]) or rec
                src_deltas = []
                seen_s = set()
                for ev in rec.get("evidence", []):
                    s_name = ev.get("source")
                    if not s_name or s_name == "rules_engine" or s_name in seen_s:
                        continue
                    seen_s.add(s_name)
                    old_m = old_src_db.get(s_name, {}).get("posterior_mean", 0.5)
                    new_m = new_src_db.get(s_name, {}).get("posterior_mean")
                    if new_m is not None and abs(new_m - old_m) > 1e-6:
                        src_deltas.append(
                            {
                                "source": s_name,
                                "before_posterior": old_m,
                                "after_posterior": new_m,
                                "alpha": new_src_db[s_name]["alpha"],
                                "beta": new_src_db[s_name]["beta"],
                            }
                        )
                st.session_state["submitted_feedback_ids"].add(rec["decision_id"])
                st.session_state["learning_delta"] = {
                    "decision_id": rec["decision_id"],
                    "category": cat_key,
                    "old_cat_conf": old_cat_conf,
                    "new_cat_conf": new_cat_conf,
                    "source_deltas": src_deltas,
                    "reviewer_note": reason_note,
                    "updated_record": updated_rec,
                }
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save reviewer outcome: {exc}")
    else:
        out_str = "✅ Reviewer Confirmed" if rec.get("outcome") else "❌ Reviewer Overturned"
        st.success(
            f"**{out_str}** · Post-Decision Category Confidence: `{rec.get('post_decision_confidence')}`"
        )
        delta = st.session_state.get("learning_delta")
        if delta and delta.get("decision_id") == rec["decision_id"]:
            st.markdown("**System Learns (Before → After)**")
            c_m1, c_m2 = st.columns(2)
            with c_m1:
                st.metric(
                    f"Category EMA ({delta['category']})",
                    f"{delta['new_cat_conf']:.4f}",
                    delta=f"{(delta['new_cat_conf'] - delta['old_cat_conf']):+.4f}",
                )
            with c_m2:
                ev_sources = [
                    ev.get("source")
                    for ev in rec.get("evidence", [])
                    if ev.get("source") and ev.get("source") != "rules_engine"
                ]
                if ev_sources:
                    first_src = ev_sources[0]
                    past_n = len(impact_of_source(first_src))
                    st.metric(
                        f"Lineage ({first_src})",
                        f"{past_n} past decision(s)",
                    )
            if delta.get("source_deltas"):
                st.dataframe(pd.DataFrame(delta["source_deltas"]), use_container_width=True, hide_index=True)

        if rec.get("outcome") is False:
            llm_attr = rec.get("error_attribution_llm")
            gr_attr = rec.get("error_attribution_graph")
            if gr_attr:
                st.warning(
                    f"**Graph-Based Attribution** (tokens={gr_attr.get('total_tokens', 0)}, "
                    f"time={gr_attr.get('latency_s', 0.0):.4f}s): {gr_attr.get('summary')}"
                )
            if llm_attr:
                st.error(
                    f"**LLM-Only Attribution** (tokens={llm_attr.get('total_tokens', 0)}, "
                    f"time={llm_attr.get('latency_s', 0.0):.2f}s): {llm_attr.get('summary')}"
                )

        if on_rerun is not None:
            if st.button(
                "🔄 Re-run the same case with updated reliability",
                key=f"{key_prefix}_rerun_{rec['decision_id']}",
                use_container_width=True,
            ):
                on_rerun()
