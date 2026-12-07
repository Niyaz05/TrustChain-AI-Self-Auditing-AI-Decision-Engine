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
from viz.theme import CHART_TEMPLATE


def make_confidence_gauge(confidence: float, label: str) -> go.Figure:
    """Create a dark-themed Plotly radial gauge for decision confidence."""
    bar_color = (
        "#3DD68C"
        if confidence >= 0.7
        else ("#F5B942" if confidence >= 0.4 else "#FF7B7B")
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(confidence * 100, 1),
            number={"suffix": "%", "font": {"size": 28, "color": "#F2F5F9"}},
            title={
                "text": f"Calibrated confidence · {label}",
                "font": {"size": 12, "color": "#8792A3"},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickcolor": "#8792A3",
                    "tickfont": {"size": 10, "color": "#8792A3"},
                },
                "bar": {"color": bar_color, "thickness": 0.34},
                "bgcolor": "rgba(22, 27, 36, 0.9)",
                "borderwidth": 1,
                "bordercolor": "rgba(255, 255, 255, 0.16)",
                "steps": [
                    {"range": [0, 40], "color": "rgba(255, 123, 123, 0.10)"},
                    {"range": [40, 70], "color": "rgba(245, 185, 66, 0.10)"},
                    {"range": [70, 100], "color": "rgba(61, 214, 140, 0.10)"},
                ],
            },
        )
    )
    fig.update_layout(
        template=CHART_TEMPLATE,
        height=190,
        margin=dict(l=22, r=22, t=34, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#D5DCE6"},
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
            <div class="tc-empty">
                <span class="tc-status is-accent">Running hybrid audit pipeline</span>
                <h3>Building the decision record</h3>
                <p>
                    Extracting deterministic facts and arithmetic checks alongside local LLM
                    reasoning, provenance verification, and confidence calibration.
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
            <div class="tc-empty">
                <span class="tc-status is-danger">Audit run failed</span>
                <h3>No decision was recorded</h3>
                <p>{safe_err}</p>
                <p>
                    Check that Ollama is running (<code>ollama serve</code>) and that the tag in
                    <code>.env</code> matches <code>ollama list</code>, or enable
                    <b>Use recorded run</b> in Guided Demo to replay a verified local run.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if card_state == "idle" or not record:
        st.markdown(
            """
            <div class="tc-empty">
                <span class="tc-status is-accent">Ready for auditable evaluation</span>
                <h3>Live decision card</h3>
                <p>Run a case to inspect:</p>
                <ul>
                    <li><b>Decision label</b> — APPROVE / REJECT / ESCALATE, computed by code rules</li>
                    <li><b>Code checks</b> — exact DTI, LTV, score and tenure formulas with evidence IDs</li>
                    <li><b>Conflicts &amp; missing info</b> — with deterministic confidence caps</li>
                    <li><b>Applicant reasons</b> and the resource cost of the decision</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if on_load_example is not None:
            if st.button(
                "Run an example: load the L2 conflict case",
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

    chips_html = (
        f'<div class="tc-decision-head">'
        f'<span class="tc-badge tc-badge-{html_lib.escape(lbl)}">{html_lib.escape(lbl)}</span>'
    )
    if is_replay:
        model_tag = (replay_meta or {}).get("recorded_by_model", "gemma4")
        chips_html += (
            f'<span class="tc-status is-warn">Replay of a recorded run · {html_lib.escape(str(model_tag))}</span>'
        )
    chips_html += "</div>"
    st.markdown(chips_html, unsafe_allow_html=True)
    st.markdown(f"#### {rec.get('decision', '')}")
    meta_bits = []
    if rec.get("decision_id"):
        meta_bits.append(f"Decision `{rec['decision_id']}`")
    if rec.get("timestamp"):
        meta_bits.append(f"filed {html_lib.escape(str(rec['timestamp'])[:19])}")
    if meta_bits:
        st.caption(" · ".join(meta_bits))

    st.plotly_chart(
        make_confidence_gauge(conf, lbl),
        use_container_width=True,
        key=f"{key_prefix}_gauge_{rec['decision_id']}",
        config={"displayModeBar": False},
    )

    ev_cnt = len(rec.get("evidence", []))
    passed_cnt = sum(1 for c in checks if c.get("passed"))
    chk_text = f"{passed_cnt}/{len(checks)}" if checks else "N/A"
    st.markdown(
        f"""
        <div class="tc-kpi-grid">
            <div class="tc-kpi"><div class="tc-kpi-label">Evidence</div><div class="tc-kpi-value">{ev_cnt}</div></div>
            <div class="tc-kpi"><div class="tc-kpi-label">Checks passed</div><div class="tc-kpi-value">{chk_text}</div></div>
            <div class="tc-kpi"><div class="tc-kpi-label">Conflicts</div><div class="tc-kpi-value">{len(conflicts)}</div></div>
            <div class="tc-kpi"><div class="tc-kpi-label">Missing info</div><div class="tc-kpi-value">{len(missing)}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Cost of this decision (time, tokens, trace size, code-vs-LLM split)
    lat_s = float(usage.get("latency_s", 0.0))
    p_tok = int(usage.get("prompt_tokens", 0))
    c_tok = int(usage.get("completion_tokens", 0))
    est_tag = " est." if usage.get("estimated") else ""
    b_with = int(rec.get("audit_bytes_with_graph", 0))
    b_no = int(rec.get("audit_bytes_without_graph", 0))
    code_s = sum(float(s.get("duration_s", 0.0)) for s in stage_log if s.get("actor") == "code")
    llm_s = sum(float(s.get("duration_s", 0.0)) for s in stage_log if s.get("actor") == "llm")
    st.markdown(
        f"""
        <div class="tc-cost">
            <div class="tc-cost-item">
                <div class="tc-cost-label">Latency</div>
                <div class="tc-cost-value">{lat_s:.2f}s</div>
                <div class="tc-kpi-sub">code {code_s:.3f}s · LLM {llm_s:.2f}s</div>
            </div>
            <div class="tc-cost-item">
                <div class="tc-cost-label">Tokens</div>
                <div class="tc-cost-value">{p_tok:,} in / {c_tok:,} out</div>
                <div class="tc-kpi-sub">local model{est_tag}</div>
            </div>
            <div class="tc-cost-item">
                <div class="tc-cost-label">Audit trace</div>
                <div class="tc-cost-value">{b_with:,} B</div>
                <div class="tc-kpi-sub">{b_no:,} B without graph</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if disagree and disagree.get("disagreed"):
        st.warning(
            f"**LLM / code disagreement recorded.** LLM suggested `{disagree.get('llm_label')}`, "
            f"while deterministic rules resolved `{disagree.get('code_label')}`. "
            f"Kept `{disagree.get('code_label')}` and capped confidence at `0.60`."
        )

    for c in conflicts:
        det_tag = f"[{c.get('detected_by', 'llm')}] " if c.get("detected_by") else ""
        st.error(
            f"**Conflict {det_tag}({c['evidence_a']} ↔ {c['evidence_b']}):** {c['description']}"
        )

    for m in missing:
        st.info(f"**Missing info:** {m}")

    if checks:
        st.markdown("**Deterministic code checks** · `rules_engine`")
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
                    "Status": "Pass" if c.get("passed") else "Fail",
                    "Computed by": c.get("computed_by", "code"),
                }
            )
        st.dataframe(pd.DataFrame(chk_rows), use_container_width=True, hide_index=True)

    if reasons:
        with st.expander("Applicant-facing reasons · plain-language templates", expanded=True):
            for r_txt in reasons:
                st.markdown(f"- {r_txt}")

    steps = rec.get("reasoning_path", [])
    if steps:
        st.markdown("**Reasoning path**")
        step_html = "".join(
            f'<div class="tc-step-item" data-step="R{i}">{html_lib.escape(step)}</div>'
            for i, step in enumerate(steps, start=1)
        )
        st.markdown(f'<div class="tc-stepper">{step_html}</div>', unsafe_allow_html=True)

    rejected_rules = rec.get("rejected_rules", [])
    if rejected_rules:
        with st.expander(f"Rejected LLM rules · {len(rejected_rules)} failed quote verification"):
            st.dataframe(pd.DataFrame(rejected_rules), use_container_width=True, hide_index=True)

    # Reviewer outcome & learning loop
    st.divider()
    st.markdown("**Reviewer outcome**")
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
                "Confirm decision",
                key=f"{key_prefix}_ok_{rec['decision_id']}",
                use_container_width=True,
                help="Records a correct outcome, updating category confidence and source reliability.",
            )
        with fb2:
            bad_btn = st.button(
                "Overturn decision",
                key=f"{key_prefix}_bad_{rec['decision_id']}",
                use_container_width=True,
                help="Records an incorrect outcome, updating category confidence and attributing the error.",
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
        out_str = "Reviewer confirmed" if rec.get("outcome") else "Reviewer overturned"
        notice = st.success if rec.get("outcome") else st.warning
        notice(
            f"**{out_str}** · post-decision category confidence: `{rec.get('post_decision_confidence')}`"
        )
        delta = st.session_state.get("learning_delta")
        if delta and delta.get("decision_id") == rec["decision_id"]:
            st.markdown("**System learns · before → after**")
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
                    f"**Graph-based attribution** (tokens={gr_attr.get('total_tokens', 0)}, "
                    f"time={gr_attr.get('latency_s', 0.0):.4f}s): {gr_attr.get('summary')}"
                )
            if llm_attr:
                st.error(
                    f"**LLM-only attribution** (tokens={llm_attr.get('total_tokens', 0)}, "
                    f"time={llm_attr.get('latency_s', 0.0):.2f}s): {llm_attr.get('summary')}"
                )

        if on_rerun is not None:
            if st.button(
                "Re-run the same case with updated reliability",
                key=f"{key_prefix}_rerun_{rec['decision_id']}",
                use_container_width=True,
            ):
                on_rerun()
