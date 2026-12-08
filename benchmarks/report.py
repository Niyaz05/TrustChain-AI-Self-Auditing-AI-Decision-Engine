"""Benchmark report generator: report.md, static Matplotlib PNGs, and Plotly figures."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from benchmarks.metrics import compute_all_metrics
from viz.theme import CHART_TEMPLATE, VARIANT_COLORS

RESULTS_ROOT = Path(__file__).resolve().parent / "results"


def resolve_run_dir(run_arg: str) -> Path:
    """Resolve either a direct directory path or a run ID under benchmarks/results/."""
    p = Path(run_arg)
    if p.exists() and p.is_dir():
        return p
    cand = RESULTS_ROOT / run_arg
    if cand.exists() and cand.is_dir():
        return cand
    raise FileNotFoundError(f"Benchmark run directory not found: {run_arg}")


def load_metrics(run_dir: Path) -> Dict[str, Any]:
    """Load metrics.json from a benchmark run directory."""
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics.json not found in {run_dir}")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Interactive Plotly Figure Builders (shared with Streamlit Benchmarks tab)
# ---------------------------------------------------------------------------

def build_plotly_figures(
    metrics_data: Dict[str, Any],
    compare_runs: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, go.Figure]:
    """Construct interactive Plotly figures for all Section 8 benchmark charts."""
    figs: Dict[str, go.Figure] = {}
    variants = metrics_data.get("variants", {})
    v_order = [v for v in ("A", "B", "C", "D", "E", "F") if v in variants]

    # 1. Reliability (calibration) diagram per variant
    fig_rel = go.Figure()
    fig_rel.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect Calibration",
            line=dict(dash="dash", color="#888888"),
        )
    )
    for v in v_order:
        bins = variants[v].get("calibration", {}).get("reliability_diagram", [])
        xs = [b["mean_conf"] for b in bins if b["count"] > 0 and b["mean_conf"] is not None]
        ys = [b["accuracy"] for b in bins if b["count"] > 0 and b["accuracy"] is not None]
        ece = variants[v].get("calibration", {}).get("ece", 0.0)
        fig_rel.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=f"Variant {v} (ECE={ece:.3f})",
                line=dict(color=VARIANT_COLORS.get(v)),
                marker=dict(size=8),
            )
        )
    fig_rel.update_layout(
        title="Reliability Diagram per Variant",
        xaxis_title="Mean Stated Confidence",
        yaxis_title="Observed Accuracy",
        xaxis=dict(range=[0, 1.02]),
        yaxis=dict(range=[0, 1.05]),
        template=CHART_TEMPLATE,
        height=380,
    )
    figs["reliability_diagram"] = fig_rel

    # 2. Grouped bars: Accuracy and Conflict F1 with 95% CI error bars
    acc_vals, acc_err_plus, acc_err_minus = [], [], []
    cf1_vals, cf1_err_plus, cf1_err_minus = [], [], []
    for v in v_order:
        vm = variants[v]
        acc = float(vm["decision"]["accuracy"])
        acc_ci = vm["bootstrap_ci_95"]["accuracy"]
        acc_vals.append(acc)
        acc_err_plus.append(max(0.0, float(acc_ci[1]) - acc))
        acc_err_minus.append(max(0.0, acc - float(acc_ci[0])))

        cf1 = float(vm["conflict"]["conflict_f1"])
        cf1_ci = vm["bootstrap_ci_95"]["conflict_f1"]
        cf1_vals.append(cf1)
        cf1_err_plus.append(max(0.0, float(cf1_ci[1]) - cf1))
        cf1_err_minus.append(max(0.0, cf1 - float(cf1_ci[0])))

    fig_ci = go.Figure()
    fig_ci.add_trace(
        go.Bar(
            name="Decision Accuracy",
            x=[f"Variant {v}" for v in v_order],
            y=acc_vals,
            error_y=dict(type="data", symmetric=False, array=acc_err_plus, arrayminus=acc_err_minus),
            marker_color="#3498DB",
        )
    )
    fig_ci.add_trace(
        go.Bar(
            name="Conflict F1",
            x=[f"Variant {v}" for v in v_order],
            y=cf1_vals,
            error_y=dict(type="data", symmetric=False, array=cf1_err_plus, arrayminus=cf1_err_minus),
            marker_color="#2ECC71",
        )
    )
    fig_ci.update_layout(
        title="Accuracy & Conflict F1 Across Variants (95% Bootstrap CI)",
        yaxis_title="Score (0-1)",
        yaxis=dict(range=[0, 1.08]),
        barmode="group",
        template=CHART_TEMPLATE,
        height=380,
    )
    figs["accuracy_conflict_ci"] = fig_ci

    # 3. Hallucinated-ID rate before vs after safeguards
    before_rates = [float(variants[v]["provenance"]["hallucinated_id_rate_before"]) for v in v_order]
    after_rates = [
        round(1.0 - float(variants[v]["provenance"]["provenance_integrity_rate"]), 4)
        for v in v_order
    ]
    fig_hal = go.Figure()
    fig_hal.add_trace(
        go.Bar(
            name="Hallucinated-ID Rate (Before Safeguards)",
            x=[f"Variant {v}" for v in v_order],
            y=before_rates,
            marker_color="#E74C3C",
        )
    )
    fig_hal.add_trace(
        go.Bar(
            name="Provenance Failure Rate (After Safeguards)",
            x=[f"Variant {v}" for v in v_order],
            y=after_rates,
            marker_color="#27AE60",
        )
    )
    fig_hal.update_layout(
        title="Hallucinated-ID Rate Before vs. Provenance Failure Rate After Safeguards",
        yaxis_title="Rate (0-1)",
        yaxis=dict(range=[0, 1.05]),
        barmode="group",
        template=CHART_TEMPLATE,
        height=360,
    )
    figs["hallucination_before_after"] = fig_hal

    # 4. Confusion matrix heatmap (full pipeline: prefer D, else E, else last)
    cm_var = "D" if "D" in variants else ("E" if "E" in variants else (v_order[-1] if v_order else None))
    if cm_var:
        cm = variants[cm_var]["decision"]["confusion_matrix"]
        labels = variants[cm_var]["decision"]["labels"]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=[f"Pred: {l}" for l in labels],
                y=[f"Gold: {l}" for l in labels],
                colorscale="Blues",
                text=cm,
                texttemplate="%{text}",
                showscale=True,
            )
        )
        fig_cm.update_layout(
            title=f"Confusion Matrix (Variant {cm_var})",
            template=CHART_TEMPLATE,
            height=360,
        )
        figs["confusion_matrix"] = fig_cm

    # 5. Learning curve: ECE vs feedback rounds
    curve = metrics_data.get("learning", {}).get("learning_curve", [])
    if curve:
        fig_lc = go.Figure()
        fig_lc.add_trace(
            go.Scatter(
                x=[pt["rounds"] for pt in curve],
                y=[pt["ece"] for pt in curve],
                mode="lines+markers",
                name="Eval Split ECE",
                line=dict(color="#9B59B6", width=3),
            )
        )
        fig_lc.add_trace(
            go.Scatter(
                x=[pt["rounds"] for pt in curve],
                y=[pt["brier"] for pt in curve],
                mode="lines+markers",
                name="Eval Split Brier",
                line=dict(color="#1ABC9C", dash="dot"),
            )
        )
        fig_lc.update_layout(
            title="Learning Curve: Eval Split ECE & Brier vs. Feedback Rounds",
            xaxis_title="Feedback Rounds Applied on Calibration Split",
            yaxis_title="Error (Lower is Better)",
            template=CHART_TEMPLATE,
            height=360,
        )
        figs["learning_curve"] = fig_lc

    # 6. Attribution accuracy (LLM-only vs Graph-based) + tokens used
    attr = metrics_data.get("attribution", {})
    if attr.get("llm_only") and attr.get("graph_based"):
        llm_a = attr["llm_only"]
        gr_a = attr["graph_based"]
        fig_attr = make_subplots(specs=[[{"secondary_y": True}]])
        methods = ["LLM-Only", "Graph-Based"]
        fig_attr.add_trace(
            go.Bar(
                name="Top-1 Accuracy",
                x=methods,
                y=[llm_a["top_1_accuracy"], gr_a["top_1_accuracy"]],
                marker_color="#3498DB",
            ),
            secondary_y=False,
        )
        fig_attr.add_trace(
            go.Bar(
                name="Top-2 Accuracy",
                x=methods,
                y=[llm_a["top_2_accuracy"], gr_a["top_2_accuracy"]],
                marker_color="#2ECC71",
            ),
            secondary_y=False,
        )
        fig_attr.add_trace(
            go.Scatter(
                name="Mean Tokens Used",
                x=methods,
                y=[llm_a.get("tokens_mean", 0), gr_a.get("tokens_mean", 0)],
                mode="lines+markers",
                line=dict(color="#F39C12", width=3),
                marker=dict(size=10),
            ),
            secondary_y=True,
        )
        fig_attr.update_layout(
            title="Error Attribution: LLM-Only vs. Graph-Based Accuracy & Token Cost",
            barmode="group",
            template=CHART_TEMPLATE,
            height=380,
        )
        fig_attr.update_yaxes(title_text="Accuracy (0-1)", range=[0, 1.05], secondary_y=False)
        fig_attr.update_yaxes(title_text="Mean Tokens", secondary_y=True)
        figs["attribution_comparison"] = fig_attr

    # 7. Resource chart: stacked per-stage latency + tokens + trace bytes
    if v_order:
        fig_res = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Stacked Stage Latency (s/decision)", "Tokens In/Out & Trace Size"),
            specs=[[{"type": "bar"}, {"secondary_y": True}]],
        )
        stage_keys = [
            ("retrieval_s", "Retrieval", "#1ABC9C"),
            ("prompt_build_s", "Prompt Build", "#3498DB"),
            ("llm_call_s", "LLM Call", "#9B59B6"),
            ("validation_s", "Validation", "#F1C40F"),
            ("graph_build_s", "Graph Build", "#E67E22"),
            ("audit_write_s", "Audit Write", "#E74C3C"),
        ]
        x_lbls = [f"Var {v}" for v in v_order]
        for sk, sname, scol in stage_keys:
            fig_res.add_trace(
                go.Bar(
                    name=sname,
                    x=x_lbls,
                    y=[variants[v]["resources"]["stage_timings_mean_s"].get(sk, 0.0) for v in v_order],
                    marker_color=scol,
                ),
                row=1,
                col=1,
            )
        fig_res.add_trace(
            go.Bar(
                name="Tokens In",
                x=x_lbls,
                y=[variants[v]["resources"]["tokens_in_mean"] for v in v_order],
                marker_color="#5DADE2",
            ),
            row=1,
            col=2,
            secondary_y=False,
        )
        fig_res.add_trace(
            go.Bar(
                name="Tokens Out",
                x=x_lbls,
                y=[variants[v]["resources"]["tokens_out_mean"] for v in v_order],
                marker_color="#58D68D",
            ),
            row=1,
            col=2,
            secondary_y=False,
        )
        fig_res.add_trace(
            go.Scatter(
                name="Trace Bytes",
                x=x_lbls,
                y=[variants[v]["resources"]["audit_trace_bytes_mean"] for v in v_order],
                mode="lines+markers",
                line=dict(color="#F39C12", width=2),
            ),
            row=1,
            col=2,
            secondary_y=True,
        )
        fig_res.update_layout(
            title="Resource Breakdown per Variant",
            barmode="stack",
            template=CHART_TEMPLATE,
            height=390,
        )
        figs["resource_breakdown"] = fig_res

    # 8. Optional multi-model comparison (when >=2 model runs provided)
    if compare_runs and len(compare_runs) >= 2:
        models = []
        acc_l, ece_l, lat_l, ret_l = [], [], [], []
        for run_m in compare_runs:
            vs = run_m.get("variants", {})
            target_v = "D" if "D" in vs else (list(vs.keys())[-1] if vs else None)
            if not target_v:
                continue
            vm = vs[target_v]
            models.append(f"{run_m.get('model')} ({target_v})")
            acc_l.append(vm["decision"]["accuracy"])
            ece_l.append(vm["calibration"]["ece"])
            lat_l.append(vm["resources"]["latency_mean_s"])
            ret_l.append(vm["trace"]["retry_rate"])
        if len(models) >= 2:
            fig_mm = make_subplots(
                rows=1, cols=2, subplot_titles=("Accuracy, ECE & Retry Rate", "Mean Latency (s)")
            )
            fig_mm.add_trace(go.Bar(name="Accuracy", x=models, y=acc_l, marker_color="#2ECC71"), row=1, col=1)
            fig_mm.add_trace(go.Bar(name="ECE", x=models, y=ece_l, marker_color="#E67E22"), row=1, col=1)
            fig_mm.add_trace(go.Bar(name="Retry Rate", x=models, y=ret_l, marker_color="#E74C3C"), row=1, col=1)
            fig_mm.add_trace(go.Bar(name="Latency (s)", x=models, y=lat_l, marker_color="#3498DB"), row=1, col=2)
            fig_mm.update_layout(
                title="Multi-Model Comparison", barmode="group", template=CHART_TEMPLATE, height=370
            )
            figs["multi_model_comparison"] = fig_mm

    # 9. Per-scenario-type accuracy heatmap
    all_types = sorted(
        {
            t
            for v in v_order
            for t in variants[v].get("per_type_accuracy", {}).keys()
        }
    )
    if all_types and v_order:
        z_mat = [
            [variants[v].get("per_type_accuracy", {}).get(t, 0.0) for v in v_order]
            for t in all_types
        ]
        fig_hm = go.Figure(
            data=go.Heatmap(
                z=z_mat,
                x=[f"Variant {v}" for v in v_order],
                y=all_types,
                colorscale="RdYlGn",
                zmin=0,
                zmax=1,
                text=[[f"{val:.2f}" for val in row] for row in z_mat],
                texttemplate="%{text}",
            )
        )
        fig_hm.update_layout(
            title="Accuracy by Scenario Type Across Variants",
            template=CHART_TEMPLATE,
            height=400,
        )
        figs["per_type_heatmap"] = fig_hm

    # 10. A vs F on Loan Cases (accuracy, loan arithmetic accuracy, conflict F1)
    if "A" in variants and "F" in variants:
        va, vf = variants["A"], variants["F"]
        a_loan = va.get("hybrid", {}).get("loan_arithmetic_accuracy")
        f_loan = vf.get("hybrid", {}).get("loan_arithmetic_accuracy")
        if a_loan is not None and f_loan is not None:
            fig_af = go.Figure()
            metrics_names = ["Overall Accuracy", "Loan Arithmetic Accuracy", "Conflict F1"]
            fig_af.add_trace(
                go.Bar(
                    name="Variant A (Plain LLM)",
                    x=metrics_names,
                    y=[va["decision"]["accuracy"], a_loan, va["conflict"]["conflict_f1"]],
                    marker_color="#95A5A6",
                )
            )
            fig_af.add_trace(
                go.Bar(
                    name="Variant F (Hybrid Rules + LLM)",
                    x=metrics_names,
                    y=[vf["decision"]["accuracy"], f_loan, vf["conflict"]["conflict_f1"]],
                    marker_color="#14B8A6",
                )
            )
            fig_af.update_layout(
                title="Variant A (Plain) vs. Variant F (Hybrid) on Loan Cases",
                yaxis_title="Score (0-1)",
                yaxis=dict(range=[0, 1.08]),
                barmode="group",
                template=CHART_TEMPLATE,
                height=370,
            )
            figs["loan_a_vs_f"] = fig_af

    # 11. Audit record bytes with vs without graph
    if v_order:
        fig_bytes = go.Figure()
        fig_bytes.add_trace(
            go.Bar(
                name="Without Graph (B)",
                x=[f"Variant {v}" for v in v_order],
                y=[variants[v]["resources"].get("audit_bytes_without_graph_mean", 0.0) for v in v_order],
                marker_color="#64748B",
            )
        )
        fig_bytes.add_trace(
            go.Bar(
                name="With Graph (B)",
                x=[f"Variant {v}" for v in v_order],
                y=[variants[v]["resources"].get("audit_bytes_with_graph_mean", 0.0) for v in v_order],
                marker_color="#3B82F6",
            )
        )
        fig_bytes.update_layout(
            title="Audit Record Size Overhead: Without vs. With Graph (Bytes)",
            yaxis_title="Mean Bytes / Decision",
            barmode="group",
            template=CHART_TEMPLATE,
            height=350,
        )
        figs["audit_bytes_comparison"] = fig_bytes

    # 12. Lineage scaling experiment (10, 25, 50, 100 past decisions)
    scale_rows = metrics_data.get("lineage_scaling", [])
    if scale_rows:
        fig_lin = make_subplots(specs=[[{"secondary_y": True}]])
        ns = [r["n_records"] for r in scale_rows]
        fig_lin.add_trace(
            go.Scatter(
                x=ns,
                y=[r["llm_tokens"] for r in scale_rows],
                mode="lines+markers",
                name="LLM Scan Baseline (Tokens)",
                line=dict(color="#EF4444", width=3),
            ),
            secondary_y=False,
        )
        fig_lin.add_trace(
            go.Scatter(
                x=ns,
                y=[r["graph_tokens"] for r in scale_rows],
                mode="lines+markers",
                name="Graph Lineage Index (Tokens = 0)",
                line=dict(color="#14B8A6", width=3),
            ),
            secondary_y=False,
        )
        fig_lin.add_trace(
            go.Bar(
                x=ns,
                y=[r["llm_calls"] for r in scale_rows],
                name="LLM Calls (No-Graph Baseline)",
                marker_color="rgba(245, 158, 11, 0.35)",
            ),
            secondary_y=True,
        )
        fig_lin.update_layout(
            title="Lineage Impact Analysis Scaling: Graph Index (0 Calls) vs. LLM Scan",
            xaxis_title="Audit Log Size (Past Decisions)",
            template=CHART_TEMPLATE,
            height=370,
        )
        fig_lin.update_yaxes(title_text="Total Tokens", secondary_y=False)
        fig_lin.update_yaxes(title_text="LLM Calls", secondary_y=True)
        figs["lineage_scaling"] = fig_lin

    return figs


# ---------------------------------------------------------------------------
# Static Matplotlib PNG Plots (for README.md & offline reports)
# ---------------------------------------------------------------------------

def _save_png_plots(
    metrics_data: Dict[str, Any],
    plots_dir: Path,
    compare_runs: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}
    variants = metrics_data.get("variants", {})
    v_order = [v for v in ("A", "B", "C", "D", "E", "F") if v in variants]

    # 1. Reliability diagram
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="#666666", label="Perfect Calibration")
    for v in v_order:
        bins = variants[v]["calibration"]["reliability_diagram"]
        xs = [b["mean_conf"] for b in bins if b["count"] > 0 and b["mean_conf"] is not None]
        ys = [b["accuracy"] for b in bins if b["count"] > 0 and b["accuracy"] is not None]
        ece = variants[v]["calibration"]["ece"]
        ax.plot(xs, ys, marker="o", label=f"Var {v} (ECE={ece:.3f})", color=VARIANT_COLORS.get(v))
    ax.set_title("Reliability Diagram per Variant")
    ax.set_xlabel("Mean Stated Confidence")
    ax.set_ylabel("Observed Accuracy")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    p1 = plots_dir / "reliability_diagram.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved["reliability_diagram"] = f"plots/{p1.name}"

    # 2. Accuracy and Conflict F1 with 95% CI
    if v_order:
        fig, ax = plt.subplots(figsize=(7.0, 4.5))
        x = np.arange(len(v_order))
        w = 0.35
        accs = [variants[v]["decision"]["accuracy"] for v in v_order]
        acc_err = [
            [max(0.0, accs[i] - variants[v]["bootstrap_ci_95"]["accuracy"][0]) for i, v in enumerate(v_order)],
            [max(0.0, variants[v]["bootstrap_ci_95"]["accuracy"][1] - accs[i]) for i, v in enumerate(v_order)],
        ]
        cf1s = [variants[v]["conflict"]["conflict_f1"] for v in v_order]
        cf1_err = [
            [max(0.0, cf1s[i] - variants[v]["bootstrap_ci_95"]["conflict_f1"][0]) for i, v in enumerate(v_order)],
            [max(0.0, variants[v]["bootstrap_ci_95"]["conflict_f1"][1] - cf1s[i]) for i, v in enumerate(v_order)],
        ]
        ax.bar(x - w / 2, accs, w, yerr=acc_err, capsize=4, label="Decision Accuracy", color="#3498DB")
        ax.bar(x + w / 2, cf1s, w, yerr=cf1_err, capsize=4, label="Conflict F1", color="#2ECC71")
        ax.set_xticks(x)
        ax.set_xticklabels([f"Variant {v}" for v in v_order])
        ax.set_ylim(0, 1.1)
        ax.set_title("Accuracy & Conflict F1 (95% Bootstrap CI)")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        p2 = plots_dir / "accuracy_conflict_ci.png"
        fig.tight_layout()
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved["accuracy_conflict_ci"] = f"plots/{p2.name}"

    # 3. Hallucinated-ID rate before vs after safeguards
    if v_order:
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        x = np.arange(len(v_order))
        w = 0.35
        before = [variants[v]["provenance"]["hallucinated_id_rate_before"] for v in v_order]
        after = [1.0 - variants[v]["provenance"]["provenance_integrity_rate"] for v in v_order]
        ax.bar(x - w / 2, before, w, label="Hallucinated-ID Rate (Before)", color="#E74C3C")
        ax.bar(x + w / 2, after, w, label="Provenance Failure Rate (After)", color="#27AE60")
        ax.set_xticks(x)
        ax.set_xticklabels([f"Variant {v}" for v in v_order])
        ax.set_ylim(0, 1.05)
        ax.set_title("Hallucinated-ID Rate Before vs. Safeguards After")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        p3 = plots_dir / "hallucination_before_after.png"
        fig.tight_layout()
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved["hallucination_before_after"] = f"plots/{p3.name}"

    # 4. Confusion matrix
    cm_var = "D" if "D" in variants else ("E" if "E" in variants else (v_order[-1] if v_order else None))
    if cm_var:
        cm = np.array(variants[cm_var]["decision"]["confusion_matrix"])
        labels = variants[cm_var]["decision"]["labels"]
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Gold")
        ax.set_title(f"Confusion Matrix (Variant {cm_var})")
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontweight="bold")
        p4 = plots_dir / "confusion_matrix.png"
        fig.tight_layout()
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        saved["confusion_matrix"] = f"plots/{p4.name}"

    # 5. Learning curve
    curve = metrics_data.get("learning", {}).get("learning_curve", [])
    if curve:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.plot([c["rounds"] for c in curve], [c["ece"] for c in curve], marker="o", label="Eval ECE", color="#9B59B6")
        ax.plot([c["rounds"] for c in curve], [c["brier"] for c in curve], marker="s", linestyle="--", label="Eval Brier", color="#1ABC9C")
        ax.set_title("Learning Curve: Eval ECE & Brier vs. Feedback Rounds")
        ax.set_xlabel("Feedback Rounds")
        ax.set_ylabel("Error")
        ax.legend()
        ax.grid(alpha=0.25)
        p5 = plots_dir / "learning_curve.png"
        fig.tight_layout()
        fig.savefig(p5, dpi=150)
        plt.close(fig)
        saved["learning_curve"] = f"plots/{p5.name}"

    # 6. Attribution accuracy + tokens
    attr = metrics_data.get("attribution", {})
    if attr.get("llm_only") and attr.get("graph_based"):
        fig, ax1 = plt.subplots(figsize=(6.5, 4.3))
        x = np.arange(2)
        w = 0.28
        llm_a = attr["llm_only"]
        gr_a = attr["graph_based"]
        ax1.bar(x - w / 2, [llm_a["top_1_accuracy"], gr_a["top_1_accuracy"]], w, label="Top-1 Acc", color="#3498DB")
        ax1.bar(x + w / 2, [llm_a["top_2_accuracy"], gr_a["top_2_accuracy"]], w, label="Top-2 Acc", color="#2ECC71")
        ax1.set_xticks(x)
        ax1.set_xticklabels(["LLM-Only", "Graph-Based"])
        ax1.set_ylim(0, 1.1)
        ax1.set_ylabel("Accuracy")
        ax2 = ax1.twinx()
        ax2.plot(x, [llm_a.get("tokens_mean", 0), gr_a.get("tokens_mean", 0)], color="#F39C12", marker="D", linewidth=2, label="Mean Tokens")
        ax2.set_ylabel("Mean Tokens")
        ax1.set_title("Error Attribution: Accuracy vs. Token Cost")
        ax1.legend(loc="upper left")
        ax2.legend(loc="upper right")
        p6 = plots_dir / "attribution_comparison.png"
        fig.tight_layout()
        fig.savefig(p6, dpi=150)
        plt.close(fig)
        saved["attribution_comparison"] = f"plots/{p6.name}"

    # 7. Resource chart (stacked latency + tokens)
    if v_order:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
        x = np.arange(len(v_order))
        bottom = np.zeros(len(v_order))
        stages = [
            ("retrieval_s", "Retrieval", "#1ABC9C"),
            ("prompt_build_s", "Prompt", "#3498DB"),
            ("llm_call_s", "LLM", "#9B59B6"),
            ("validation_s", "Validation", "#F1C40F"),
            ("graph_build_s", "Graph", "#E67E22"),
            ("audit_write_s", "Audit", "#E74C3C"),
        ]
        for sk, lbl, col in stages:
            vals = np.array([variants[v]["resources"]["stage_timings_mean_s"].get(sk, 0.0) for v in v_order])
            ax1.bar(x, vals, bottom=bottom, label=lbl, color=col)
            bottom += vals
        ax1.set_xticks(x)
        ax1.set_xticklabels([f"Var {v}" for v in v_order])
        ax1.set_ylabel("Seconds / Decision")
        ax1.set_title("Stacked Stage Latency")
        ax1.legend(fontsize=7)

        t_in = [variants[v]["resources"]["tokens_in_mean"] for v in v_order]
        t_out = [variants[v]["resources"]["tokens_out_mean"] for v in v_order]
        ax2.bar(x - 0.18, t_in, 0.35, label="Tokens In", color="#5DADE2")
        ax2.bar(x + 0.18, t_out, 0.35, label="Tokens Out", color="#58D68D")
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"Var {v}" for v in v_order])
        ax2.set_ylabel("Tokens / Decision")
        ax2.set_title("Mean Tokens per Decision")
        ax2.legend(fontsize=8)
        p7 = plots_dir / "resource_breakdown.png"
        fig.tight_layout()
        fig.savefig(p7, dpi=150)
        plt.close(fig)
        saved["resource_breakdown"] = f"plots/{p7.name}"

    # 8. Optional multi-model comparison PNG
    if compare_runs and len(compare_runs) >= 2:
        models, acc_l, ece_l, lat_l = [], [], [], []
        for rm in compare_runs:
            vs = rm.get("variants", {})
            tv = "D" if "D" in vs else (list(vs.keys())[-1] if vs else None)
            if tv:
                models.append(f"{rm.get('model')}\n({tv})")
                acc_l.append(vs[tv]["decision"]["accuracy"])
                ece_l.append(vs[tv]["calibration"]["ece"])
                lat_l.append(vs[tv]["resources"]["latency_mean_s"])
        if len(models) >= 2:
            fig, ax = plt.subplots(figsize=(7.0, 4.2))
            x = np.arange(len(models))
            w = 0.25
            ax.bar(x - w, acc_l, w, label="Accuracy", color="#2ECC71")
            ax.bar(x, ece_l, w, label="ECE", color="#E67E22")
            ax.bar(x + w, [min(1.0, l / max(1.0, max(lat_l))) for l in lat_l], w, label="Norm. Latency", color="#3498DB")
            ax.set_xticks(x)
            ax.set_xticklabels(models)
            ax.set_title("Multi-Model Comparison")
            ax.legend()
            p8 = plots_dir / "multi_model_comparison.png"
            fig.tight_layout()
            fig.savefig(p8, dpi=150)
            plt.close(fig)
            saved["multi_model_comparison"] = f"plots/{p8.name}"

    # 9. Per-scenario-type accuracy heatmap
    all_types = sorted({t for v in v_order for t in variants[v].get("per_type_accuracy", {}).keys()})
    if all_types and v_order:
        mat = np.array(
            [[variants[v].get("per_type_accuracy", {}).get(t, 0.0) for v in v_order] for t in all_types]
        )
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        im = ax.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(len(v_order)))
        ax.set_yticks(range(len(all_types)))
        ax.set_xticklabels([f"Variant {v}" for v in v_order])
        ax.set_yticklabels(all_types)
        ax.set_title("Accuracy by Scenario Type Across Variants")
        for i in range(len(all_types)):
            for j in range(len(v_order)):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="black", fontsize=9)
        p9 = plots_dir / "per_type_heatmap.png"
        fig.tight_layout()
        fig.savefig(p9, dpi=150)
        plt.close(fig)
        saved["per_type_heatmap"] = f"plots/{p9.name}"

    # 10. A vs F on Loan Cases PNG
    if "A" in variants and "F" in variants:
        va, vf = variants["A"], variants["F"]
        a_loan = va.get("hybrid", {}).get("loan_arithmetic_accuracy")
        f_loan = vf.get("hybrid", {}).get("loan_arithmetic_accuracy")
        if a_loan is not None and f_loan is not None:
            fig, ax = plt.subplots(figsize=(6.8, 4.3))
            x = np.arange(3)
            w = 0.34
            ax.bar(
                x - w / 2,
                [va["decision"]["accuracy"], a_loan, va["conflict"]["conflict_f1"]],
                w,
                label="Variant A (Plain LLM)",
                color="#95A5A6",
            )
            ax.bar(
                x + w / 2,
                [vf["decision"]["accuracy"], f_loan, vf["conflict"]["conflict_f1"]],
                w,
                label="Variant F (Hybrid Rules)",
                color="#14B8A6",
            )
            ax.set_xticks(x)
            ax.set_xticklabels(["Overall Acc", "Loan Arith Acc", "Conflict F1"])
            ax.set_ylim(0, 1.1)
            ax.set_title("Variant A (Plain) vs. Variant F (Hybrid) on Loan Cases")
            ax.legend()
            ax.grid(axis="y", alpha=0.25)
            p10 = plots_dir / "loan_a_vs_f.png"
            fig.tight_layout()
            fig.savefig(p10, dpi=150)
            plt.close(fig)
            saved["loan_a_vs_f"] = f"plots/{p10.name}"

    # 11. Audit bytes with vs without graph + 12. Lineage scaling PNG
    if v_order:
        fig, ax = plt.subplots(figsize=(6.8, 4.1))
        x = np.arange(len(v_order))
        w = 0.35
        b_no = [variants[v]["resources"].get("audit_bytes_without_graph_mean", 0.0) for v in v_order]
        b_yes = [variants[v]["resources"].get("audit_bytes_with_graph_mean", 0.0) for v in v_order]
        ax.bar(x - w / 2, b_no, w, label="Without Graph", color="#64748B")
        ax.bar(x + w / 2, b_yes, w, label="With Graph", color="#3B82F6")
        ax.set_xticks(x)
        ax.set_xticklabels([f"Var {v}" for v in v_order])
        ax.set_ylabel("Mean Bytes / Decision")
        ax.set_title("Audit Record Size: Without vs. With Graph")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        p11 = plots_dir / "audit_bytes_comparison.png"
        fig.tight_layout()
        fig.savefig(p11, dpi=150)
        plt.close(fig)
        saved["audit_bytes_comparison"] = f"plots/{p11.name}"

    scale_rows = metrics_data.get("lineage_scaling", [])
    if scale_rows:
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        ns = [r["n_records"] for r in scale_rows]
        ax.plot(ns, [r["llm_tokens"] for r in scale_rows], marker="o", color="#EF4444", linewidth=2, label="LLM Scan Baseline (Tokens)")
        ax.plot(ns, [r["graph_tokens"] for r in scale_rows], marker="s", color="#14B8A6", linewidth=2, label="Graph Lineage Index (0 Tokens)")
        ax.set_xlabel("Audit Log Size (Past Decisions)")
        ax.set_ylabel("Total Tokens")
        ax.set_title("Lineage Impact Scaling: Graph Index vs. LLM Scan")
        ax.legend()
        ax.grid(alpha=0.25)
        p12 = plots_dir / "lineage_scaling.png"
        fig.tight_layout()
        fig.savefig(p12, dpi=150)
        plt.close(fig)
        saved["lineage_scaling"] = f"plots/{p12.name}"

    return saved


def format_run_mode_chip(metrics_data: Dict[str, Any]) -> str:
    """Return an honest run-mode chip distinguishing mock harness runs from live LLM runs."""
    if metrics_data.get("dry_run"):
        return "Mock LLM (pipeline harness)"
    model_name = metrics_data.get("model") or "unknown"
    return f"Live {model_name}"


def load_variant_runs(run_dir: Path) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load cached per-scenario JSONL rows keyed by scenario_id for each variant in run_dir."""
    runs_by_variant: Dict[str, Dict[str, Dict[str, Any]]] = {}
    if not run_dir.exists():
        return runs_by_variant
    for v in ("A", "B", "C", "D", "E", "F"):
        p = run_dir / f"runs_{v}.jsonl"
        if not p.exists():
            continue
        by_id: Dict[str, Dict[str, Any]] = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            sid = rec.get("scenario_id")
            if sid:
                by_id[str(sid)] = rec
        if by_id:
            runs_by_variant[v] = by_id
    return runs_by_variant


def intervals_overlap(
    ci1: Optional[Sequence[float]], ci2: Optional[Sequence[float]]
) -> bool:
    """Return True iff two closed [low, high] confidence intervals overlap."""
    if not ci1 or not ci2 or len(ci1) < 2 or len(ci2) < 2:
        return False
    return float(ci1[0]) <= float(ci2[1]) and float(ci2[0]) <= float(ci1[1])


def compute_shared_variant_metrics(
    metrics_data: Dict[str, Any],
    runs_by_variant: Optional[Dict[str, Dict[str, Dict[str, Any]]]],
    v1: str,
    v2: str,
) -> Tuple[int, Dict[str, Any], Dict[str, Any]]:
    """Score two variants strictly on the scenario IDs both share."""
    seed = int(metrics_data.get("seed", 42))
    variants = metrics_data.get("variants", {})

    if runs_by_variant and v1 in runs_by_variant and v2 in runs_by_variant:
        r1 = runs_by_variant[v1]
        r2 = runs_by_variant[v2]
        # Preserve canonical order (use v2 order if subset, else v1 order)
        shared_ids = [sid for sid in r2 if sid in r1]
        if not shared_ids:
            return 0, {}, {}
        m1 = compute_all_metrics([r1[sid] for sid in shared_ids], seed=seed)
        m2 = compute_all_metrics([r2[sid] for sid in shared_ids], seed=seed)
        return len(shared_ids), m1, m2

    if v1 not in variants or v2 not in variants:
        return 0, {}, {}

    m1 = variants[v1]
    m2 = variants[v2]
    if v1 == "D" and v2 == "E" and isinstance(metrics_data.get("d_on_e"), dict):
        d_on_e = metrics_data["d_on_e"]
        if d_on_e.get("count") == m2.get("count"):
            return int(m2.get("count", 0)), d_on_e, m2

    if m1.get("count") == m2.get("count"):
        return int(m1.get("count", 0)), m1, m2

    return 0, {}, {}


def build_ablation_rows(
    metrics_data: Dict[str, Any],
    runs_by_variant: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Build ordered (label, metrics_dict) rows including 'D on the same scenarios as E'."""
    variants = metrics_data.get("variants", {})
    rows: List[Tuple[str, Dict[str, Any]]] = []
    for v in ("A", "B", "C", "D", "E", "F"):
        if v not in variants:
            continue
        if v == "E" and "D" in variants:
            n_shared, d_shared, e_shared = compute_shared_variant_metrics(
                metrics_data, runs_by_variant, "D", "E"
            )
            if n_shared > 0 and d_shared:
                rows.append(("D on the same scenarios as E", d_shared))
                # If E had any IDs missing from D, report E on the shared set too for exact parity
                if (
                    runs_by_variant
                    and "E" in runs_by_variant
                    and len(runs_by_variant["E"]) != n_shared
                ):
                    rows.append((v, e_shared))
                    continue
        rows.append((v, variants[v]))
    return rows


def _build_what_did_not_improve(
    metrics_data: Dict[str, Any],
    runs_by_variant: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
) -> List[str]:
    """Generate honest like-for-like comparison notes on shared scenario IDs only.

    When two 95% confidence intervals overlap, reports 'difference within noise'
    instead of 'did not improve'.
    """
    notes: List[str] = []
    variants = metrics_data.get("variants", {})

    def _cmp(
        v1: str,
        v2: str,
        n_shared: int,
        label: str,
        val1: float,
        val2: float,
        *,
        ci1: Optional[Sequence[float]] = None,
        ci2: Optional[Sequence[float]] = None,
        lower_better: bool = False,
    ) -> None:
        not_improved = (val2 >= val1) if lower_better else (val2 <= val1)
        if not not_improved:
            return
        if ci1 and ci2 and len(ci1) >= 2 and len(ci2) >= 2:
            vals_str = (
                f"{val1:.4f} [{float(ci1[0]):.3f}, {float(ci1[1]):.3f}] -> "
                f"{val2:.4f} [{float(ci2[0]):.3f}, {float(ci2[1]):.3f}]"
            )
            phrase = "difference within noise" if intervals_overlap(ci1, ci2) else "did not improve"
        else:
            vals_str = f"{val1:.4f} -> {val2:.4f}"
            phrase = "did not improve"
        notes.append(f"- **{label} ({v1} -> {v2}, N={n_shared} shared)**: {phrase} ({vals_str}).")

    pairs_to_check = [
        ("C", "D", [("Decision Accuracy", "acc", False), ("ECE", "ece", True), ("Latency (s)", "lat", True)]),
        ("D", "E", [("Decision Accuracy", "acc", False), ("Conflict F1", "cf1", False), ("ECE", "ece", True)]),
        ("D", "F", [("Decision Accuracy", "acc", False), ("ECE", "ece", True)]),
        ("A", "D", [("Tokens In (efficiency)", "tin", True), ("Latency (s)", "lat", True)]),
    ]

    for v1, v2, checks in pairs_to_check:
        if v1 not in variants or v2 not in variants:
            continue
        n_shared, m1, m2 = compute_shared_variant_metrics(metrics_data, runs_by_variant, v1, v2)
        if n_shared <= 0 or not m1 or not m2:
            n1 = variants[v1].get("count", "?")
            n2 = variants[v2].get("count", "?")
            notes.append(
                f"- **{v1} -> {v2}**: skipped like-for-like comparison because per-scenario runs are unavailable to match differing N ({n1} vs {n2})."
            )
            continue
        ci1_map = m1.get("bootstrap_ci_95", {})
        ci2_map = m2.get("bootstrap_ci_95", {})
        for label, key, lower_better in checks:
            if key == "acc":
                _cmp(
                    v1,
                    v2,
                    n_shared,
                    label,
                    float(m1["decision"]["accuracy"]),
                    float(m2["decision"]["accuracy"]),
                    ci1=ci1_map.get("accuracy"),
                    ci2=ci2_map.get("accuracy"),
                    lower_better=lower_better,
                )
            elif key == "cf1":
                _cmp(
                    v1,
                    v2,
                    n_shared,
                    label,
                    float(m1["conflict"]["conflict_f1"]),
                    float(m2["conflict"]["conflict_f1"]),
                    ci1=ci1_map.get("conflict_f1"),
                    ci2=ci2_map.get("conflict_f1"),
                    lower_better=lower_better,
                )
            elif key == "ece":
                _cmp(
                    v1,
                    v2,
                    n_shared,
                    label,
                    float(m1["calibration"]["ece"]),
                    float(m2["calibration"]["ece"]),
                    ci1=ci1_map.get("ece"),
                    ci2=ci2_map.get("ece"),
                    lower_better=lower_better,
                )
            elif key == "lat":
                _cmp(
                    v1,
                    v2,
                    n_shared,
                    label,
                    float(m1["resources"]["latency_mean_s"]),
                    float(m2["resources"]["latency_mean_s"]),
                    lower_better=lower_better,
                )
            elif key == "tin":
                _cmp(
                    v1,
                    v2,
                    n_shared,
                    label,
                    float(m1["resources"]["tokens_in_mean"]),
                    float(m2["resources"]["tokens_in_mean"]),
                    lower_better=lower_better,
                )

    if not notes:
        notes.append("- All evaluated downstream transitions improved across tracked quality metrics, though schema/validation stages add latency and token overhead.")
    return notes


def generate_report(
    run_dir: Path,
    compare_dirs: Optional[List[Path]] = None,
) -> Path:
    """Write report.md and PNG plots into run_dir from metrics.json."""
    metrics_data = load_metrics(run_dir)
    runs_by_variant = load_variant_runs(run_dir)
    compare_runs = [metrics_data]
    if compare_dirs:
        for cd in compare_dirs:
            if cd.resolve() != run_dir.resolve():
                compare_runs.append(load_metrics(cd))

    saved_pngs = _save_png_plots(
        metrics_data, run_dir / "plots", compare_runs=compare_runs if len(compare_runs) >= 2 else None
    )

    mode_chip = format_run_mode_chip(metrics_data)
    ablation_rows = build_ablation_rows(metrics_data, runs_by_variant=runs_by_variant)
    selected_ids = metrics_data.get("selected_scenario_ids")

    lines = [
        f"# TrustChain AI Benchmark Report (`{metrics_data.get('run_id')}`)",
        "",
        f"> **Mode**: `{mode_chip}`",
        "",
        f"- **Run Mode Chip**: `{mode_chip}`",
        f"- **Model**: `{metrics_data.get('model')}`",
        f"- **Dry Run (Mock LLM)**: `{metrics_data.get('dry_run')}`",
        f"- **Scenarios Evaluated**: `{metrics_data.get('scenario_count')}` (split=`{metrics_data.get('split')}`, seed=`{metrics_data.get('seed')}`)",
        f"- **Timestamp (UTC)**: `{metrics_data.get('timestamp')}`",
    ]
    if selected_ids:
        lines.append(f"- **Selected Scenario IDs ({len(selected_ids)})**: `{', '.join(selected_ids)}`")

    lines.extend(
        [
            "",
            "## Ablation Summary",
            "",
            "> Every row reports its exact scenario count `N`. `D on the same scenarios as E` restricts `D` strictly to the scenario IDs shared with `E` for an apples-to-apples comparison.",
            "",
            "| Variant | N | Accuracy (95% CI) | Macro-F1 | Loan Arith. Acc | Rule Verif. | Conflict F1 (95% CI) | Halluc. Before | Prov. Integrity | ECE (95% CI) | Brier | AUROC | Mean Lat (s) | Tokens In/Out |",
            "| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |",
        ]
    )

    for row_label, vm in ablation_rows:
        acc_ci = vm["bootstrap_ci_95"]["accuracy"]
        cf1_ci = vm["bootstrap_ci_95"]["conflict_f1"]
        ece_ci = vm["bootstrap_ci_95"]["ece"]
        auroc = vm["calibration"]["auroc"]
        auroc_str = f"{auroc:.4f}" if auroc is not None else "N/A"
        loan_acc = vm.get("hybrid", {}).get("loan_arithmetic_accuracy")
        loan_str = f"{loan_acc:.4f}" if loan_acc is not None else "N/A"
        rv_rate = vm.get("hybrid", {}).get("rule_verification_rate")
        rv_str = f"{rv_rate:.4f}" if rv_rate is not None else "N/A"
        lines.append(
            f"| **{row_label}** | {vm['count']} | "
            f"{vm['decision']['accuracy']:.4f} [{acc_ci[0]:.3f}, {acc_ci[1]:.3f}] | "
            f"{vm['decision']['macro_f1']:.4f} | "
            f"{loan_str} | "
            f"{rv_str} | "
            f"{vm['conflict']['conflict_f1']:.4f} [{cf1_ci[0]:.3f}, {cf1_ci[1]:.3f}] | "
            f"{vm['provenance']['hallucinated_id_rate_before']:.4f} | "
            f"{vm['provenance']['provenance_integrity_rate']:.4f} | "
            f"{vm['calibration']['ece']:.4f} [{ece_ci[0]:.3f}, {ece_ci[1]:.3f}] | "
            f"{vm['calibration']['brier_score']:.4f} | "
            f"{auroc_str} | "
            f"{vm['resources']['latency_mean_s']:.2f} | "
            f"{vm['resources']['tokens_in_mean']:.0f} / {vm['resources']['tokens_out_mean']:.0f} |"
        )

    # Learning & Attribution & Lineage sections
    learning = metrics_data.get("learning", {})
    if learning:
        b = learning.get("before_calibration", {})
        a = learning.get("after_calibration", {})
        lines.extend(
            [
                "",
                "## Learning & Post-Hoc Calibration (Eval Split)",
                "",
                f"- **Eval Count (N)**: `{learning.get('eval_count')}` (Train N = `{learning.get('train_count')}`)",
                f"- **Before Calibration**: ECE = `{b.get('ece')}`, Brier = `{b.get('brier')}`",
                f"- **After Calibration + Feedback**: ECE = `{a.get('ece')}`, Brier = `{a.get('brier')}`",
            ]
        )

    attr = metrics_data.get("attribution", {})
    if attr:
        lo = attr.get("llm_only", {})
        gb = attr.get("graph_based", {})
        n_total = attr.get("evaluated_cases", 0)
        lo_n = lo.get("evaluated_cases", n_total)
        gb_n = gb.get("evaluated_cases", n_total)
        lines.extend(
            [
                "",
                "## Error Attribution Comparison",
                "",
                f"- **Evaluated Misleading-Evidence Cases (N)**: `{n_total}`",
                f"- **LLM-Only** (`N={lo_n}`): Top-1 = `{lo.get('top_1_accuracy')}`, Top-2 = `{lo.get('top_2_accuracy')}`, Mean Tokens = `{lo.get('tokens_mean')}`",
                f"- **Graph-Based** (`N={gb_n}`): Top-1 = `{gb.get('top_1_accuracy')}`, Top-2 = `{gb.get('top_2_accuracy')}`, Mean Tokens = `{gb.get('tokens_mean')}`",
            ]
        )
        if metrics_data.get("dry_run"):
            lines.append(
                "- **Mock LLM Note**: `Mock LLM (pipeline harness)` (`dry_run=True`) directly returns the scenario's planted `misleading_evidence_id`; treat LLM-only attribution scores here as a harness verification rather than live LLM attribution accuracy."
            )

    lineage = metrics_data.get("lineage", {})
    if lineage:
        gi = lineage.get("graph_index", {})
        lb = lineage.get("llm_baseline", {})
        lines.extend(
            [
                "",
                "## Cross-Decision Lineage Benchmark",
                "",
                f"- **Target Source**: `{lineage.get('target_source')}`",
                f"- **Graph Index (`impact_of_source`)**: hits=`{gi.get('matched_count')}`, LLM calls=`{gi.get('llm_calls')}`, tokens=`{gi.get('total_tokens')}`, latency=`{gi.get('latency_s')}s`",
                f"- **LLM Scan Baseline**: hits=`{lb.get('matched_count')}`, scanned=`{lb.get('records_scanned')}`, LLM calls=`{lb.get('llm_calls')}`, tokens=`{lb.get('total_tokens')}`, latency=`{lb.get('latency_s')}s`",
            ]
        )

    scale_rows = metrics_data.get("lineage_scaling", [])
    if scale_rows:
        lines.extend(
            [
                "",
                "## Lineage Scaling (Before vs. After Graph)",
                "",
                "| Audit Records | Graph Calls / Tokens | Graph Recall | LLM Baseline Calls | LLM Baseline Tokens | LLM Baseline Recall |",
                "| ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for sr in scale_rows:
            lines.append(
                f"| {sr['n_records']} | {sr['graph_calls']} / {sr['graph_tokens']} | {sr['graph_recall']:.4f} | "
                f"{sr['llm_calls']} | {sr['llm_tokens']} | {sr['llm_recall']:.4f} |"
            )

    lines.extend(["", "## What Did Not Improve (Honest Assessment)", ""])
    lines.extend(_build_what_did_not_improve(metrics_data, runs_by_variant=runs_by_variant))

    lines.extend(["", "## Generated Plots", ""])
    for name, rel_path in saved_pngs.items():
        lines.append(f"### {name.replace('_', ' ').title()}")
        lines.append(f"![{name}]({rel_path})")
        lines.append("")

    report_path = run_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate TrustChain benchmark report.md and plots."
    )
    parser.add_argument("--run", required=True, help="Run ID or path under benchmarks/results/.")
    parser.add_argument(
        "--compare",
        nargs="*",
        default=None,
        help="Optional additional run IDs/paths for multi-model comparison plot.",
    )
    args = parser.parse_args()
    run_dir = resolve_run_dir(args.run)
    compare_dirs = [resolve_run_dir(c) for c in args.compare] if args.compare else None
    report_path = generate_report(run_dir, compare_dirs=compare_dirs)
    print(f"Generated report -> {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
