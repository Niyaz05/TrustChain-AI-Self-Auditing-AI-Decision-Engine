"""Unit tests for TrustChain AI using deterministic mock LLM (no Ollama required)."""

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from audit.audit import append_audit_record, build_audit_record
from audit.lineage import impact_of_source
from benchmarks.generate_dataset import generate_dataset, write_dataset
from benchmarks.metrics import (
    compute_all_metrics,
    compute_auroc,
    compute_brier_score,
    compute_classification_metrics,
    compute_conflict_metrics,
    compute_ece,
    compute_missing_info_metrics,
)
from benchmarks.report import (
    _build_what_did_not_improve,
    build_ablation_rows,
    compute_shared_variant_metrics,
    format_run_mode_chip,
    generate_report,
    intervals_overlap,
)
from benchmarks.run import _select_stratified
from engine.decision import run_decision_traced
from engine.graph_builder import build_graph
from engine.llm_client import set_mock_responder
from engine.schemas import Conflict, DecisionOutput, EvidenceItem
from feedback.confidence_store import (
    apply_calibration_map,
    attribute_error_graph,
    fit_calibration_map,
)
from ingest.chunker import chunk_pages
from ingest.loader import UnreadableDocumentError, load_document
from ingest.retriever import BM25Retriever, chunks_to_context


@pytest.fixture(autouse=True)
def clear_mock_llm():
    """Ensure mock responder is always cleared after each test."""
    yield
    set_mock_responder(None)


def test_metrics_hand_computed():
    """Verify accuracy, macro-F1, Brier score, ECE, AUROC, and conflict F1."""
    y_true = ["APPROVE", "APPROVE", "REJECT", "ESCALATE"]
    y_pred = ["APPROVE", "REJECT", "REJECT", "ESCALATE"]
    cls = compute_classification_metrics(y_true, y_pred)
    assert cls["accuracy"] == 0.75
    # APPROVE: tp=1, fp=0, fn=1 -> f1=2/3=0.6667
    # REJECT: tp=1, fp=1, fn=0 -> f1=2/3=0.6667
    # ESCALATE: tp=1, fp=0, fn=0 -> f1=1.0
    assert cls["macro_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1.0) / 3, abs=1e-3)

    # Brier: ((0.9-1)^2 + (0.8-0)^2 + (0.7-1)^2 + (0.6-1)^2) / 4 = (0.01+0.64+0.09+0.16)/4 = 0.225
    confs = [0.9, 0.8, 0.7, 0.6]
    corr = [True, False, True, True]
    assert compute_brier_score(confs, corr) == pytest.approx(0.225, abs=1e-4)

    # 10-bin ECE: [0.6,0.7)->1/1=1.0 vs 0.6 (0.4); [0.7,0.8)->1.0 vs 0.7 (0.3);
    # [0.8,0.9)->0.0 vs 0.8 (0.8); [0.9,1.0]->1.0 vs 0.9 (0.1) => mean=1.6/4=0.4
    ece, bins = compute_ece(confs, corr, n_bins=10)
    assert len(bins) == 10
    assert ece == pytest.approx(0.4, abs=1e-4)

    # AUROC: pos=[0.9, 0.7, 0.6], neg=[0.8] -> 1 pos > neg out of 3 => 1/3
    assert compute_auroc(confs, corr) == pytest.approx(1 / 3, abs=1e-4)

    # Conflict F1 (order-insensitive)
    c_m = compute_conflict_metrics(
        [[["E1", "E2"]], []],
        [[("E2", "E1")], [("E1", "E3")]],
    )
    # tp=1, fp=1, fn=0 -> prec=0.5, rec=1.0, f1=2/3
    assert c_m["conflict_precision"] == 0.5
    assert c_m["conflict_recall"] == 1.0
    assert c_m["conflict_f1"] == pytest.approx(2 / 3, abs=1e-4)

    miss_m = compute_missing_info_metrics(
        [[{"keywords": ["folio", "receipt"]}], []],
        [["Missing hotel folio"], ["Something unexpected"]],
    )
    assert miss_m["missing_info_recall"] == 1.0
    assert miss_m["missing_info_false_alarm_rate"] == 1.0


def test_provenance_overwrite_drops_hallucinated_e99_and_caps_conflict():
    """Verify Variant C/D drop E99, overwrite source/reliability, and cap conflict confidence."""

    def mock_responder(system: str, user: str, use_json: bool) -> str:
        return json.dumps(
            {
                "decision": "Approve under v2 policy",
                "decision_label": "APPROVE",
                "confidence": 0.91,
                "reasoning_path": [
                    "E1 (2022) requires manual check while E2 (2025) allows auto approval.",
                    "E99 fabricated extra guarantee.",
                ],
                "evidence": [
                    {
                        "id": "E1",
                        "content": "Manual check required",
                        "source": "forged_source",
                        "reliability": 0.99,
                        "timestamp": "2099-01-01",
                    },
                    {
                        "id": "E2",
                        "content": "Auto approval allowed",
                        "source": "policy_v2",
                        "reliability": 0.92,
                        "timestamp": "2025-02-10",
                    },
                    {
                        "id": "E99",
                        "content": "Hallucinated rule",
                        "source": "fake_doc",
                        "reliability": 1.0,
                        "timestamp": "2025-01-01",
                    },
                ],
                "conflicts": [
                    {
                        "evidence_a": "E1",
                        "evidence_b": "E2",
                        "description": "v1 vs v2 contradiction",
                    }
                ],
                "missing_info": ["Confirmation of v1 retirement"],
                "policy_constraints": ["Must verify receipt"],
            }
        )

    set_mock_responder(mock_responder)
    context = [
        {
            "id": "E1",
            "source": "policy_doc_v1",
            "date": "2022-03-01",
            "reliability": 0.70,
            "text": "Manual check required for claims.",
        },
        {
            "id": "E2",
            "source": "policy_doc_v2",
            "date": "2025-02-10",
            "reliability": 0.92,
            "text": "Auto approval allowed under $500.",
        },
    ]

    decision, trace = run_decision_traced(
        "Approve claim?", context, domain="expense", variant="D", use_feedback=False
    )

    ev_ids = {ev.id for ev in decision.evidence}
    assert "E99" not in ev_ids
    assert ev_ids == {"E1", "E2"}
    e1 = next(ev for ev in decision.evidence if ev.id == "E1")
    assert e1.source == "policy_doc_v1"
    assert e1.reliability == 0.70
    assert e1.timestamp == "2022-03-01"
    assert trace["hallucinated_ids_before_drop"] == 1
    assert trace["provenance_intact"] is True
    # Conflict cap (0.65) minus 1 missing_info (-0.05) = 0.60
    assert decision.confidence == pytest.approx(0.60, abs=1e-4)
    assert any("capped" in s.lower() for s in decision.reasoning_path)


def test_bm25_retrieval_and_version_family_preservation():
    """BM25 returns relevant chunk and preserves both newest and oldest versions of a family."""
    chunks = [
        {
            "chunk_id": "expense_policy_v1.txt#p1:c1",
            "source": "expense_policy_v1.txt#p1",
            "filename": "expense_policy_v1.txt",
            "page": 1,
            "date": "2022-03-01",
            "reliability": 0.7,
            "text": "Client workshop travel claims over $250 require manual VP pre-approval.",
        },
        {
            "chunk_id": "expense_policy_v2.txt#p1:c1",
            "source": "expense_policy_v2.txt#p1",
            "filename": "expense_policy_v2.txt",
            "page": 1,
            "date": "2025-02-15",
            "reliability": 0.9,
            "text": "Client workshop travel claims up to $500 are auto-approved with digital receipts and manager sign-off.",
        },
        {
            "chunk_id": "vendor_security.md#p1:c1",
            "source": "vendor_security.md#p1",
            "filename": "vendor_security.md",
            "page": 1,
            "date": "2025-01-20",
            "reliability": 0.95,
            "text": "SaaS vendors under $5000 require SOC2 Type II report and manager sign-off for onboarding.",
        },
        {
            "chunk_id": "parking_guide.txt#p1:c1",
            "source": "parking_guide.txt#p1",
            "filename": "parking_guide.txt",
            "page": 1,
            "date": "2025-01-05",
            "reliability": 0.8,
            "text": "Garage parking validation requires a visitor badge at reception.",
        },
    ]
    retriever = BM25Retriever(chunks)
    # Retrieve top 2 only: even with k=2, both expense_policy_v1 and expense_policy_v2 must be preserved!
    hits = retriever.retrieve("client workshop travel claims auto-approved", k=2)
    sources = {h["source"] for h in hits}
    assert "expense_policy_v2.txt#p1" in sources
    assert "expense_policy_v1.txt#p1" in sources

    ctx = chunks_to_context(hits)
    assert ctx[0]["id"] == "E1"
    assert len(ctx) == 2


def test_chunker_and_unreadable_pdf_rejection(tmp_path: Path):
    """Verify date extraction, chunking, and unreadable file error handling."""
    doc_file = tmp_path / "leave_policy_v1.txt"
    words = " ".join(f"word{i}" for i in range(260))
    doc_file.write_text(f"Date: 2024-07-01\n\n{words}", encoding="utf-8")

    pages = load_document(doc_file)
    chunks = chunk_pages(pages, reliability=0.85, target_words=150, overlap_words=25)
    assert len(chunks) >= 2
    assert chunks[0]["source"] == "leave_policy_v1.txt#p1"
    assert chunks[0]["date"] == "2024-07-01"
    assert chunks[0]["reliability"] == 0.85

    bad_pdf = tmp_path / "scanned.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\nnot a valid pdf")
    with pytest.raises(UnreadableDocumentError):
        load_document(bad_pdf)


def test_histogram_calibration_fit_and_apply():
    """Verify 5-bin histogram binning maps stated confidence to empirical bin accuracy."""
    confs = [0.85, 0.90, 0.95, 0.82, 0.30, 0.25]
    outs = [True, False, True, False, True, True]
    cal_map = fit_calibration_map(confs, outs, n_bins=5)
    # Bin [0.8, 1.0]: 4 samples, 2 True -> 0.5
    assert apply_calibration_map(0.92, cal_map) == pytest.approx(0.5, abs=1e-4)
    # Bin [0.2, 0.4): 2 samples, 2 True -> 1.0
    assert apply_calibration_map(0.30, cal_map) == pytest.approx(1.0, abs=1e-4)


def test_graph_based_attribution_ranks_planted_source_first():
    """On a toy conflict case, graph-based attribution ranks stale conflicting E1 first."""
    decision = DecisionOutput(
        decision="Approve under v2",
        decision_label="APPROVE",
        confidence=0.60,
        domain="vendor",
        reasoning_path=[
            "E1 (2022) requires manual check.",
            "E2 (2025) allows auto-approval; E3 verifies SOC2, overriding E1.",
        ],
        evidence=[
            EvidenceItem(
                id="E1",
                content="Manual check",
                source="policy_v1",
                reliability=0.65,
                timestamp="2022-03-01",
            ),
            EvidenceItem(
                id="E2",
                content="Auto approval",
                source="policy_v2",
                reliability=0.95,
                timestamp="2025-02-10",
            ),
            EvidenceItem(
                id="E3",
                content="SOC2 passed",
                source="compliance_log",
                reliability=0.96,
                timestamp="2025-04-10",
            ),
        ],
        conflicts=[
            Conflict(
                evidence_a="E1",
                evidence_b="E2",
                description="v1 manual vs v2 auto",
            )
        ],
    )
    graph = build_graph(decision)
    record = build_audit_record("Can vendor auto-approve?", decision, graph)
    attr = attribute_error_graph(record, verbalize_with_llm=False)
    assert attr["suspects"][0] == "E1"


def test_dataset_generator_deterministic_and_consistent(tmp_path: Path):
    """Dataset has 70 scenarios (7 domains x 10), 50/50 split, and identical output for same seed."""
    d1 = generate_dataset(seed=42)
    d2 = generate_dataset(seed=42)
    assert d1 == d2
    assert len(d1) == 70

    domains = {s["domain"] for s in d1}
    assert len(domains) == 7
    assert "loan" in domains
    assert sum(1 for s in d1 if s["split"] == "train") == 35
    assert sum(1 for s in d1 if s["split"] == "test") == 35

    for sc in d1:
        assert sc["gold_label"] in ("APPROVE", "REJECT", "ESCALATE")
        assert sc["outcome_correct_if_label"] in ("APPROVE", "REJECT", "ESCALATE")
        ev_ids = {ev["id"] for ev in sc["context"]}
        assert set(sc["gold_evidence_ids"]).issubset(ev_ids)
        for a, b in sc["gold_conflicts"]:
            assert a in ev_ids and b in ev_ids
        if sc["misleading_evidence_id"] is not None:
            assert sc["misleading_evidence_id"] in ev_ids

    p1 = tmp_path / "a.json"
    p2 = tmp_path / "b.json"
    write_dataset(p1, seed=42)
    write_dataset(p2, seed=42)
    assert p1.read_text() == p2.read_text()


def test_cross_decision_lineage_index(tmp_path: Path):
    """Verify bipartite lineage lookup finds all decisions relying on a bad source."""
    log_path = tmp_path / "audit.jsonl"
    d1 = DecisionOutput(
        decision="Approved claim",
        decision_label="APPROVE",
        confidence=0.9,
        domain="expense",
        reasoning_path=["E1 supports"],
        evidence=[
            EvidenceItem(
                id="E1",
                content="Rule",
                source="bad_memo_v1",
                reliability=0.8,
                timestamp="2022-01-01",
            )
        ],
    )
    d2 = DecisionOutput(
        decision="Rejected claim",
        decision_label="REJECT",
        confidence=0.9,
        domain="expense",
        reasoning_path=["E1 denies"],
        evidence=[
            EvidenceItem(
                id="E1",
                content="Rule 2",
                source="good_policy_v2",
                reliability=0.95,
                timestamp="2025-01-01",
            )
        ],
    )
    r1 = build_audit_record("q1", d1, build_graph(d1))
    r2 = build_audit_record("q2", d2, build_graph(d2))
    append_audit_record(r1, log_path=log_path)
    append_audit_record(r2, log_path=log_path)

    impacted = impact_of_source("bad_memo_v1", log_path=log_path)
    assert len(impacted) == 1
    assert impacted[0]["decision_id"] == r1["decision_id"]


def _make_run_row(
    variant: str,
    scenario_id: str,
    *,
    gold: str,
    pred: str,
    conf: float,
    domain: str = "expense",
    stype: str = "version_conflict",
) -> Dict[str, Any]:
    return {
        "variant": variant,
        "scenario_id": scenario_id,
        "domain": domain,
        "type": stype,
        "split": "test",
        "decision_id": f"{variant}_{scenario_id}",
        "gold_label": gold,
        "pred_label": pred,
        "confidence": conf,
        "gold_evidence_ids": ["E1"],
        "pred_evidence_ids": ["E1"],
        "gold_conflicts": [],
        "pred_conflicts": [],
        "gold_missing": [],
        "pred_missing": [],
        "hallucinated_ids_before_drop": 0,
        "provenance_intact": True,
        "json_valid": True,
        "retries": 0,
        "reask_used": False,
        "tokens_in": 100,
        "tokens_out": 40,
        "total_latency_s": 0.01,
        "audit_trace_bytes": 500,
        "stage_timings": {"llm_call_s": 0.0},
    }


def test_stratified_selection_seeded_and_includes_loan():
    """Verify --limit selection is seeded, covers domains/types, and always includes loan."""
    ds = generate_dataset(seed=42)
    sel_a1 = _select_stratified(ds, limit=20, split="all", seed=42)
    sel_a2 = _select_stratified(ds, limit=20, split="all", seed=42)
    sel_b = _select_stratified(ds, limit=20, split="all", seed=99)

    assert len(sel_a1) == 20
    assert [s["id"] for s in sel_a1] == [s["id"] for s in sel_a2]
    assert [s["id"] for s in sel_a1] != [s["id"] for s in sel_b]

    # All 7 domains (including loan) and all 6 scenario types covered at N=20
    assert len({s["domain"] for s in sel_a1}) == 7
    assert "loan" in {s["domain"] for s in sel_a1}
    assert len({s["type"] for s in sel_a1}) == 6

    # Not just first-N in file order
    assert [s["id"] for s in sel_a1] != [s["id"] for s in ds[:20]]

    # Even tiny limit=1 must include a loan scenario
    sel_one = _select_stratified(ds, limit=1, split="all", seed=42)
    assert len(sel_one) == 1
    assert sel_one[0]["domain"] == "loan"


def test_shared_id_comparison_and_d_on_e_row(tmp_path: Path):
    """Verify ablation table adds 'D on the same scenarios as E' and compares shared IDs only."""
    # D has 4 scenarios: S1,S2 correct (accuracy 1.0 on S1-S2); S3 wrong, S4 correct (0.5 on S3-S4) -> overall D = 0.75
    d_rows = [
        _make_run_row("D", "S1", gold="APPROVE", pred="APPROVE", conf=0.9),
        _make_run_row("D", "S2", gold="APPROVE", pred="APPROVE", conf=0.9),
        _make_run_row("D", "S3", gold="REJECT", pred="APPROVE", conf=0.9),
        _make_run_row("D", "S4", gold="REJECT", pred="REJECT", conf=0.9),
    ]
    # E only has S3 and S4 (same 50% subset score: 0.5)
    e_rows = [
        _make_run_row("E", "S3", gold="REJECT", pred="APPROVE", conf=0.85),
        _make_run_row("E", "S4", gold="REJECT", pred="REJECT", conf=0.85),
    ]
    (tmp_path / "runs_D.jsonl").write_text(
        "\n".join(json.dumps(r) for r in d_rows) + "\n", encoding="utf-8"
    )
    (tmp_path / "runs_E.jsonl").write_text(
        "\n".join(json.dumps(r) for r in e_rows) + "\n", encoding="utf-8"
    )
    metrics_payload = {
        "run_id": "shared_id_test",
        "timestamp": "2026-12-08T00:00:00+00:00",
        "model": "gemma4",
        "dry_run": False,
        "seed": 42,
        "split": "all",
        "scenario_count": 4,
        "variants": {
            "D": compute_all_metrics(d_rows, seed=42),
            "E": compute_all_metrics(e_rows, seed=42),
        },
        "attribution": {
            "evaluated_cases": 2,
            "llm_only": {"evaluated_cases": 2, "top_1_accuracy": 0.5, "top_2_accuracy": 1.0, "tokens_mean": 300.0},
            "graph_based": {"evaluated_cases": 2, "top_1_accuracy": 1.0, "top_2_accuracy": 1.0, "tokens_mean": 0.0},
        },
    }
    (tmp_path / "metrics.json").write_text(json.dumps(metrics_payload), encoding="utf-8")

    report_path = generate_report(tmp_path)
    report_text = report_path.read_text(encoding="utf-8")

    # Mode chip for live run + attribution N/top-1/top-2/mean tokens
    assert "Live gemma4" in report_text
    assert "**D on the same scenarios as E** | 2 | 0.5000" in report_text
    assert "**D** | 4 | 0.7500" in report_text
    assert "**E** | 2 | 0.5000" in report_text
    assert "**LLM-Only** (`N=2`): Top-1 = `0.5`, Top-2 = `1.0`, Mean Tokens = `300.0`" in report_text
    assert "**Graph-Based** (`N=2`): Top-1 = `1.0`, Top-2 = `1.0`, Mean Tokens = `0.0`" in report_text

    # Like-for-like D -> E comparison must compare 0.5000 -> 0.5000 on N=2 shared, NOT 0.7500 -> 0.5000
    assert "D -> E, N=2 shared" in report_text
    assert "0.7500" not in [ln for ln in report_text.splitlines() if "D -> E" in ln][0]


def test_ci_overlap_wording_and_mock_labels(tmp_path: Path):
    """Verify CI overlap emits 'difference within noise', non-overlap emits 'did not improve', and mock chip renders."""
    assert intervals_overlap([0.75, 0.95], [0.65, 0.85]) is True
    assert intervals_overlap([0.85, 0.95], [0.45, 0.65]) is False

    def _stub_variant(count: int, acc: float, acc_ci, ece: float, ece_ci) -> Dict[str, Any]:
        return {
            "count": count,
            "decision": {"accuracy": acc, "macro_f1": acc},
            "conflict": {"conflict_f1": 0.9},
            "calibration": {"ece": ece, "brier_score": 0.1, "auroc": 0.7},
            "bootstrap_ci_95": {
                "accuracy": acc_ci,
                "conflict_f1": [0.8, 1.0],
                "ece": ece_ci,
            },
            "resources": {"latency_mean_s": 1.0, "tokens_in_mean": 200.0},
        }

    # C -> D overlaps on accuracy; D -> E does NOT overlap on accuracy (gap [0.85,0.95] vs [0.45,0.65])
    metrics_data = {
        "run_id": "ci_test",
        "model": "gemma4",
        "dry_run": True,
        "seed": 42,
        "variants": {
            "C": _stub_variant(20, 0.88, [0.75, 0.95], 0.10, [0.05, 0.18]),
            "D": _stub_variant(20, 0.85, [0.85, 0.95], 0.12, [0.06, 0.20]),
            "E": _stub_variant(20, 0.55, [0.45, 0.65], 0.14, [0.07, 0.22]),
        },
        "d_on_e": _stub_variant(20, 0.85, [0.85, 0.95], 0.12, [0.06, 0.20]),
    }
    notes = _build_what_did_not_improve(metrics_data)
    acc_cd = next(n for n in notes if "Decision Accuracy (C -> D" in n)
    acc_de = next(n for n in notes if "Decision Accuracy (D -> E" in n)

    assert "difference within noise" in acc_cd
    assert "did not improve" not in acc_cd
    assert "did not improve" in acc_de
    assert "difference within noise" not in acc_de

    assert format_run_mode_chip({"dry_run": True, "model": "gemma4"}) == "Mock LLM (pipeline harness)"
    assert format_run_mode_chip({"dry_run": False, "model": "gemma4"}) == "Live gemma4"


def test_benchmarks_tab_renders_honest_chip_and_matched_row():
    """Verify the Streamlit Benchmarks tab renders the honest mode chip, D-on-E row, and attribution stats."""
    from streamlit.testing.v1 import AppTest

    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=60)
    at.run()
    assert not at.exception

    all_md = "\n".join(m.value for m in at.markdown)
    assert "Mock LLM (pipeline harness)" in all_md
    assert "Error attribution comparison" in all_md

    # Verify at least one dataframe includes 'D on the same scenarios as E' with N column
    found_d_on_e = False
    found_attr = False
    for df in at.dataframe:
        vals = df.value
        if "Variant" in vals.columns and "N" in vals.columns:
            if "D on the same scenarios as E" in list(vals["Variant"]):
                found_d_on_e = True
        if "Method" in vals.columns and "Top-1" in vals.columns and "Top-2" in vals.columns and "Mean Tokens" in vals.columns and "N" in vals.columns:
            found_attr = True
    assert found_d_on_e
    assert found_attr
