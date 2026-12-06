"""Unit tests for TrustChain AI using deterministic mock LLM (no Ollama required)."""

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from audit.audit import append_audit_record, build_audit_record
from audit.lineage import impact_of_source
from benchmarks.generate_dataset import generate_dataset, write_dataset
from benchmarks.metrics import (
    compute_auroc,
    compute_brier_score,
    compute_classification_metrics,
    compute_conflict_metrics,
    compute_ece,
    compute_missing_info_metrics,
)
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
