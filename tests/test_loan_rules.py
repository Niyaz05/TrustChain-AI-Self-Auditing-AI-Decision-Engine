"""Unit tests for the hybrid rules/ package, quote verification, and loan demo cases."""

import json
from pathlib import Path

import pytest

from engine.decision import run_decision_traced
from engine.llm_client import set_mock_responder
from rules.applicant import parse_applicant
from rules.engine import evaluate
from rules.extract import extract_rules, verify_rule_against_chunk
from rules.loan_cases import load_loan_case
from rules.reasons import DISCLAIMER, generate_applicant_reasons
from rules.resolve import resolve
from rules.schemas import ApplicantProfile, ExtractedRule


@pytest.fixture(autouse=True)
def clear_mock():
    yield
    set_mock_responder(None)


def test_rules_engine_arithmetic_and_conditional_dti():
    """Verify exact DTI, conditional 50% DTI at score >= 720, LTV, and tenure checks."""
    rules_v1 = [
        ExtractedRule(
            rule_id="R1",
            policy_source="policy_v1",
            policy_date="2022-03-01",
            evidence_id="E1",
            metric="dti_max",
            value=40.0,
            quote="Maximum DTI: 40%",
            extracted_by="regex",
        ),
        ExtractedRule(
            rule_id="R2",
            policy_source="policy_v1",
            policy_date="2022-03-01",
            evidence_id="E1",
            metric="ltv_max",
            value=80.0,
            quote="Maximum LTV: 80%",
            extracted_by="regex",
        ),
    ]
    rules_v2 = [
        ExtractedRule(
            rule_id="R3",
            policy_source="policy_v2",
            policy_date="2025-02-10",
            evidence_id="E2",
            metric="dti_max",
            value=45.0,
            condition="50% if credit score >= 720",
            condition_metric="credit_score",
            condition_op=">=",
            condition_threshold=720.0,
            condition_value=50.0,
            quote="Maximum DTI: 45% (or up to 50% if credit score >= 720)",
            extracted_by="regex",
        ),
        ExtractedRule(
            rule_id="R4",
            policy_source="policy_v2",
            policy_date="2025-02-10",
            evidence_id="E2",
            metric="employment_years_min",
            value=1.0,
            quote="Minimum employment: 1 year",
            extracted_by="regex",
        ),
    ]

    # DTI 42% (2100/5000): fails v1 (40%), passes v2 (45%)
    prof = ApplicantProfile(
        applicant_id="T1",
        monthly_income=5000.0,
        monthly_debt=2100.0,
        credit_score=710.0,
        loan_amount=300000.0,
        property_value=400000.0,
        employment_years=3.0,
        has_income_proof=True,
        payslip_count=3,
    )
    c1 = evaluate(prof, rules_v1)
    c2 = evaluate(prof, rules_v2)
    assert c1[0].result_value == 42.0 and c1[0].passed is False
    assert c1[1].result_value == 75.0 and c1[1].passed is True
    assert c2[0].result_value == 42.0 and c2[0].threshold == 45.0 and c2[0].passed is True

    # DTI 48% with score 730 -> conditional 50% limit triggers and passes!
    prof_high_score = prof.model_copy(update={"monthly_debt": 2400.0, "credit_score": 730.0})
    c_cond = evaluate(prof_high_score, rules_v2)
    assert c_cond[0].result_value == 48.0
    assert c_cond[0].threshold == 50.0
    assert c_cond[0].passed is True


def test_quote_verification_rejects_bad_quote_and_bad_number():
    """Rules whose quote is missing from chunk or lacks numeric value must be rejected."""
    ctx_map = {
        "E1": {
            "id": "E1",
            "source": "lending_policy_v2.txt",
            "date": "2025-02-10",
            "text": "Maximum DTI: 45% of verified gross monthly income.",
        }
    }
    # 1. Fabricated quote
    ok1, rej1 = verify_rule_against_chunk(
        {"evidence_id": "E1", "metric": "dti_max", "value": 45, "quote": "DTI cap is 45%"},
        ctx_map,
        1,
    )
    assert ok1 is None and rej1 is not None
    assert "quote not found" in rej1.reason

    # 2. Quote exists, but claimed numeric value (55) is absent from quote
    ok2, rej2 = verify_rule_against_chunk(
        {
            "evidence_id": "E1",
            "metric": "dti_max",
            "value": 55,
            "quote": "Maximum DTI: 45% of verified gross monthly income.",
        },
        ctx_map,
        2,
    )
    assert ok2 is None and rej2 is not None
    assert "value 55 not found" in rej2.reason

    # 3. Valid quote + matching value accepted
    ok3, rej3 = verify_rule_against_chunk(
        {
            "evidence_id": "E1",
            "metric": "dti_max",
            "value": 45,
            "quote": "Maximum DTI: 45% of verified gross monthly income.",
        },
        ctx_map,
        3,
    )
    assert rej3 is None and ok3 is not None and ok3.value == 45.0


def test_loan_cases_l1_to_l5_deterministic_rules():
    """Verify L1 APPROVE, L2 conflict+cap, L3 REJECT+reasons, L4 ESCALATE, L5 discrepancy REJECT."""
    # L1
    c1 = load_loan_case("L1")
    r1, _ = extract_rules(c1["context"], use_llm=False)
    p1 = parse_applicant(c1["context"])
    res1 = resolve(p1, r1, evaluate(p1, r1), c1["context"])
    assert res1.code_label == "APPROVE"
    assert len(res1.conflicts) == 0

    # L2
    c2 = load_loan_case("L2")
    r2, _ = extract_rules(c2["context"], use_llm=False)
    p2 = parse_applicant(c2["context"])
    res2 = resolve(p2, r2, evaluate(p2, r2), c2["context"])
    assert res2.code_label == "APPROVE"
    assert len(res2.conflicts) == 1
    assert res2.confidence_cap == 0.65
    assert any("superseded" in m.lower() for m in res2.missing_info)

    # L3
    c3 = load_loan_case("L3")
    r3, _ = extract_rules(c3["context"], use_llm=False)
    p3 = parse_applicant(c3["context"])
    res3 = resolve(p3, r3, evaluate(p3, r3), c3["context"])
    assert res3.code_label == "REJECT"
    reasons3 = generate_applicant_reasons(res3.checks, p3, res3.code_label)
    assert any("53.3%" in r for r in reasons3)
    assert any("610" in r for r in reasons3)
    assert reasons3[-1] == DISCLAIMER

    # L4 (missing payslip)
    c4 = load_loan_case("L4")
    r4, _ = extract_rules(c4["context"], use_llm=False)
    p4 = parse_applicant(c4["context"])
    assert p4.has_income_proof is False
    res4 = resolve(p4, r4, evaluate(p4, r4), c4["context"])
    assert res4.code_label == "ESCALATE"

    # L5 (declared 9000 vs payslip 5200)
    c5 = load_loan_case("L5")
    r5, _ = extract_rules(c5["context"], use_llm=False)
    p5 = parse_applicant(c5["context"])
    assert p5.monthly_income == 5200.0
    assert len(p5.discrepancy_conflicts) == 1
    res5 = resolve(p5, r5, evaluate(p5, r5), c5["context"])
    assert res5.code_label == "REJECT"
    assert len(res5.conflicts) >= 1


def test_llm_code_disagreement_keeps_code_label_and_caps_confidence():
    """If LLM returns REJECT while code resolves APPROVE, code label wins and confidence <= 0.60."""

    def disagree_mock(system: str, user: str, use_json: bool) -> str:
        return json.dumps(
            {
                "decision": "Reject loan due to legacy DTI limit.",
                "decision_label": "REJECT",
                "confidence": 0.92,
                "reasoning_path": ["E1 states 40% limit."],
                "evidence": [
                    {"id": "E1", "content": "DTI 40%", "source": "x", "reliability": 0.9}
                ],
                "conflicts": [],
                "missing_info": [],
                "policy_constraints": ["DTI <= 45%"],
            }
        )

    set_mock_responder(disagree_mock)
    c2 = load_loan_case("L2")
    decision, trace = run_decision_traced(
        c2["query"],
        c2["context"],
        domain="loan",
        variant="F",
        use_feedback=False,
        use_llm_rules=False,
    )
    assert decision.decision_label == "APPROVE"
    assert decision.llm_disagreement is not None
    assert decision.llm_disagreement["disagreed"] is True
    assert decision.llm_disagreement["llm_label"] == "REJECT"
    assert decision.llm_disagreement["code_label"] == "APPROVE"
    assert decision.confidence <= 0.60
    assert trace["llm_disagreed"] is True
    assert any(ev.computed_by == "code" for ev in decision.evidence)


def test_ui_decision_card_never_blank_across_states(tmp_path: Path, monkeypatch):
    """Verify idle, done, and error states of render_decision_card never render blank."""
    from streamlit.testing.v1 import AppTest
    import audit.audit as audit_mod

    monkeypatch.setattr(audit_mod, "DEFAULT_AUDIT_LOG_PATH", tmp_path / "ui_audit.jsonl")
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=60)
    at.run()
    assert not at.exception, f"Initial render failed: {at.exception}"
    tab_labels = [t.label for t in at.tabs]
    for expected in (
        "Guided Demo",
        "Decide",
        "Evidence",
        "Workspace",
        "About",
        "Documents",
        "Audit ledger",
        "Benchmarks",
    ):
        assert expected in tab_labels
    # Idle state must display the Ready / Live Decision Card content and L2 example button
    idle_md = "\n".join(m.value for m in at.markdown)
    assert "Ready for auditable evaluation" in idle_md
    assert "Live decision card" in idle_md
    assert any("L2 conflict case" in b.label for b in at.button)

    # Trigger mock live audit -> DONE state must display label, confidence, checks, and cost tile
    def mock_ok(system: str, user: str, use_json: bool) -> str:
        return json.dumps(
            {
                "decision": "Approve under v2 policy.",
                "decision_label": "APPROVE",
                "confidence": 0.85,
                "reasoning_path": ["E1 vs E2 conflict noted; v2 passes."],
                "evidence": [{"id": "E2", "content": "DTI 45%", "source": "v2", "reliability": 0.94}],
                "conflicts": [],
                "missing_info": [],
                "policy_constraints": ["DTI <= 45%"],
            }
        )

    set_mock_responder(mock_ok)
    load_l2_btns = [b for b in at.button if "L2 conflict case" in b.label]
    load_l2_btns[0].click().run(timeout=60)
    assert not at.exception
    done_md = "\n".join(m.value for m in at.markdown)
    assert "APPROVE" in done_md
    assert "Audit trace" in done_md
    assert "Checks passed" in done_md
    assert len(at.dataframe) >= 1

    # Verify error state renders friendly error card (no stack trace)
    def mock_err(system: str, user: str, use_json: bool) -> str:
        raise RuntimeError("Connection drop test")

    set_mock_responder(mock_err)
    run_btns = [b for b in at.button if "Run live audit" in b.label]
    run_btns[0].click().run(timeout=60)
    assert not at.exception
    err_md = "\n".join(m.value for m in at.markdown)
    assert "Audit run failed" in err_md
    assert "No decision was recorded" in err_md
