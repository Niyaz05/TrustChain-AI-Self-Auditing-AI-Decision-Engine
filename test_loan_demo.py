"""CLI test runner for L1-L5 loan demo cases against real local Ollama."""

import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

from audit.audit import append_audit_record, build_audit_record, get_audit_record
from engine.decision import run_decision_traced
from engine.graph_builder import build_graph
from engine.llm_client import get_llm_config, ping
from rules.loan_cases import load_loan_case


def main() -> int:
    cfg = get_llm_config()
    if not ping():
        print(
            f"ERROR: Cannot reach Ollama at {cfg['base_url']}. "
            "Run `ollama serve` and check `ollama list`.",
            file=sys.stderr,
        )
        return 1

    print(f"Running TrustChain Loan Demo tests (L1-L5, Variant F) against '{cfg['model']}'...\n", flush=True)
    results: Dict[str, Dict[str, Any]] = {}

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_log = Path(tmp_dir) / "loan_audit.jsonl"
        for cid in ("L1", "L2", "L3", "L4", "L5"):
            case = load_loan_case(cid)
            print(f"-> Running {cid}: {case['title']}...", flush=True)
            decision, _ = run_decision_traced(
                query=case["query"],
                context=case["context"],
                domain="loan",
                variant="F",
                use_feedback=False,
            )
            graph = build_graph(decision)
            if "DECISION" not in graph:
                print(f"ASSERTION FAILED: {cid} graph missing DECISION node.", file=sys.stderr)
                return 1
            rec = build_audit_record(case["query"], decision, graph)
            append_audit_record(rec, log_path=tmp_log)
            if get_audit_record(rec["decision_id"], log_path=tmp_log) is None:
                print(f"ASSERTION FAILED: {cid} audit record missing.", file=sys.stderr)
                return 1

            passed_cnt = sum(1 for c in decision.checks if c.get("passed"))
            results[cid] = {
                "label": decision.decision_label,
                "confidence": decision.confidence,
                "conflicts": len(decision.conflicts),
                "checks_passed": passed_cnt,
                "checks_total": len(decision.checks),
                "disagreement": bool(decision.llm_disagreement),
                "reasons": decision.applicant_reasons,
            }

    print("\n" + "=" * 88)
    print(f"{'Case':<5} | {'Label':<9} | {'Conf':<6} | {'Conflicts':<9} | {'Checks':<8} | {'LLM!=Code'}")
    print("-" * 88)
    for cid in ("L1", "L2", "L3", "L4", "L5"):
        r = results[cid]
        chk_s = f"{r['checks_passed']}/{r['checks_total']}"
        print(
            f"{cid:<5} | {r['label']:<9} | {r['confidence']:<6.4f} | "
            f"{r['conflicts']:<9} | {chk_s:<8} | {r['disagreement']}"
        )
    print("=" * 88 + "\n")

    assert_errors = []
    if results["L1"]["label"] != "APPROVE":
        assert_errors.append(f"L1 expected APPROVE, got {results['L1']['label']}")
    if results["L2"]["conflicts"] < 1:
        assert_errors.append(f"L2 expected >= 1 conflict, got {results['L2']['conflicts']}")
    if not (results["L2"]["confidence"] < results["L1"]["confidence"]):
        assert_errors.append(
            f"L2 confidence ({results['L2']['confidence']}) must be < L1 ({results['L1']['confidence']})"
        )
    if results["L3"]["label"] != "REJECT":
        assert_errors.append(f"L3 expected REJECT, got {results['L3']['label']}")
    if results["L4"]["label"] != "ESCALATE":
        assert_errors.append(f"L4 expected ESCALATE, got {results['L4']['label']}")
    if results["L5"]["label"] != "REJECT" or results["L5"]["conflicts"] < 1:
        assert_errors.append(
            f"L5 expected REJECT + >=1 discrepancy conflict, got {results['L5']}"
        )

    if assert_errors:
        for err in assert_errors:
            print(f"ASSERTION FAILED: {err}", file=sys.stderr)
        return 1

    print("ALL LOAN DEMO ASSERTIONS PASSED (L1-L5)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
