"""CLI test runner across all 5 seeded scenarios in data/scenarios.json."""

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from audit.audit import append_audit_record, build_audit_record, get_audit_record
from engine.decision import run_decision
from engine.graph_builder import build_graph
from engine.llm_client import get_llm_config, ping

SCENARIOS_PATH = Path(__file__).resolve().parent / "data" / "scenarios.json"


def load_scenarios() -> List[Dict[str, Any]]:
    """Load seeded test scenarios from disk."""
    with SCENARIOS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    """Verify Ollama connectivity, run all 5 scenarios, and check acceptance assertions."""
    cfg = get_llm_config()
    if not ping():
        print(
            f"ERROR: Cannot reach Ollama at {cfg['base_url']}. "
            "Run `ollama serve` and verify `ollama list` before running tests.",
            file=sys.stderr,
        )
        return 1

    scenarios = load_scenarios()
    results: Dict[str, Dict[str, Any]] = {}

    print(f"Running TrustChain Phase 1 tests against model '{cfg['model']}'...\n")

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_audit_path = Path(tmp_dir) / "test_audit_log.jsonl"

        for scenario in scenarios:
            sid = scenario["id"]
            print(f"-> Running {sid}: {scenario['title']}...")
            decision = run_decision(
                scenario["query"],
                scenario["context"],
                domain=scenario.get("domain", "general"),
            )
            graph = build_graph(decision)

            if "DECISION" not in graph:
                print(f"ASSERTION FAILED: {sid} graph missing DECISION node.", file=sys.stderr)
                return 1

            record = build_audit_record(scenario["query"], decision, graph)
            append_audit_record(record, log_path=temp_audit_path)
            reloaded = get_audit_record(record["decision_id"], log_path=temp_audit_path)
            if reloaded is None:
                print(
                    f"ASSERTION FAILED: {sid} audit record not persisted to temp log.",
                    file=sys.stderr,
                )
                return 1

            results[sid] = {
                "decision": decision.decision,
                "confidence": decision.confidence,
                "evidence_count": len(decision.evidence),
                "conflict_count": len(decision.conflicts),
                "nodes": graph.number_of_nodes(),
                "edges": graph.number_of_edges(),
            }

    # Print summary table
    print("\n" + "=" * 96)
    print(
        f"{'ID':<4} | {'Confidence':<10} | {'Evidence':<8} | {'Conflicts':<9} | "
        f"{'Graph (N/E)':<11} | {'Decision'}"
    )
    print("-" * 96)
    for scenario in scenarios:
        sid = scenario["id"]
        r = results[sid]
        short_dec = r["decision"][:45] + ("..." if len(r["decision"]) > 45 else "")
        graph_str = f"{r['nodes']}/{r['edges']}"
        print(
            f"{sid:<4} | {r['confidence']:<10.4f} | {r['evidence_count']:<8} | "
            f"{r['conflict_count']:<9} | {graph_str:<11} | {short_dec}"
        )
    print("=" * 96 + "\n")

    # Core acceptance assertions
    s1 = results.get("S1")
    s2 = results.get("S2")
    if s1 is None or s2 is None:
        print("ASSERTION FAILED: Both S1 and S2 must be present.", file=sys.stderr)
        return 1

    if s2["conflict_count"] < 1:
        print(
            f"ASSERTION FAILED: Expected S2 conflict_count >= 1, got {s2['conflict_count']}.",
            file=sys.stderr,
        )
        return 1

    if not (s2["confidence"] < s1["confidence"]):
        print(
            f"ASSERTION FAILED: Expected S2 confidence ({s2['confidence']}) < "
            f"S1 confidence ({s1['confidence']}).",
            file=sys.stderr,
        )
        return 1

    print("ALL ASSERTIONS PASSED: S2 detected >= 1 conflict and S2 confidence < S1 confidence.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
