"""CLI demo of TrustChain AI's outcome feedback and confidence-learning loop."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from audit.audit import append_audit_record, build_audit_record, get_audit_record
from engine.decision import run_decision
from engine.graph_builder import build_graph
from engine.llm_client import get_llm_config, ping
from feedback.confidence_store import (
    DEFAULT_CONFIDENCE_DB_PATH,
    format_category,
    load_confidence_db,
    update_confidence,
)

SCENARIOS_PATH = Path(__file__).resolve().parent / "data" / "scenarios.json"


def load_scenarios() -> Dict[str, Dict[str, Any]]:
    """Load seeded scenarios keyed by scenario ID."""
    with SCENARIOS_PATH.open("r", encoding="utf-8") as fh:
        items: List[Dict[str, Any]] = json.load(fh)
    return {item["id"]: item for item in items}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Simulate outcome feedback rounds to demonstrate TrustChain confidence drift."
    )
    parser.add_argument(
        "--scenario",
        default="S2",
        help="Scenario ID from data/scenarios.json (default: S2).",
    )
    parser.add_argument(
        "--outcome",
        required=True,
        choices=["correct", "incorrect"],
        help="Simulated outcome to apply to the decision.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="Number of consecutive feedback rounds to apply (default: 1).",
    )
    return parser.parse_args()


def main() -> int:
    """Run a scenario, apply outcome feedback rounds, and show blended confidence drift."""
    args = parse_args()
    if args.rounds < 1:
        print("ERROR: --rounds must be >= 1.", file=sys.stderr)
        return 1

    cfg = get_llm_config()
    if not ping():
        print(
            f"ERROR: Cannot reach Ollama at {cfg['base_url']}. "
            "Run `ollama serve` and check `ollama list`.",
            file=sys.stderr,
        )
        return 1

    scenarios = load_scenarios()
    if args.scenario not in scenarios:
        print(
            f"ERROR: Unknown scenario '{args.scenario}'. Available: {list(scenarios.keys())}",
            file=sys.stderr,
        )
        return 1

    scenario = scenarios[args.scenario]
    outcome_bool = args.outcome == "correct"

    print(f"=== TrustChain Feedback Simulation ({args.scenario}: {scenario['title']}) ===")
    print(f"Query: {scenario['query']}\n")

    domain = scenario.get("domain", "general")
    # Initial decision run
    initial_decision = run_decision(scenario["query"], scenario["context"], domain=domain)
    category = format_category(initial_decision.domain, initial_decision.decision_label)
    print(f"Initial Decision   : [{initial_decision.decision_label}] {initial_decision.decision}")
    print(f"Decision Category  : '{category}'")
    print(f"Initial Confidence : {initial_decision.confidence:.4f}")
    print(f"Conflicts Detected : {len(initial_decision.conflicts)}\n")

    # Apply feedback rounds
    last_record: Dict[str, Any] = {}
    for round_idx in range(1, args.rounds + 1):
        graph = build_graph(initial_decision)
        record = build_audit_record(scenario["query"], initial_decision, graph)
        append_audit_record(record)

        update_confidence(record["decision_id"], outcome_bool)
        updated_record = get_audit_record(record["decision_id"]) or {}
        db = load_confidence_db()
        entry = db.get(category, {})

        print(f"--- Round {round_idx}/{args.rounds} (outcome={args.outcome}) ---")
        print(f"decision_id        : {record['decision_id']}")
        print(f"confidence_db.json : {json.dumps(entry)}")
        if not outcome_bool:
            print(f"error_attribution  : {updated_record.get('error_attribution')}")
        last_record = updated_record

    # Re-run the scenario to demonstrate blended confidence on future decisions
    print("\nRe-running the same scenario with updated confidence_db.json...")
    rerun_decision = run_decision(scenario["query"], scenario["context"], domain=domain)
    rerun_category = format_category(rerun_decision.domain, rerun_decision.decision_label)
    db_after = load_confidence_db()
    print(f"Re-run Decision    : [{rerun_decision.decision_label}] {rerun_decision.decision}")
    print(f"Re-run Category    : '{rerun_category}'")
    print(f"New Blended Conf.  : {rerun_decision.confidence:.4f}")
    print(
        f"Stored DB Path     : {DEFAULT_CONFIDENCE_DB_PATH} -> "
        f"{json.dumps(db_after.get(category, {}))}"
    )
    if not outcome_bool and last_record:
        print(f"Latest Attribution : {last_record.get('error_attribution')}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
