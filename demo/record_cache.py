"""Record real Ollama runs for loan cases L1-L5 into data/demo_cache/ for replay mode."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from audit.audit import build_audit_record
from engine.decision import run_decision_traced
from engine.graph_builder import build_graph
from engine.llm_client import get_llm_config, ping
from rules.loan_cases import LOAN_CASE_META, load_loan_case

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEMO_CACHE_DIR = PROJECT_ROOT / "data" / "demo_cache"


def load_cached_demo_case(
    case_id: str, cache_dir: Path = DEFAULT_DEMO_CACHE_DIR
) -> Optional[Dict[str, Any]]:
    """Load a recorded replay bundle for L1..L5, or None if not recorded yet."""
    path = cache_dir / f"{case_id.strip().upper()}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def record_demo_cache(
    case_ids: Optional[List[str]] = None,
    cache_dir: Path = DEFAULT_DEMO_CACHE_DIR,
) -> List[Path]:
    """Run L1-L5 against live Ollama (Variant F) and store replay bundles."""
    cfg = get_llm_config()
    if not ping():
        raise ConnectionError(
            f"Cannot reach Ollama at {cfg['base_url']}. Run `ollama serve` and check `ollama list`."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    targets = case_ids or list(LOAN_CASE_META.keys())
    written: List[Path] = []

    for cid in targets:
        case = load_loan_case(cid)
        print(f"Recording replay cache for {cid} ({case['title']})...", flush=True)
        decision_obj, trace = run_decision_traced(
            query=case["query"],
            context=case["context"],
            domain="loan",
            variant="F",
            use_feedback=False,
        )
        graph = build_graph(decision_obj)
        record = build_audit_record(case["query"], decision_obj, graph)
        payload = {
            "case_id": cid,
            "is_replay": True,
            "recorded_by_model": cfg["model"],
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "case": case,
            "decision": decision_obj.model_dump(),
            "audit_record": record,
            "trace": trace,
        }
        out_path = cache_dir / f"{cid}.json"
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"  Saved {out_path} | label={decision_obj.decision_label} "
            f"conf={decision_obj.confidence:.2f} conflicts={len(decision_obj.conflicts)}"
        )
        written.append(out_path)

    return written


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Record real Ollama runs for loan cases L1-L5 into data/demo_cache/."
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="Optional subset of case IDs (default: L1 L2 L3 L4 L5).",
    )
    args = parser.parse_args()
    try:
        record_demo_cache(case_ids=args.cases)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
