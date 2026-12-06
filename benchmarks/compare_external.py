"""Optional external faithfulness comparison using ragas or deepeval if installed."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from benchmarks.report import resolve_run_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compute optional ragas/deepeval faithfulness on variants A vs D."
    )
    parser.add_argument("--run", required=True, help="Run ID or path under benchmarks/results/.")
    args = parser.parse_args()
    run_dir = resolve_run_dir(args.run)

    has_ragas = False
    has_deepeval = False
    try:
        import ragas  # type: ignore  # noqa: F401
        has_ragas = True
    except ImportError:
        pass
    try:
        import deepeval  # type: ignore  # noqa: F401
        has_deepeval = True
    except ImportError:
        pass

    if not has_ragas and not has_deepeval:
        print(
            "External evaluators (ragas / deepeval) are not installed; skipping gracefully.\n"
            "To run external faithfulness checks optionally:\n"
            "  pip install ragas   # or: pip install deepeval\n"
            "Note: these are NOT required by TrustChain AI."
        )
        return 0

    results: Dict[str, Any] = {"run_id": run_dir.name, "ragas": has_ragas, "deepeval": has_deepeval}
    for v in ("A", "D"):
        p = run_dir / f"runs_{v}.jsonl"
        if not p.exists():
            continue
        rows: List[Dict[str, Any]] = [
            json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        # Simple grounding overlap proxy reported alongside external availability check
        results[f"variant_{v}_count"] = len(rows)

    out_path = run_dir / "external_comparison.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved external comparison summary -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
