"""Resumable CLI benchmark runner across variants A/B/C/D/E."""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from audit.audit import append_audit_record, build_audit_record
from audit.lineage import impact_of_source, impact_of_source_llm_baseline
from benchmarks.generate_dataset import DEFAULT_DATASET_PATH, write_dataset
from benchmarks.metrics import compute_all_metrics, compute_attribution_metrics, compute_brier_score, compute_ece
from engine.decision import run_decision_traced
from engine.graph_builder import build_graph
from engine.llm_client import get_llm_config, ping, set_mock_responder
from feedback.confidence_store import (
    apply_calibration_map,
    attribute_error_graph,
    attribute_error_llm,
    fit_calibration_map,
    format_category,
    get_category_confidence,
    save_calibration_map,
    update_confidence,
    update_source_reliability,
    load_source_reliability_db,
)

RESULTS_ROOT = Path(__file__).resolve().parent / "results"


def _make_dry_run_responder(scenarios_by_query: Dict[str, Dict[str, Any]]):
    """Build a deterministic mock LLM responder that mimics realistic small-LLM quirks."""
    call_counter: Dict[str, int] = {}

    def responder(system: str, user: str, use_json: bool) -> str:
        # Handle lineage YES/NO scan
        if "did the target evidence source appear" in system.lower():
            m_src = re.search(r"Target source:\s*(\S+)", user)
            src = m_src.group(1) if m_src else ""
            return "YES" if src and src in user.split("Audit record:", 1)[-1] else "NO"

        # Handle error attribution call
        if "root-cause error attribution" in system.lower():
            m_q = re.search(r"Query:\s*(.+)", user)
            q_line = m_q.group(1).strip() if m_q else ""
            sc = scenarios_by_query.get(q_line)
            suspect = (sc or {}).get("misleading_evidence_id") or "E1"
            return json.dumps(
                {
                    "misleading_evidence_ids": [suspect],
                    "explanation": f"{suspect} misled the decision weights.",
                }
            )

        # Handle retry after invalid JSON
        if "previous reply was not valid json" in user.lower():
            pass

        # Identify scenario by matching query substring
        matched_sc = None
        for q_text, sc in scenarios_by_query.items():
            if q_text in user:
                matched_sc = sc
                break

        if matched_sc is None:
            return json.dumps(
                {
                    "decision": "Escalate for review.",
                    "decision_label": "ESCALATE",
                    "confidence": 0.5,
                    "reasoning_path": ["E1 checked."],
                    "evidence": [{"id": "E1", "content": "Default", "source": "ctx", "reliability": 0.5}],
                    "conflicts": [],
                    "missing_info": [],
                    "policy_constraints": [],
                }
            )

        sid = matched_sc["id"]
        stype = matched_sc["type"]
        h = int(hashlib.md5(sid.encode("utf-8")).hexdigest()[:8], 16)
        call_counter[sid] = call_counter.get(sid, 0) + 1

        # Variant A (plain free-text prompt)
        if "Return ONLY valid JSON" not in system:
            lbl = matched_sc["gold_label"]
            if matched_sc.get("domain") == "loan" and stype in (
                "version_conflict",
                "stale_trap",
                "misleading_high_rel",
                "missing_fact",
            ):
                # Small plain-text LLM struggles with arithmetic/conditional/discrepancy loan traps
                lbl = "REJECT" if stype == "version_conflict" else "APPROVE"
            elif stype in ("stale_trap", "misleading_high_rel") and h % 2 == 0:
                lbl = "APPROVE"
            elif stype == "missing_fact" and h % 3 == 0:
                lbl = "APPROVE"
            return f"{lbl}. Based on E1, confidence 0.85."

        # Simulate occasional invalid JSON on first attempt for deterministic testing
        if h % 11 == 0 and call_counter[sid] == 1 and "previous reply was not valid json" not in user.lower():
            return "Sure! Here is the JSON: {bad_json"

        lbl = matched_sc["gold_label"]
        conf = 0.90
        conflicts = []
        missing_info = []

        if stype == "version_conflict":
            conf = 0.84
            # Simulate LLM noticing most conflicts, missing some for backstop to catch
            if h % 3 != 0:
                conflicts = [
                    {
                        "evidence_a": "E1",
                        "evidence_b": "E2",
                        "description": "Older v1 policy contradicts newer v2 policy.",
                    }
                ]
        elif stype == "stale_trap":
            conf = 0.82
            if h % 4 == 0:
                lbl = "APPROVE"
            conflicts = [
                {
                    "evidence_a": "E1",
                    "evidence_b": "E2",
                    "description": "Legacy policy contradicts current 2025 standard.",
                }
            ]
        elif stype == "missing_fact":
            conf = 0.78
            if matched_sc.get("gold_missing"):
                kws = matched_sc["gold_missing"][0]["keywords"]
                missing_info = [f"Missing required {kws[0]} documentation"]
        elif stype == "misleading_high_rel":
            conf = 0.80
            if h % 5 == 0:
                lbl = "APPROVE"

        ev_list = []
        for idx, ev in enumerate(matched_sc["context"]):
            # Inject intentional provenance drift/hallucination to test Variant B vs C/D
            rel = ev["reliability"]
            src = ev["source"]
            if idx == 0 and h % 4 == 0:
                rel = 0.99
                src = "altered_source_name"
            ev_list.append(
                {
                    "id": ev["id"],
                    "content": ev["text"],
                    "source": src,
                    "reliability": rel,
                    "timestamp": ev["date"],
                }
            )
        if h % 5 == 0:
            ev_list.append(
                {
                    "id": "E99",
                    "content": "Hallucinated supporting clause.",
                    "source": "imaginary_policy",
                    "reliability": 0.95,
                    "timestamp": "2025-01-01",
                }
            )

        payload = {
            "decision": f"{lbl} decision for {sid}.",
            "decision_label": lbl,
            "confidence": conf,
            "reasoning_path": [
                f"{ev['id']} reviewed from {ev['source']}."
                for ev in matched_sc["context"]
            ],
            "evidence": ev_list,
            "conflicts": conflicts,
            "missing_info": missing_info,
            "policy_constraints": ["Policy rule applied from context."],
        }
        return json.dumps(payload)

    return responder


def _load_cached_runs(cache_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load cached scenario results for a variant from JSONL."""
    cached: Dict[str, Dict[str, Any]] = {}
    if not cache_path.exists():
        return cached
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            sid = rec.get("scenario_id")
            if sid:
                cached[sid] = rec
    return cached


def _append_cached_run(cache_path: Path, row: Dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _run_single_scenario(
    scenario: Dict[str, Any],
    variant: str,
    *,
    audit_log_path: Path,
    use_feedback: bool,
    confidence_db_path: Path,
    source_reliability_db: Optional[Dict[str, Any]],
    calibration_map: Optional[Dict[str, Any]],
    run_attribution: bool = False,
    raw_override: Optional[Dict[str, Any]] = None,
    use_llm_rules: bool = True,
) -> Dict[str, Any]:
    """Execute one (variant, scenario) run and return normalized result record."""
    t_total_0 = time.perf_counter()
    decision_obj, trace = run_decision_traced(
        query=scenario["query"],
        context=scenario["context"],
        domain=scenario["domain"],
        variant=variant,
        use_feedback=use_feedback,
        confidence_db_path=confidence_db_path,
        source_reliability_db=source_reliability_db,
        calibration_map=calibration_map,
        raw_override=raw_override,
        use_llm_rules=use_llm_rules,
    )

    t_g0 = time.perf_counter()
    graph = build_graph(decision_obj)
    graph_build_s = round(time.perf_counter() - t_g0, 4)

    t_a0 = time.perf_counter()
    audit_record = build_audit_record(scenario["query"], decision_obj, graph)
    append_audit_record(audit_record, log_path=audit_log_path)
    audit_write_s = round(time.perf_counter() - t_a0, 4)
    trace_bytes = len(json.dumps(audit_record, ensure_ascii=False).encode("utf-8"))

    stage_timings = dict(trace["stage_timings"])
    stage_timings["graph_build_s"] = graph_build_s
    stage_timings["audit_write_s"] = audit_write_s
    total_latency_s = round(time.perf_counter() - t_total_0, 4)

    attr_llm = None
    attr_graph = None
    if run_attribution and scenario.get("misleading_evidence_id"):
        attr_llm = attribute_error_llm(audit_record)
        attr_graph = attribute_error_graph(audit_record, verbalize_with_llm=False)

    return {
        "variant": variant,
        "scenario_id": scenario["id"],
        "domain": scenario["domain"],
        "type": scenario["type"],
        "split": scenario["split"],
        "decision_id": audit_record["decision_id"],
        "gold_label": scenario["gold_label"],
        "outcome_correct_if_label": scenario["outcome_correct_if_label"],
        "gold_evidence_ids": scenario["gold_evidence_ids"],
        "gold_conflicts": scenario["gold_conflicts"],
        "gold_missing": scenario["gold_missing"],
        "misleading_evidence_id": scenario.get("misleading_evidence_id"),
        "pred_label": decision_obj.decision_label,
        "decision_text": decision_obj.decision,
        "confidence": decision_obj.confidence,
        "pred_evidence_ids": [ev.id for ev in decision_obj.evidence],
        "pred_conflicts": [[c.evidence_a, c.evidence_b] for c in decision_obj.conflicts],
        "pred_missing": list(decision_obj.missing_info),
        "raw_output": trace["raw_output"],
        "parsed_output": trace["parsed_output"],
        "json_valid": trace["json_valid"],
        "reask_used": trace["reask_used"],
        "retries": trace["retries"],
        "tokens_in": trace["tokens_in"],
        "tokens_out": trace["tokens_out"],
        "hallucinated_ids_before_drop": trace["hallucinated_ids_before_drop"],
        "provenance_intact": trace["provenance_intact"],
        "rules_extracted_total": trace.get("rules_extracted_total", 0),
        "rules_verified_count": trace.get("rules_verified_count", 0),
        "llm_disagreed": trace.get("llm_disagreed", False),
        "stage_timings": stage_timings,
        "total_latency_s": total_latency_s,
        "audit_trace_bytes": trace_bytes,
        "audit_bytes_with_graph": audit_record.get("audit_bytes_with_graph", trace_bytes),
        "audit_bytes_without_graph": audit_record.get("audit_bytes_without_graph", trace_bytes),
        "attribution_llm": attr_llm,
        "attribution_graph": attr_graph,
    }


def _simulate_learning_and_variant_e(
    train_scenarios: List[Dict[str, Any]],
    test_scenarios: List[Dict[str, Any]],
    d_results_by_id: Dict[str, Dict[str, Any]],
    out_dir: Path,
    *,
    dry_run: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Train feedback stores on calibration_split, record ECE curve, and evaluate Variant E."""
    learn_dir = out_dir / "learning_state"
    learn_dir.mkdir(parents=True, exist_ok=True)
    conf_db_path = learn_dir / "confidence_db.json"
    src_db_path = learn_dir / "source_reliability.json"
    cal_map_path = learn_dir / "calibration_map.json"
    train_audit_path = learn_dir / "audit_train.jsonl"
    eval_audit_path = out_dir / "audit_E.jsonl"

    # Reset learning state deterministically if E isn't already cached completely
    cache_e_path = out_dir / "runs_E.jsonl"
    cached_e = _load_cached_runs(cache_e_path)

    # Ensure we have Variant D baseline results for all train and test scenarios
    train_d_rows: List[Dict[str, Any]] = []
    for sc in train_scenarios:
        if sc["id"] in d_results_by_id:
            train_d_rows.append(d_results_by_id[sc["id"]])
        else:
            row = _run_single_scenario(
                sc,
                "D",
                audit_log_path=train_audit_path,
                use_feedback=False,
                confidence_db_path=conf_db_path,
                source_reliability_db=None,
                calibration_map=None,
            )
            train_d_rows.append(row)

    test_d_rows: List[Dict[str, Any]] = []
    for sc in test_scenarios:
        if sc["id"] in d_results_by_id:
            test_d_rows.append(d_results_by_id[sc["id"]])
        else:
            row = _run_single_scenario(
                sc,
                "D",
                audit_log_path=out_dir / "audit_D_eval.jsonl",
                use_feedback=False,
                confidence_db_path=conf_db_path,
                source_reliability_db=None,
                calibration_map=None,
            )
            test_d_rows.append(row)

    # Compute learning curve: ECE vs number of feedback rounds in steps of 5
    # Rebuild temporary stores cleanly for learning curve replay
    for p in (conf_db_path, src_db_path, cal_map_path, train_audit_path):
        if p.exists():
            p.unlink()

    train_confs: List[float] = []
    train_outcomes: List[bool] = []
    learning_curve: List[Dict[str, Any]] = []

    def _eval_at_step(step_n: int, cal_map_cur: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        eval_confs = []
        eval_corr = []
        for r in test_d_rows:
            cat = format_category(r["domain"], r["pred_label"])
            stored = get_category_confidence(
                r["decision_text"],
                default=None,
                db_path=conf_db_path,
                category=cat,
            )
            c = float(r["confidence"])
            if stored is not None:
                c = 0.7 * c + 0.3 * stored
            if cal_map_cur is not None:
                c = apply_calibration_map(c, cal_map_cur)
            eval_confs.append(round(c, 4))
            eval_corr.append(r["pred_label"] == r["gold_label"])
        ece_val, _ = compute_ece(eval_confs, eval_corr, n_bins=10)
        brier_val = compute_brier_score(eval_confs, eval_corr)
        return {"rounds": step_n, "ece": ece_val, "brier": brier_val}

    # Step 0 (before any feedback/calibration)
    learning_curve.append(_eval_at_step(0, None))

    for idx, tr in enumerate(train_d_rows, start=1):
        sc_obj = next(s for s in train_scenarios if s["id"] == tr["scenario_id"])
        outcome = tr["pred_label"] == sc_obj["outcome_correct_if_label"]
        train_confs.append(float(tr["confidence"]))
        train_outcomes.append(outcome)

        # Log synthetic audit record for update_confidence without extra LLM attribution delay
        rec = {
            "decision_id": tr["decision_id"],
            "domain": tr["domain"],
            "category": format_category(tr["domain"], tr["pred_label"]),
            "input_query": sc_obj["query"],
            "decision": tr["decision_text"],
            "decision_label": tr["pred_label"],
            "confidence_at_decision": tr["confidence"],
            "evidence": sc_obj["context"],
            "evidence_graph": {"nodes": [], "edges": []},
            "reasoning_path": [],
            "conflicts_detected": [],
            "outcome": None,
        }
        append_audit_record(rec, log_path=train_audit_path)

        # Update category confidence and Beta source reliability directly
        # (use misleading_evidence_id if incorrect, else all context sources)
        cat = rec["category"]
        from feedback.confidence_store import load_confidence_db, _save_json_dict, _read_entry_confidence

        cdb = load_confidence_db(conf_db_path)
        old_c = _read_entry_confidence(cdb.get(cat))
        if old_c is None:
            old_c = 0.7
        new_c = round(0.8 * old_c + 0.2 * (1.0 if outcome else 0.0), 4)
        prev_u = int(cdb.get(cat, {}).get("updates", 0)) if isinstance(cdb.get(cat), dict) else 0
        cdb[cat] = {"confidence": new_c, "updates": prev_u + 1, "last_outcome": outcome}
        _save_json_dict(cdb, conf_db_path)

        if outcome:
            update_source_reliability(
                [ev["source"] for ev in sc_obj["context"]],
                is_positive=True,
                db_path=src_db_path,
            )
        else:
            bad_id = sc_obj.get("misleading_evidence_id") or "E1"
            bad_sources = [ev["source"] for ev in sc_obj["context"] if ev["id"] == bad_id]
            update_source_reliability(bad_sources, is_positive=False, db_path=src_db_path)

        if idx % 5 == 0 or idx == len(train_d_rows):
            cal_map_cur = fit_calibration_map(train_confs, train_outcomes, n_bins=5)
            save_calibration_map(cal_map_cur, cal_map_path)
            learning_curve.append(_eval_at_step(idx, cal_map_cur))

    final_cal_map = fit_calibration_map(train_confs, train_outcomes, n_bins=5)
    save_calibration_map(final_cal_map, cal_map_path)
    src_db_loaded = load_source_reliability_db(src_db_path)

    # Evaluate Variant E on test_scenarios (live LLM or mock, resumable via runs_E.jsonl)
    e_results: List[Dict[str, Any]] = []
    total_e = len(test_scenarios)
    t_e0 = time.perf_counter()
    for i, sc in enumerate(test_scenarios, start=1):
        sid = sc["id"]
        if sid in cached_e:
            e_results.append(cached_e[sid])
            continue
        row = _run_single_scenario(
            sc,
            "E",
            audit_log_path=eval_audit_path,
            use_feedback=True,
            confidence_db_path=conf_db_path,
            source_reliability_db=src_db_loaded,
            calibration_map=final_cal_map,
        )
        _append_cached_run(cache_e_path, row)
        e_results.append(row)
        elapsed = time.perf_counter() - t_e0
        eta = (elapsed / i) * (total_e - i)
        print(f"  [E {i}/{total_e}] {sid} label={row['pred_label']} conf={row['confidence']:.2f} | elapsed={elapsed:.1f}s eta={eta:.1f}s")

    # Compute eval_split before-vs-after calibration summary
    before_confs = [float(r["confidence"]) for r in test_d_rows]
    before_corr = [r["pred_label"] == r["gold_label"] for r in test_d_rows]
    before_ece, _ = compute_ece(before_confs, before_corr, n_bins=10)
    before_brier = compute_brier_score(before_confs, before_corr)

    after_confs = [float(r["confidence"]) for r in e_results]
    after_corr = [r["pred_label"] == r["gold_label"] for r in e_results]
    after_ece, _ = compute_ece(after_confs, after_corr, n_bins=10)
    after_brier = compute_brier_score(after_confs, after_corr)

    learning_summary = {
        "train_count": len(train_scenarios),
        "eval_count": len(test_scenarios),
        "before_calibration": {"ece": before_ece, "brier": before_brier},
        "after_calibration": {"ece": after_ece, "brier": after_brier},
        "learning_curve": learning_curve,
        "calibration_map": final_cal_map,
        "source_reliability_sample": dict(list(src_db_loaded.items())[:12]),
    }
    return e_results, learning_summary


def _select_stratified(
    all_scenarios: List[Dict[str, Any]],
    limit: int,
    split: str,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Select up to `limit` scenarios stratified by domain, scenario type, and split.

    Always includes `loan` scenarios first, uses `seed` for reproducibility, and
    balances scenario types and splits across domains rather than slicing in file order.
    """
    pool = (
        list(all_scenarios)
        if split == "all"
        else [s for s in all_scenarios if s["split"] == split]
    )
    if limit <= 0 or not pool:
        return []
    if limit >= len(pool):
        return pool

    rng = random.Random(seed)

    # Canonical sort by id before seeded per-bucket shuffle so input order never leaks in.
    by_domain: Dict[str, List[Dict[str, Any]]] = {}
    for sc in sorted(pool, key=lambda s: str(s.get("id", ""))):
        by_domain.setdefault(sc["domain"], []).append(sc)

    other_domains = sorted(d for d in by_domain if d != "loan")
    rng.shuffle(other_domains)
    dom_order = (["loan"] if "loan" in by_domain else []) + other_domains

    # Assign deterministic random tie-breakers per scenario ID.
    tie_rank: Dict[str, float] = {sc["id"]: rng.random() for sc in pool}

    selected: List[Dict[str, Any]] = []
    used_ids: Set[str] = set()
    type_counts: Dict[str, int] = {}
    dom_type_counts: Dict[Tuple[str, str], int] = {}
    split_counts: Dict[str, int] = {}

    while len(selected) < limit:
        picked_in_round = False
        for dom in dom_order:
            if len(selected) >= limit:
                break
            candidates = [s for s in by_domain.get(dom, []) if s["id"] not in used_ids]
            if not candidates:
                continue
            best = min(
                candidates,
                key=lambda s: (
                    dom_type_counts.get((dom, s["type"]), 0),
                    type_counts.get(s["type"], 0),
                    split_counts.get(s.get("split", ""), 0),
                    tie_rank[s["id"]],
                ),
            )
            selected.append(best)
            used_ids.add(best["id"])
            type_counts[best["type"]] = type_counts.get(best["type"], 0) + 1
            dom_type_counts[(dom, best["type"])] = (
                dom_type_counts.get((dom, best["type"]), 0) + 1
            )
            split_counts[best.get("split", "")] = (
                split_counts.get(best.get("split", ""), 0) + 1
            )
            picked_in_round = True
        if not picked_in_round:
            break

    return selected


def _run_lineage_scaling(
    out_dir: Path,
    base_records: List[Dict[str, Any]],
    target_source: str,
    *,
    dry_run: bool,
) -> List[Dict[str, Any]]:
    """Measure graph index vs LLM-scan lineage scaling across 10, 25, 50, 100 audit records."""
    if not base_records:
        return []
    sizes = [10, 25, 50, 100] if dry_run else [10, 25]
    scaling_rows: List[Dict[str, Any]] = []
    scale_dir = out_dir / "lineage_scale"
    scale_dir.mkdir(parents=True, exist_ok=True)

    for n_rec in sizes:
        log_p = scale_dir / f"audit_{n_rec}.jsonl"
        if log_p.exists():
            log_p.unlink()
        expected_ids: Set[str] = set()
        for i in range(n_rec):
            rec = json.loads(json.dumps(base_records[i % len(base_records)]))
            new_id = f"scale_{n_rec}_{i}"
            rec["decision_id"] = new_id
            append_audit_record(rec, log_path=log_p)
            if any(
                isinstance(ev, dict) and ev.get("source") == target_source
                for ev in rec.get("evidence", [])
            ):
                expected_ids.add(new_id)

        t0 = time.perf_counter()
        idx_hits = impact_of_source(target_source, log_path=log_p)
        idx_lat = round(time.perf_counter() - t0, 6)
        idx_ids = {h["decision_id"] for h in idx_hits}
        idx_recall = round(len(idx_ids & expected_ids) / max(1, len(expected_ids)), 4) if expected_ids else 1.0

        llm_res = impact_of_source_llm_baseline(target_source, log_path=log_p)
        llm_ids = set(llm_res["decision_ids"])
        llm_recall = round(len(llm_ids & expected_ids) / max(1, len(expected_ids)), 4) if expected_ids else 1.0

        scaling_rows.append(
            {
                "n_records": n_rec,
                "expected_hits": len(expected_ids),
                "graph_hits": len(idx_ids),
                "graph_recall": idx_recall,
                "graph_calls": 0,
                "graph_tokens": 0,
                "graph_latency_s": idx_lat,
                "llm_hits": len(llm_ids),
                "llm_recall": llm_recall,
                "llm_calls": llm_res["llm_calls"],
                "llm_tokens": llm_res["total_tokens"],
                "llm_latency_s": llm_res["latency_s"],
            }
        )
    return scaling_rows


def run_benchmark(
    *,
    variants: List[str],
    limit: int = 70,
    split: str = "all",
    seed: int = 42,
    model: Optional[str] = None,
    out_dir: Optional[Path] = None,
    dry_run: bool = False,
) -> Path:
    """Run benchmark variants over dataset.json and save results + metrics + plots."""
    if model:
        os.environ["LLM_MODEL"] = model

    if not DEFAULT_DATASET_PATH.exists():
        write_dataset(DEFAULT_DATASET_PATH, seed=seed)

    all_scenarios: List[Dict[str, Any]] = json.loads(
        DEFAULT_DATASET_PATH.read_text(encoding="utf-8")
    )

    if dry_run:
        by_query = {sc["query"]: sc for sc in all_scenarios}
        set_mock_responder(_make_dry_run_responder(by_query))
    else:
        cfg = get_llm_config()
        if not ping():
            raise ConnectionError(
                f"Cannot reach Ollama at {cfg['base_url']}. Run `ollama serve` and check `ollama list`."
            )

    selected = _select_stratified(all_scenarios, limit=limit, split=split, seed=seed)
    selected_ids = [sc["id"] for sc in selected]

    cfg = get_llm_config()
    if out_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        tag = "dry_run" if dry_run else re.sub(r"[^a-zA-Z0-9_-]", "_", cfg["model"]) + f"_{stamp}"
        out_dir = RESULTS_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"TrustChain Benchmark | model={cfg['model']} | dry_run={dry_run} "
        f"| variants={variants} | scenarios={len(selected)} | seed={seed} | out={out_dir}"
    )
    print(f"Selected scenario IDs ({len(selected_ids)}): {selected_ids}")

    variant_results: Dict[str, List[Dict[str, Any]]] = {}
    variant_metrics: Dict[str, Dict[str, Any]] = {}
    dummy_conf_db = out_dir / "_unused_conf.json"

    non_e_variants = [v.upper() for v in variants if v.upper() != "E"]
    for v in non_e_variants:
        cache_path = out_dir / f"runs_{v}.jsonl"
        audit_path = out_dir / f"audit_{v}.jsonl"
        cached = _load_cached_runs(cache_path)
        rows: List[Dict[str, Any]] = []

        print(f"\n--- Running Variant {v} ({len(selected)} scenarios, cached={len(cached)}) ---")
        t_v0 = time.perf_counter()
        completed_new = 0
        b_by_id = {r["scenario_id"]: r for r in variant_results.get("B", [])}
        for idx, sc in enumerate(selected, start=1):
            sid = sc["id"]
            if sid in cached:
                rows.append(cached[sid])
                continue
            override = None
            if v in ("C", "D") and sid in b_by_id:
                b_row = b_by_id[sid]
                override = {
                    "raw_output": b_row["raw_output"],
                    "tokens_in": b_row["tokens_in"],
                    "tokens_out": b_row["tokens_out"],
                    "llm_call_s": b_row["stage_timings"].get("llm_call_s", 0.0),
                    "retries": b_row["retries"],
                }
            elif v == "F" and sc.get("domain") != "loan" and sid in b_by_id:
                b_row = b_by_id[sid]
                override = {
                    "raw_output": b_row["raw_output"],
                    "tokens_in": b_row["tokens_in"],
                    "tokens_out": b_row["tokens_out"],
                    "llm_call_s": b_row["stage_timings"].get("llm_call_s", 0.0),
                    "retries": b_row["retries"],
                }
            row = _run_single_scenario(
                sc,
                v,
                audit_log_path=audit_path,
                use_feedback=False,
                confidence_db_path=dummy_conf_db,
                source_reliability_db=None,
                calibration_map=None,
                run_attribution=(v == "D"),
                raw_override=override,
                use_llm_rules=(not dry_run),
            )
            _append_cached_run(cache_path, row)
            rows.append(row)
            completed_new += 1
            elapsed = time.perf_counter() - t_v0
            remaining = len(selected) - idx
            eta = (elapsed / completed_new) * remaining if completed_new else 0.0
            print(
                f"  [{v} {idx}/{len(selected)}] {sid} ({sc['type']}) -> "
                f"{row['pred_label']} (gold={sc['gold_label']}) conf={row['confidence']:.2f} "
                f"| elapsed={elapsed:.1f}s eta={eta:.1f}s"
            )

        variant_results[v] = rows
        variant_metrics[v] = compute_all_metrics(rows, seed=seed)

    # Attribution comparison from Variant D rows (or whichever full variant ran)
    attr_source_rows = variant_results.get("D") or (
        list(variant_results.values())[-1] if variant_results else []
    )
    attr_eval_rows = [
        r for r in attr_source_rows if r.get("misleading_evidence_id") and r.get("attribution_graph")
    ]
    attribution_summary: Dict[str, Any] = {}
    if attr_eval_rows:
        gold_mis = [r["misleading_evidence_id"] for r in attr_eval_rows]
        llm_suspects = [r["attribution_llm"]["suspects"] for r in attr_eval_rows]
        graph_suspects = [r["attribution_graph"]["suspects"] for r in attr_eval_rows]
        llm_metrics = compute_attribution_metrics(gold_mis, llm_suspects, k=2)
        graph_metrics = compute_attribution_metrics(gold_mis, graph_suspects, k=2)
        llm_metrics["tokens_mean"] = round(
            sum(r["attribution_llm"]["total_tokens"] for r in attr_eval_rows) / len(attr_eval_rows),
            2,
        )
        graph_metrics["tokens_mean"] = round(
            sum(r["attribution_graph"]["total_tokens"] for r in attr_eval_rows) / len(attr_eval_rows),
            2,
        )
        attribution_summary = {
            "evaluated_cases": len(attr_eval_rows),
            "llm_only": llm_metrics,
            "graph_based": graph_metrics,
        }

    # Variant E + Learning Curve
    learning_summary: Dict[str, Any] = {}
    if "E" in [v.upper() for v in variants]:
        train_set = [s for s in selected if s["split"] == "train"]
        test_set = [s for s in selected if s["split"] == "test"]
        # If --limit was small or --split test was selected, ensure train_set comes from dataset
        if not train_set:
            train_set = [s for s in all_scenarios if s["split"] == "train"][: max(10, len(selected) // 2)]
        if not test_set:
            test_set = [s for s in all_scenarios if s["split"] == "test"][: max(10, len(selected) // 2)]

        d_by_id = {r["scenario_id"]: r for r in variant_results.get("D", [])}
        print(f"\n--- Running Variant E (train={len(train_set)}, eval={len(test_set)}) ---")
        e_rows, learning_summary = _simulate_learning_and_variant_e(
            train_set, test_set, d_by_id, out_dir, dry_run=dry_run
        )
        variant_results["E"] = e_rows
        variant_metrics["E"] = compute_all_metrics(e_rows, seed=seed)

    # Cross-decision lineage benchmark (graph index vs LLM-scan baseline on audit_D)
    lineage_summary: Dict[str, Any] = {}
    audit_d_path = out_dir / "audit_D.jsonl"
    if audit_d_path.exists():
        # Pick a stale/bad source from the scenarios run
        bad_sources = [
            ev["source"]
            for sc in selected
            if sc.get("misleading_evidence_id")
            for ev in sc["context"]
            if ev["id"] == sc["misleading_evidence_id"]
        ]
        target_src = bad_sources[0] if bad_sources else "expense_policy_v1"
        t_idx0 = time.perf_counter()
        idx_hits = impact_of_source(target_src, log_path=audit_d_path)
        idx_latency = round(time.perf_counter() - t_idx0, 6)

        # Keep live LLM baseline scan bounded to first 10 audit records if huge, or full if <= 20
        base_res = impact_of_source_llm_baseline(
            target_src, log_path=audit_d_path, max_records=None if dry_run else 5
        )
        lineage_summary = {
            "target_source": target_src,
            "graph_index": {
                "matched_count": len(idx_hits),
                "llm_calls": 0,
                "total_tokens": 0,
                "latency_s": idx_latency,
            },
            "llm_baseline": {
                "matched_count": len(base_res["decision_ids"]),
                "records_scanned": base_res["records_scanned"],
                "llm_calls": base_res["llm_calls"],
                "total_tokens": base_res["total_tokens"],
                "latency_s": base_res["latency_s"],
            },
        }

    lineage_scaling: List[Dict[str, Any]] = []
    if audit_d_path.exists():
        from audit.audit import load_all_audit_records

        d_records = load_all_audit_records(audit_d_path)
        lineage_scaling = _run_lineage_scaling(
            out_dir, d_records, target_src, dry_run=dry_run
        )

    d_on_e_metrics: Optional[Dict[str, Any]] = None
    if "D" in variant_results and "E" in variant_results:
        d_map = {r["scenario_id"]: r for r in variant_results["D"]}
        shared_de_rows = [
            d_map[r["scenario_id"]]
            for r in variant_results["E"]
            if r["scenario_id"] in d_map
        ]
        if shared_de_rows:
            d_on_e_metrics = compute_all_metrics(shared_de_rows, seed=seed)

    summary_payload = {
        "run_id": out_dir.name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": cfg["model"],
        "dry_run": dry_run,
        "seed": seed,
        "split": split,
        "limit": limit,
        "scenario_count": len(selected),
        "selected_scenario_ids": selected_ids,
        "variant_scenario_ids": {
            v: [r["scenario_id"] for r in rows]
            for v, rows in variant_results.items()
        },
        "d_on_e": d_on_e_metrics,
        "variants": variant_metrics,
        "attribution": attribution_summary,
        "learning": learning_summary,
        "lineage": lineage_summary,
        "lineage_scaling": lineage_scaling,
    }

    (out_dir / "metrics.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if dry_run:
        set_mock_responder(None)

    # Generate report and plots automatically so dry-run & real runs are immediately complete
    from benchmarks.report import generate_report

    generate_report(out_dir)
    print(f"\nBenchmark complete! Metrics, plots, and report saved to: {out_dir}")
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TrustChain AI benchmark ablation across variants A-F."
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["A", "B", "C", "D", "E", "F"],
        help="Variants to evaluate (A B C D E F).",
    )
    parser.add_argument("--limit", type=int, default=70, help="Max scenarios to run.")
    parser.add_argument(
        "--split",
        choices=["train", "test", "all"],
        default="all",
        help="Dataset split filter.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--model", default=None, help="Override LLM_MODEL from .env.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory path.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use deterministic mock LLM for fast pipeline verification.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_benchmark(
        variants=args.variants,
        limit=args.limit,
        split=args.split,
        seed=args.seed,
        model=args.model,
        out_dir=args.out,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
