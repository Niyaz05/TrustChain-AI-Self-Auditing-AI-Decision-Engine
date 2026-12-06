"""Pure-Python / NumPy benchmark evaluation metrics and bootstrap confidence intervals."""

import os
import resource
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

LABELS = ["APPROVE", "REJECT", "ESCALATE"]


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def compute_classification_metrics(
    y_true: Sequence[str], y_pred: Sequence[str]
) -> Dict[str, Any]:
    """Compute accuracy, macro-F1, and 3x3 confusion matrix over APPROVE/REJECT/ESCALATE."""
    n = len(y_true)
    if n == 0:
        return {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "per_label_f1": {lbl: 0.0 for lbl in LABELS},
            "confusion_matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
            "labels": LABELS,
        }

    idx_map = {lbl: i for i, lbl in enumerate(LABELS)}
    cm = [[0, 0, 0] for _ in range(3)]
    correct = 0

    for t, p in zip(y_true, y_pred):
        t_u = str(t).upper()
        p_u = str(p).upper()
        if t_u == p_u:
            correct += 1
        if t_u in idx_map and p_u in idx_map:
            cm[idx_map[t_u]][idx_map[p_u]] += 1

    per_label_f1: Dict[str, float] = {}
    present_f1s: List[float] = []
    for i, lbl in enumerate(LABELS):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(3) if r != i)
        fn = sum(cm[i][c] for c in range(3) if c != i)
        support = sum(cm[i])
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * prec * rec, prec + rec)
        per_label_f1[lbl] = round(f1, 4)
        if support > 0 or (tp + fp) > 0:
            present_f1s.append(f1)

    macro_f1 = sum(present_f1s) / len(present_f1s) if present_f1s else 0.0
    return {
        "accuracy": round(correct / n, 4),
        "macro_f1": round(macro_f1, 4),
        "per_label_f1": per_label_f1,
        "confusion_matrix": cm,
        "labels": LABELS,
    }


def compute_evidence_metrics(
    gold_lists: Sequence[Sequence[str]],
    pred_lists: Sequence[Sequence[str]],
) -> Dict[str, float]:
    """Compute macro-averaged evidence citation precision, recall, and F1."""
    precs: List[float] = []
    recs: List[float] = []
    f1s: List[float] = []
    for gold, pred in zip(gold_lists, pred_lists):
        g_set = {str(x).strip() for x in gold if str(x).strip()}
        p_set = {str(x).strip() for x in pred if str(x).strip()}
        tp = len(g_set & p_set)
        if not g_set and not p_set:
            p, r, f1 = 1.0, 1.0, 1.0
        else:
            p = _safe_div(tp, len(p_set))
            r = _safe_div(tp, len(g_set))
            f1 = _safe_div(2 * p * r, p + r)
        precs.append(p)
        recs.append(r)
        f1s.append(f1)
    n = len(gold_lists) or 1
    return {
        "evidence_precision": round(sum(precs) / n, 4),
        "evidence_recall": round(sum(recs) / n, 4),
        "evidence_f1": round(sum(f1s) / n, 4),
    }


def compute_conflict_metrics(
    gold_conflicts_list: Sequence[Sequence[Sequence[str]]],
    pred_conflicts_list: Sequence[Sequence[Tuple[str, str]]],
) -> Dict[str, float]:
    """Compute micro precision, recall, and F1 for conflict pair detection (order-insensitive)."""
    tp = 0
    fp = 0
    fn = 0
    for gold_pairs, pred_pairs in zip(gold_conflicts_list, pred_conflicts_list):
        g_set = {frozenset((str(a), str(b))) for a, b in gold_pairs if a != b}
        p_set = {frozenset((str(a), str(b))) for a, b in pred_pairs if a != b}
        tp += len(g_set & p_set)
        fp += len(p_set - g_set)
        fn += len(g_set - p_set)

    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * prec * rec, prec + rec)
    return {
        "conflict_precision": round(prec, 4),
        "conflict_recall": round(rec, 4),
        "conflict_f1": round(f1, 4),
    }


def compute_missing_info_metrics(
    gold_missing_list: Sequence[Sequence[Dict[str, Any]]],
    pred_missing_list: Sequence[Sequence[str]],
) -> Dict[str, float]:
    """Compute missing-info keyword recall and false-alarm rate when gold_missing is empty."""
    total_gold_items = 0
    matched_gold_items = 0
    no_missing_total = 0
    false_alarms = 0

    for gold_items, pred_items in zip(gold_missing_list, pred_missing_list):
        pred_joined = " ".join(str(x).lower() for x in pred_items)
        if not gold_items:
            no_missing_total += 1
            if any(str(x).strip() for x in pred_items):
                false_alarms += 1
            continue

        for g in gold_items:
            total_gold_items += 1
            keywords = [str(kw).lower() for kw in g.get("keywords", []) if str(kw).strip()]
            if any(kw in pred_joined for kw in keywords):
                matched_gold_items += 1

    return {
        "missing_info_recall": round(
            _safe_div(matched_gold_items, total_gold_items), 4
        ),
        "missing_info_false_alarm_rate": round(
            _safe_div(false_alarms, no_missing_total), 4
        ),
    }


def compute_brier_score(
    confidences: Sequence[float], correctness: Sequence[bool]
) -> float:
    """Compute Brier score = mean((conf - y)^2)."""
    if not confidences:
        return 0.0
    c = np.asarray(confidences, dtype=float)
    y = np.asarray([1.0 if ok else 0.0 for ok in correctness], dtype=float)
    return round(float(np.mean((c - y) ** 2)), 4)


def compute_ece(
    confidences: Sequence[float],
    correctness: Sequence[bool],
    n_bins: int = 10,
) -> Tuple[float, List[Dict[str, Any]]]:
    """Compute Expected Calibration Error (10 bins) and reliability diagram bin data."""
    n = len(confidences)
    bins_data: List[Dict[str, Any]] = []
    if n == 0:
        return 0.0, bins_data

    c_arr = np.clip(np.asarray(confidences, dtype=float), 0.0, 1.0)
    y_arr = np.asarray([1.0 if ok else 0.0 for ok in correctness], dtype=float)

    ece = 0.0
    width = 1.0 / n_bins
    for idx in range(n_bins):
        low = round(idx * width, 4)
        high = round((idx + 1) * width, 4)
        if idx == n_bins - 1:
            mask = (c_arr >= low) & (c_arr <= high)
        else:
            mask = (c_arr >= low) & (c_arr < high)
        count = int(np.sum(mask))
        if count > 0:
            mean_conf = float(np.mean(c_arr[mask]))
            acc = float(np.mean(y_arr[mask]))
            ece += (count / n) * abs(acc - mean_conf)
            bins_data.append(
                {
                    "bin": idx,
                    "low": low,
                    "high": high,
                    "count": count,
                    "mean_conf": round(mean_conf, 4),
                    "accuracy": round(acc, 4),
                }
            )
        else:
            bins_data.append(
                {
                    "bin": idx,
                    "low": low,
                    "high": high,
                    "count": 0,
                    "mean_conf": None,
                    "accuracy": None,
                }
            )

    return round(float(ece), 4), bins_data


def compute_auroc(
    scores: Sequence[float], labels: Sequence[bool]
) -> Optional[float]:
    """Pure-NumPy AUROC via rank/Mann-Whitney U statistic; None if single class."""
    y = np.asarray([1 if v else 0 for v in labels], dtype=int)
    s = np.asarray(scores, dtype=float)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None

    # Average ranks for ties
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    u_stat = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return round(float(u_stat / (n_pos * n_neg)), 4)


def compute_attribution_metrics(
    gold_misleading_ids: Sequence[Optional[str]],
    suspect_lists: Sequence[Sequence[str]],
    k: int = 2,
) -> Dict[str, Any]:
    """Compute top-1 and top-k accuracy against gold misleading_evidence_id."""
    total = 0
    top1 = 0
    topk = 0
    for gold_id, suspects in zip(gold_misleading_ids, suspect_lists):
        if not gold_id:
            continue
        total += 1
        clean = [str(s) for s in suspects]
        if clean and clean[0] == gold_id:
            top1 += 1
        if gold_id in clean[:k]:
            topk += 1
    return {
        "evaluated_cases": total,
        "top_1_accuracy": round(_safe_div(top1, total), 4),
        f"top_{k}_accuracy": round(_safe_div(topk, total), 4),
    }


def _get_peak_memory_mb() -> float:
    """Return peak process RSS in MB using psutil if installed, else stdlib resource."""
    try:
        import psutil  # type: ignore

        rss = psutil.Process(os.getpid()).memory_info().rss
        return round(rss / (1024.0 * 1024.0), 2)
    except Exception:
        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux reports KiB
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return round(maxrss / divisor, 2)


def bootstrap_ci(
    indices_count: int,
    stat_fn,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute 95% bootstrap confidence interval for a statistic over scenario indices."""
    if indices_count == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        sample_idx = rng.integers(0, indices_count, size=indices_count)
        vals[b] = float(stat_fn(sample_idx))
    low = float(np.percentile(vals, 2.5))
    high = float(np.percentile(vals, 97.5))
    return (round(low, 4), round(high, 4))


def compute_all_metrics(
    records: List[Dict[str, Any]],
    *,
    bootstrap_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute full suite of decision, evidence, conflict, calibration, and resource metrics."""
    n = len(records)
    if n == 0:
        return {"count": 0}

    y_true = [r["gold_label"] for r in records]
    y_pred = [r["pred_label"] for r in records]
    correctness = [str(t).upper() == str(p).upper() for t, p in zip(y_true, y_pred)]
    confidences = [float(r["confidence"]) for r in records]

    cls_m = compute_classification_metrics(y_true, y_pred)
    ev_m = compute_evidence_metrics(
        [r["gold_evidence_ids"] for r in records],
        [r["pred_evidence_ids"] for r in records],
    )
    conf_m = compute_conflict_metrics(
        [r["gold_conflicts"] for r in records],
        [r["pred_conflicts"] for r in records],
    )
    miss_m = compute_missing_info_metrics(
        [r["gold_missing"] for r in records],
        [r["pred_missing"] for r in records],
    )

    halluc_before = sum(1 for r in records if int(r.get("hallucinated_ids_before_drop", 0)) > 0)
    halluc_total = sum(int(r.get("hallucinated_ids_before_drop", 0)) for r in records)
    prov_intact = sum(1 for r in records if bool(r.get("provenance_intact", False)))
    json_valid = sum(1 for r in records if bool(r.get("json_valid", False)))
    retried = sum(1 for r in records if int(r.get("retries", 0)) > 0)
    reasked = sum(1 for r in records if bool(r.get("reask_used", False)))

    brier = compute_brier_score(confidences, correctness)
    ece, rel_bins = compute_ece(confidences, correctness, n_bins=10)
    auroc = compute_auroc(confidences, correctness)

    corr_confs = [c for c, ok in zip(confidences, correctness) if ok]
    inc_confs = [c for c, ok in zip(confidences, correctness) if not ok]

    # Resource metrics
    latencies = [float(r.get("total_latency_s", 0.0)) for r in records]
    lat_arr = np.asarray(latencies, dtype=float)
    total_time_s = float(np.sum(lat_arr))

    stage_keys = [
        "retrieval_s",
        "prompt_build_s",
        "llm_call_s",
        "validation_s",
        "graph_build_s",
        "audit_write_s",
    ]
    stage_means = {}
    for sk in stage_keys:
        vals = [float(r.get("stage_timings", {}).get(sk, 0.0)) for r in records]
        stage_means[sk] = round(sum(vals) / n, 4)

    tokens_in = [int(r.get("tokens_in", 0)) for r in records]
    tokens_out = [int(r.get("tokens_out", 0)) for r in records]
    retries_list = [int(r.get("retries", 0)) for r in records]
    trace_bytes = [int(r.get("audit_trace_bytes", 0)) for r in records]

    # Bootstrap 95% CIs on accuracy, conflict_f1, and ECE
    acc_ci = bootstrap_ci(
        n,
        lambda idxs: sum(1 for i in idxs if correctness[i]) / len(idxs),
        n_resamples=bootstrap_resamples,
        seed=seed,
    )
    conflict_ci = bootstrap_ci(
        n,
        lambda idxs: compute_conflict_metrics(
            [records[i]["gold_conflicts"] for i in idxs],
            [records[i]["pred_conflicts"] for i in idxs],
        )["conflict_f1"],
        n_resamples=bootstrap_resamples,
        seed=seed + 1,
    )
    ece_ci = bootstrap_ci(
        n,
        lambda idxs: compute_ece(
            [confidences[i] for i in idxs],
            [correctness[i] for i in idxs],
            n_bins=10,
        )[0],
        n_resamples=bootstrap_resamples,
        seed=seed + 2,
    )

    # Per-scenario-type accuracy
    by_type: Dict[str, List[bool]] = {}
    for r, ok in zip(records, correctness):
        by_type.setdefault(str(r.get("type", "unknown")), []).append(ok)
    per_type_accuracy = {
        t: round(sum(1 for x in vals if x) / len(vals), 4)
        for t, vals in sorted(by_type.items())
    }

    # Hybrid / loan-specific & audit-graph storage accounting
    loan_rows = [r for r in records if r.get("domain") == "loan"]
    loan_acc = (
        round(
            sum(1 for r in loan_rows if r["pred_label"] == r["gold_label"])
            / len(loan_rows),
            4,
        )
        if loan_rows
        else None
    )
    rules_total = sum(int(r.get("rules_extracted_total", 0)) for r in records)
    rules_verified = sum(int(r.get("rules_verified_count", 0)) for r in records)
    rule_verif_rate = round(rules_verified / rules_total, 4) if rules_total > 0 else None
    disagreed_cnt = sum(1 for r in records if bool(r.get("llm_disagreed", False)))
    bytes_with_graph = [int(r.get("audit_bytes_with_graph", r.get("audit_trace_bytes", 0))) for r in records]
    bytes_without_graph = [int(r.get("audit_bytes_without_graph", 0)) for r in records]

    return {
        "count": n,
        "decision": cls_m,
        "evidence": ev_m,
        "conflict": conf_m,
        "missing_info": miss_m,
        "hybrid": {
            "loan_count": len(loan_rows),
            "loan_arithmetic_accuracy": loan_acc,
            "rule_verification_rate": rule_verif_rate,
            "llm_code_disagreement_rate": round(disagreed_cnt / n, 4),
        },
        "provenance": {
            "hallucinated_id_rate_before": round(halluc_before / n, 4),
            "hallucinated_ids_total_before": halluc_total,
            "provenance_integrity_rate": round(prov_intact / n, 4),
        },
        "trace": {
            "json_valid_rate": round(json_valid / n, 4),
            "retry_rate": round(retried / n, 4),
            "retries_mean": round(sum(retries_list) / n, 4),
            "reask_rate": round(reasked / n, 4),
        },
        "calibration": {
            "brier_score": brier,
            "ece": ece,
            "reliability_diagram": rel_bins,
            "mean_conf_correct": round(sum(corr_confs) / len(corr_confs), 4)
            if corr_confs
            else None,
            "mean_conf_incorrect": round(sum(inc_confs) / len(inc_confs), 4)
            if inc_confs
            else None,
            "auroc": auroc,
        },
        "bootstrap_ci_95": {
            "accuracy": list(acc_ci),
            "conflict_f1": list(conflict_ci),
            "ece": list(ece_ci),
        },
        "per_type_accuracy": per_type_accuracy,
        "resources": {
            "latency_mean_s": round(float(np.mean(lat_arr)), 4),
            "latency_p50_s": round(float(np.percentile(lat_arr, 50)), 4),
            "latency_p95_s": round(float(np.percentile(lat_arr, 95)), 4),
            "stage_timings_mean_s": stage_means,
            "tokens_in_mean": round(sum(tokens_in) / n, 2),
            "tokens_out_mean": round(sum(tokens_out) / n, 2),
            "audit_trace_bytes_mean": round(sum(trace_bytes) / n, 1),
            "audit_bytes_with_graph_mean": round(sum(bytes_with_graph) / n, 1),
            "audit_bytes_without_graph_mean": round(sum(bytes_without_graph) / n, 1),
            "peak_memory_mb": _get_peak_memory_mb(),
            "decisions_per_minute": round((n / total_time_s) * 60.0, 2)
            if total_time_s > 0
            else 0.0,
        },
    }
