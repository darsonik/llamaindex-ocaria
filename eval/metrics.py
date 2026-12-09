"""Retrieval and document-resolution metrics for FinanceBench evaluation."""

from collections import defaultdict
from collections.abc import Sequence
from statistics import median
from typing import Any

from analyst.retrieve.hybrid import RetrievedChunk


def compute_doc_resolution(
    candidate_doc_names: Sequence[str],
    gold_doc_name: str,
    *,
    used_fallback: bool,
) -> dict[str, bool]:
    """Evaluate whether the planner's candidate documents include the gold filing."""
    includes_gold = gold_doc_name in candidate_doc_names
    return {
        "doc_resolved_includes_gold": includes_gold,
        "doc_resolved_narrow": (not used_fallback) and includes_gold,
    }


def compute_page_metrics(
    retrieved_chunks: Sequence[RetrievedChunk],
    gold_pages: Sequence[tuple[str, int]],
    *,
    ks: Sequence[int] = (1, 3, 5, 8),
) -> dict[str, float]:
    """Compute Page Recall@k, Hit@k, and MRR against 1-based gold `(doc_name, page_number)`."""
    gold_set = {(str(doc_name), int(page_num)) for doc_name, page_num in gold_pages}
    metrics: dict[str, float] = {}

    if not gold_set:
        for k in ks:
            metrics[f"recall_at_{k}"] = 0.0
            metrics[f"hit_at_{k}"] = 0.0
        metrics["mrr"] = 0.0
        return metrics

    retrieved_pairs = [(c.doc_name, int(c.page_number)) for c in retrieved_chunks]
    for k in ks:
        top_k_pages = set(retrieved_pairs[:k])
        matched = len(gold_set & top_k_pages)
        metrics[f"recall_at_{k}"] = matched / len(gold_set)
        metrics[f"hit_at_{k}"] = 1.0 if matched > 0 else 0.0

    mrr = 0.0
    for idx, pair in enumerate(retrieved_pairs, start=1):
        if pair in gold_set:
            mrr = 1.0 / idx
            break
    metrics["mrr"] = mrr
    return metrics


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * pct
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low
    return float(sorted_values[low] * (1.0 - frac) + sorted_values[high] * frac)


def _summarize_group(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    if count == 0:
        return {"question_count": 0}

    def mean(key: str) -> float:
        return round(sum(float(r[key]) for r in rows) / count, 4)

    latencies = sorted(float(r["latency_ms"]) for r in rows)
    doc_res_rows = [r for r in rows if "doc_resolved_includes_gold" in r]
    doc_res_rate = (
        round(sum(1 for r in doc_res_rows if r["doc_resolved_includes_gold"]) / len(doc_res_rows), 4)
        if doc_res_rows
        else None
    )
    narrow_res_rate = (
        round(sum(1 for r in doc_res_rows if r["doc_resolved_narrow"]) / len(doc_res_rows), 4)
        if doc_res_rows
        else None
    )

    return {
        "question_count": count,
        "doc_resolution_rate": doc_res_rate,
        "narrow_doc_resolution_rate": narrow_res_rate,
        "recall_at_1": mean("recall_at_1"),
        "recall_at_3": mean("recall_at_3"),
        "recall_at_5": mean("recall_at_5"),
        "recall_at_8": mean("recall_at_8"),
        "hit_at_5": mean("hit_at_5"),
        "mrr": mean("mrr"),
        "mean_latency_ms": round(sum(latencies) / count, 2),
        "p50_latency_ms": round(float(median(latencies)), 2),
        "p95_latency_ms": round(_percentile(latencies, 0.95), 2),
    }


def aggregate_retrieval_metrics(per_question_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate retrieval metrics overall and broken down by `question_type`."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_question_rows:
        grouped[str(row.get("question_type") or "unknown")].append(row)

    summary = _summarize_group(per_question_rows)
    summary["by_question_type"] = {
        qtype: _summarize_group(group_rows)
        for qtype, group_rows in sorted(grouped.items())
    }
    return summary


def _summarize_answer_group(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    base = _summarize_group(rows)
    count = len(rows)
    if count == 0:
        return base

    correct_count = sum(1 for r in rows if r.get("judge_label") == "correct")
    incorrect_count = sum(1 for r in rows if r.get("judge_label") == "incorrect")
    refused_count = sum(1 for r in rows if r.get("judge_label") == "refused")

    citation_precs = [float(r.get("citation_precision", 0.0)) for r in rows]
    grounding_rates = [float(r.get("grounding_rate", 0.0)) for r in rows]
    costs = [float(r.get("cost_usd", 0.0)) for r in rows]

    return {
        **base,
        "answer_accuracy": round(correct_count / count, 4),
        "incorrect_rate": round(incorrect_count / count, 4),
        "refusal_rate": round(refused_count / count, 4),
        "citation_precision": round(sum(citation_precs) / count, 4),
        "numeric_grounding_rate": round(sum(grounding_rates) / count, 4),
        "avg_cost_usd": round(sum(costs) / count, 6),
        "total_cost_usd": round(sum(costs), 6),
    }


def aggregate_answer_metrics(per_question_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate end-to-end M3 answer, citation, grounding, cost, and retrieval metrics."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_question_rows:
        grouped[str(row.get("question_type") or "unknown")].append(row)

    summary = _summarize_answer_group(per_question_rows)
    summary["by_question_type"] = {
        qtype: _summarize_answer_group(group_rows)
        for qtype, group_rows in sorted(grouped.items())
    }
    return summary
