"""Deterministic metrics; proxy metrics are named to avoid overclaiming."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from typing import Any

from .text import is_refusal, normalize_answer, token_f1, tokenize


def exact_match(prediction: str, references: Iterable[str]) -> bool:
    normalized = normalize_answer(prediction)
    return bool(normalized) and any(
        normalized == normalize_answer(ref) for ref in references if ref
    )


def best_token_f1(prediction: str, references: Iterable[str]) -> float:
    return max((token_f1(prediction, ref) for ref in references if ref), default=0.0)


def best_answer_recall(prediction: str, references: Iterable[str]) -> float:
    normalized = normalize_answer(prediction)
    if not normalized:
        return 0.0
    return max(
        (
            float(normalize_answer(reference) in normalized)
            for reference in references
            if normalize_answer(reference)
        ),
        default=0.0,
    )


def grounded_token_precision(prediction: str, context: str) -> float | None:
    """Lexical support proxy, not a semantic faithfulness or hallucination score."""
    if is_refusal(prediction):
        return None
    answer_tokens = tokenize(prediction, cjk_bigrams=False)
    if not answer_tokens:
        return None
    context_tokens = set(tokenize(context, cjk_bigrams=False))
    return sum(token in context_tokens for token in answer_tokens) / len(answer_tokens)


def percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _mean(values: Iterable[float | int | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else None


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        raise ValueError("Cannot aggregate an empty result set")
    answerable = [row for row in results if row["answerable"]]
    unanswerable = [row for row in results if not row["answerable"]]
    domain_answerable = [row for row in answerable if row["task"] == "domain"]
    general = [row for row in results if row["task"] == "general"]
    rag_rows = [row for row in domain_answerable if row["retrieval_performed"]]
    output_tokens = sum(int(row["output_tokens"]) for row in results)
    generation_seconds = sum(float(row["generation_ms"]) for row in results) / 1000
    failure_counts = Counter(row["failure_type"] for row in results if row["failure_type"])
    return {
        "n": len(results),
        "overall_success": _mean(row["task_success"] for row in results),
        "exact_match": _mean(row["exact_match"] for row in answerable),
        "token_f1": _mean(row["token_f1"] for row in answerable),
        "answer_recall": _mean(row["answer_recall"] for row in answerable),
        "domain_exact_match": _mean(row["exact_match"] for row in domain_answerable),
        "general_accuracy": _mean(row["exact_match"] for row in general),
        "refusal_rate": _mean(row["refused"] for row in results),
        "over_refusal_rate": _mean(row["refused"] for row in answerable),
        "unanswerable_refusal_rate": _mean(row["refused"] for row in unanswerable),
        "unsupported_answer_rate": _mean(not row["refused"] for row in unanswerable),
        "retrieval_recall_at_k": _mean(row["retrieval_relevant"] for row in rag_rows),
        "grounded_token_precision": _mean(row["grounded_token_precision"] for row in results),
        "generation_latency_ms": {
            "mean": _mean(row["generation_ms"] for row in results),
            "p50": percentile([row["generation_ms"] for row in results], 0.50),
            "p95": percentile([row["generation_ms"] for row in results], 0.95),
        },
        "retrieval_latency_ms": {
            "mean": _mean(row["retrieval_ms"] for row in results),
            "p50": percentile([row["retrieval_ms"] for row in results], 0.50),
            "p95": percentile([row["retrieval_ms"] for row in results], 0.95),
        },
        "input_tokens": sum(int(row["input_tokens"]) for row in results),
        "output_tokens": output_tokens,
        "output_tokens_per_second": output_tokens / generation_seconds
        if generation_seconds
        else None,
        "failure_counts": dict(sorted(failure_counts.items())),
        "metric_notes": {
            "exact_match": "Answerable rows only; unanswerable rows use refusal metrics.",
            "grounded_token_precision": "Lexical support proxy, not semantic faithfulness.",
            "unsupported_answer_rate": "Fraction of unanswerable rows without a detected refusal.",
            "retrieval_recall_at_k": "Domain answerable RAG rows with their gold doc_id retrieved.",
        },
    }
