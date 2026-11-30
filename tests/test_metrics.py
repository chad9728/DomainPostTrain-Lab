import pytest

from domainposttrain.metrics import (
    aggregate_results,
    best_answer_recall,
    best_token_f1,
    exact_match,
    grounded_token_precision,
    percentile,
)


def test_deterministic_answer_metrics() -> None:
    assert exact_match("IP67。", ["IP67"])
    assert exact_match("Paris", ["巴黎", "Paris"])
    assert not exact_match("", [""])
    assert best_answer_recall("防护等级是 IP67。", ["IP67"]) == 1.0
    assert best_token_f1("24 V", ["24 V DC"]) == pytest.approx(0.8)
    assert grounded_token_precision("IP67", "防护等级：IP67。") == 1.0
    assert grounded_token_precision("无法确定", "任意内容") is None


def test_percentile_interpolates() -> None:
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([], 0.95) is None


def result(**overrides):
    row = {
        "answerable": True,
        "task": "domain",
        "task_success": True,
        "exact_match": True,
        "token_f1": 1.0,
        "answer_recall": 1.0,
        "refused": False,
        "retrieval_performed": True,
        "retrieval_relevant": True,
        "grounded_token_precision": 1.0,
        "generation_ms": 10.0,
        "retrieval_ms": 1.0,
        "input_tokens": 5,
        "output_tokens": 2,
        "failure_type": "",
    }
    row.update(overrides)
    return row


def test_aggregate_separates_answerable_and_refusal_metrics() -> None:
    rows = [
        result(),
        result(
            answerable=False,
            task_success=False,
            exact_match=None,
            token_f1=None,
            answer_recall=None,
            refused=False,
            retrieval_relevant=None,
            grounded_token_precision=None,
            failure_type="unsupported_answer",
        ),
    ]
    metrics = aggregate_results(rows)
    assert metrics["exact_match"] == 1.0
    assert metrics["overall_success"] == 0.5
    assert metrics["unsupported_answer_rate"] == 1.0
    assert metrics["retrieval_recall_at_k"] == 1.0
    assert metrics["failure_counts"] == {"unsupported_answer": 1}


def test_empty_aggregate_is_rejected() -> None:
    with pytest.raises(ValueError):
        aggregate_results([])
