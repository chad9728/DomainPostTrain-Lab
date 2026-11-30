from __future__ import annotations

import json
from pathlib import Path

import pytest

from domainposttrain.config import ExperimentConfig
from domainposttrain.evaluation import run_evaluation
from domainposttrain.io import read_jsonl
from domainposttrain.report import compare_runs

ROOT = Path(__file__).resolve().parents[1]


def test_offline_end_to_end_and_paired_comparison(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    rag_dir = tmp_path / "rag"
    base = run_evaluation(
        ExperimentConfig.from_yaml(ROOT / "configs/experiments/offline_base.yaml"), base_dir
    )
    rag = run_evaluation(
        ExperimentConfig.from_yaml(ROOT / "configs/experiments/offline_rag.yaml"), rag_dir
    )
    assert base["metrics"]["n"] == 18
    assert rag["metrics"]["retrieval_recall_at_k"] == 1.0
    assert base["metrics"]["unanswerable_refusal_rate"] == 1.0
    assert rag["metrics"]["unsupported_answer_rate"] == 1.0
    assert all(
        row["grounded_token_precision"] is None
        for row in read_jsonl(base_dir / "predictions.jsonl")
    )
    for name in (
        "predictions.jsonl",
        "failures.jsonl",
        "summary.json",
        "metadata.json",
        "report.md",
    ):
        assert (rag_dir / name).exists()
    metadata = json.loads((rag_dir / "metadata.json").read_text(encoding="utf-8"))
    assert not metadata["research_valid"]
    assert "Offline smoke test only" in (rag_dir / "report.md").read_text(encoding="utf-8")

    comparison = compare_runs(
        [base_dir, rag_dir], tmp_path / "comparison", bootstrap_iterations=100
    )
    assert comparison["baseline"] == base["name"]
    changes = comparison["sample_changes"][rag["name"]]
    assert "te-001" in changes["fixed"]
    assert "te-016" in changes["new_failures"]
    assert (tmp_path / "comparison/comparison.md").exists()
    failure_cases = read_jsonl(tmp_path / "comparison/failure_cases.jsonl")
    assert {row["run_name"] for row in failure_cases} == {base["name"], rag["name"]}


def test_evaluation_refuses_unintended_overwrite(tmp_path: Path) -> None:
    config = ExperimentConfig.from_yaml(ROOT / "configs/experiments/offline_base.yaml")
    run_evaluation(config, tmp_path / "run")
    with pytest.raises(FileExistsError):
        run_evaluation(config, tmp_path / "run")


def test_comparison_rejects_different_datasets(tmp_path: Path) -> None:
    config = ExperimentConfig.from_yaml(ROOT / "configs/experiments/offline_base.yaml")
    first = tmp_path / "first"
    second = tmp_path / "second"
    run_evaluation(config, first)
    config.dataset = str(ROOT / "evals/general.jsonl")
    config.name = "general"
    run_evaluation(config, second)
    with pytest.raises(ValueError, match="byte-identical"):
        compare_runs([first, second], tmp_path / "comparison")


def test_comparison_rejects_uncontrolled_seed_mismatch(tmp_path: Path) -> None:
    config = ExperimentConfig.from_yaml(ROOT / "configs/experiments/offline_base.yaml")
    first = tmp_path / "first"
    second = tmp_path / "second"
    run_evaluation(config, first)
    config.seed = 43
    config.name = "different-seed"
    run_evaluation(config, second)
    with pytest.raises(ValueError, match="controlled fields: seed"):
        compare_runs([first, second], tmp_path / "comparison")


def test_failures_keep_retrieved_document_ids(tmp_path: Path) -> None:
    output = tmp_path / "rag"
    run_evaluation(
        ExperimentConfig.from_yaml(ROOT / "configs/experiments/offline_rag.yaml"), output
    )
    failures = read_jsonl(output / "failures.jsonl")
    unsupported = next(row for row in failures if row["id"] == "te-016")
    assert unsupported["failure_type"] == "unsupported_answer"
    assert unsupported["retrieved_documents"]
