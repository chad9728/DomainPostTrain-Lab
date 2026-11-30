from __future__ import annotations

import json
from pathlib import Path

from domainposttrain.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_cli_build_and_ask(tmp_path: Path, capsys) -> None:
    output = tmp_path / "processed"
    status = main(
        [
            "build-data",
            "--documents",
            str(ROOT / "data/source/documents.jsonl"),
            "--annotations",
            str(ROOT / "data/source/annotations.jsonl"),
            "--output",
            str(output),
        ]
    )
    assert status == 0
    assert (
        json.loads((output / "quality_report.json").read_text(encoding="utf-8"))["clean_count"]
        == 45
    )
    capsys.readouterr()
    status = main(
        [
            "ask",
            "--config",
            str(ROOT / "configs/experiments/offline_rag.yaml"),
            "--question",
            "AQ300 的防护等级是多少？",
        ]
    )
    assert status == 0
    response = json.loads(capsys.readouterr().out)
    assert response["answer"] == "IP67"
    assert response["sources"][0] == "aq300-overview"
    assert not response["research_valid"]


def test_cli_returns_clean_error_for_missing_config(capsys) -> None:
    assert main(["evaluate", "--config", "missing.yaml", "--output", "run"]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_evaluate_compare_and_audit(tmp_path: Path, capsys) -> None:
    base = tmp_path / "base"
    rag = tmp_path / "rag"
    assert (
        main(
            [
                "evaluate",
                "--config",
                str(ROOT / "configs/experiments/offline_base.yaml"),
                "--output",
                str(base),
                "--name",
                "cli-base",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "evaluate",
                "--config",
                str(ROOT / "configs/experiments/offline_rag.yaml"),
                "--output",
                str(rag),
                "--name",
                "cli-rag",
            ]
        )
        == 0
    )
    comparison = tmp_path / "comparison"
    assert (
        main(
            [
                "compare",
                "--runs",
                str(base),
                str(rag),
                "--output",
                str(comparison),
                "--baseline",
                "base",
                "--bootstrap-iterations",
                "100",
            ]
        )
        == 0
    )
    assert (comparison / "comparison.md").exists()
    assert main(["audit-data", "--data-dir", str(ROOT / "data/processed")]) == 0
    captured = capsys.readouterr()
    assert '"name": "cli-rag"' in captured.out


def test_cli_train_delegates_to_training_entrypoint(monkeypatch) -> None:
    called = []
    monkeypatch.setattr("domainposttrain.cli.train", lambda config: called.append(config))
    assert main(["train", "--config", "training.yaml"]) == 0
    assert called == ["training.yaml"]
