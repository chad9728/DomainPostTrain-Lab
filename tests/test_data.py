from __future__ import annotations

import json
from pathlib import Path

from domainposttrain.data import _is_grounded, build_dataset
from domainposttrain.io import read_jsonl, write_jsonl
from domainposttrain.leakage import audit_leakage
from domainposttrain.schemas import Document, QAExample

ROOT = Path(__file__).resolve().parents[1]


def test_public_dataset_build_is_clean_and_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    result = build_dataset(
        ROOT / "data/source/documents.jsonl", ROOT / "data/source/annotations.jsonl", first
    )
    build_dataset(
        ROOT / "data/source/documents.jsonl", ROOT / "data/source/annotations.jsonl", second
    )

    assert result["leakage"]["passed"]
    assert result["quality"]["counts_by_split"] == {
        "train": 15,
        "near_train": 6,
        "validation": 6,
        "test": 18,
    }
    assert result["quality"]["rejection_reasons"] == {
        "answer_not_grounded_in_document": 1,
        "exact_duplicate_question": 1,
        "near_duplicate_question": 1,
        "question_too_short": 1,
    }
    for name in ("train", "near_train", "validation", "test", "documents", "rejected"):
        assert (first / f"{name}.jsonl").read_bytes() == (second / f"{name}.jsonl").read_bytes()
    train = read_jsonl(first / "train.jsonl")
    assert all(row["purpose"] == "train" and row["split"] == "train" for row in train)
    assert {row["doc_id"] for row in train}.isdisjoint(
        {row["doc_id"] for row in read_jsonl(first / "test.jsonl")}
    )


def test_leakage_audit_detects_group_and_exact_question_overlap(tmp_path: Path) -> None:
    train = {
        "id": "train-1",
        "question": "相同问题",
        "doc_id": "doc-a",
        "split": "train",
        "answer": "答案",
        "purpose": "train",
    }
    leaked = {
        "id": "test-1",
        "question": "相同问题",
        "doc_id": "doc-a",
        "split": "test",
        "answer": "答案",
        "purpose": "evaluation",
    }
    write_jsonl(tmp_path / "train.jsonl", [train])
    write_jsonl(tmp_path / "test.jsonl", [leaked])
    write_jsonl(tmp_path / "validation.jsonl", [])
    report = audit_leakage(tmp_path)
    assert not report["passed"]
    kinds = {finding["type"] for finding in report["findings"]}
    assert "document_group_overlap" in kinds
    assert "exact_question_overlap" in kinds


def test_near_train_group_overlap_is_intentional_but_exact_duplicate_is_not(tmp_path: Path) -> None:
    train = {
        "id": "train-1",
        "question": "训练问题",
        "doc_id": "doc-a",
        "split": "train",
        "answer": "答案",
        "purpose": "train",
    }
    near = {
        "id": "near-1",
        "question": "另一个问题",
        "doc_id": "doc-a",
        "split": "train",
        "answer": "答案",
        "purpose": "near_train",
    }
    write_jsonl(tmp_path / "train.jsonl", [train])
    write_jsonl(tmp_path / "near_train.jsonl", [near])
    assert audit_leakage(tmp_path)["passed"]
    near["question"] = "训练问题"
    write_jsonl(tmp_path / "near_train.jsonl", [near])
    assert not audit_leakage(tmp_path)["passed"]


def test_validation_test_exact_overlap_is_critical(tmp_path: Path) -> None:
    validation = {
        "id": "val-1",
        "question": "重复问题",
        "doc_id": "doc-v",
        "split": "validation",
        "answer": "答案",
        "purpose": "evaluation",
    }
    test = {
        "id": "test-1",
        "question": "重复问题",
        "doc_id": "doc-t",
        "split": "test",
        "answer": "答案",
        "purpose": "evaluation",
    }
    write_jsonl(tmp_path / "train.jsonl", [])
    write_jsonl(tmp_path / "validation.jsonl", [validation])
    write_jsonl(tmp_path / "test.jsonl", [test])
    report = audit_leakage(tmp_path)
    assert not report["passed"]
    assert any(
        finding["type"] == "validation_test_exact_question_overlap"
        for finding in report["findings"]
    )


def test_grounding_rejects_answers_that_normalize_to_empty() -> None:
    document = Document(doc_id="doc", title="Doc", text="任意文本", topic="topic", split="train")
    example = QAExample(
        id="symbol", question="符号是什么", doc_id="doc", split="train", answer="+++"
    )
    assert not _is_grounded(example, document)


def test_manifest_records_source_and_output_hashes(tmp_path: Path) -> None:
    build_dataset(
        ROOT / "data/source/documents.jsonl", ROOT / "data/source/annotations.jsonl", tmp_path
    )
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["inputs"]["documents"]) == 64
    assert manifest["source_license"] == "CC0-1.0"
    assert "train.jsonl" in manifest["outputs"]
