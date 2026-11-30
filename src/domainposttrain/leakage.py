"""Audits for group, exact-question, near-question, and document leakage."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .io import read_jsonl, sha256_text, write_json
from .schemas import QAExample
from .text import jaccard_similarity, normalize_answer


def _load(path: Path) -> list[QAExample]:
    return [QAExample.from_dict(row) for row in read_jsonl(path)]


def audit_leakage(
    data_dir: str | Path,
    *,
    near_threshold: float = 0.90,
    fail_on_near: bool = False,
) -> dict[str, Any]:
    directory = Path(data_dir)
    train = _load(directory / "train.jsonl")
    near_train_path = directory / "near_train.jsonl"
    near_train = _load(near_train_path) if near_train_path.exists() else []
    validation_path = directory / "validation.jsonl"
    test_path = directory / "test.jsonl"
    validation = _load(validation_path) if validation_path.exists() else []
    test = _load(test_path) if test_path.exists() else []
    held_out = [*validation, *test]

    findings: list[dict[str, Any]] = []

    def add(severity: str, kind: str, left: QAExample, right: QAExample, **extra: Any) -> None:
        findings.append(
            {
                "severity": severity,
                "type": kind,
                "train_id": left.id,
                "evaluation_id": right.id,
                "train_doc_id": left.doc_id,
                "evaluation_doc_id": right.doc_id,
                **extra,
            }
        )

    for evaluation in [*held_out, *near_train]:
        is_near_split = evaluation.purpose == "near_train"
        for training in train:
            if training.doc_id and training.doc_id == evaluation.doc_id and not is_near_split:
                add("critical", "document_group_overlap", training, evaluation)
            if normalize_answer(training.question) == normalize_answer(evaluation.question):
                add("critical", "exact_question_overlap", training, evaluation)
                continue
            similarity = jaccard_similarity(training.question, evaluation.question)
            if similarity >= near_threshold:
                severity = "info" if is_near_split else ("critical" if fail_on_near else "warning")
                add(
                    severity,
                    "near_question_overlap",
                    training,
                    evaluation,
                    similarity=round(similarity, 6),
                )

    # Validation is used for selection, so validation/test overlap also contaminates test claims.
    for validation_example in validation:
        for test_example in test:
            finding = {
                "validation_id": validation_example.id,
                "test_id": test_example.id,
                "validation_doc_id": validation_example.doc_id,
                "test_doc_id": test_example.doc_id,
            }
            if validation_example.doc_id and validation_example.doc_id == test_example.doc_id:
                findings.append(
                    {
                        "severity": "critical",
                        "type": "validation_test_document_group_overlap",
                        **finding,
                    }
                )
            if normalize_answer(validation_example.question) == normalize_answer(
                test_example.question
            ):
                findings.append(
                    {
                        "severity": "critical",
                        "type": "validation_test_exact_question_overlap",
                        **finding,
                    }
                )
                continue
            similarity = jaccard_similarity(validation_example.question, test_example.question)
            if similarity >= near_threshold:
                findings.append(
                    {
                        "severity": "critical" if fail_on_near else "warning",
                        "type": "validation_test_near_question_overlap",
                        "similarity": round(similarity, 6),
                        **finding,
                    }
                )

    documents_path = directory / "documents.jsonl"
    if documents_path.exists():
        documents = read_jsonl(documents_path)
        train_hashes = {
            sha256_text(normalize_answer(doc["text"])): doc["doc_id"]
            for doc in documents
            if doc["split"] == "train"
        }
        validation_hashes = {
            sha256_text(normalize_answer(doc["text"])): doc["doc_id"]
            for doc in documents
            if doc["split"] == "validation"
        }
        for doc in documents:
            if doc["split"] == "train":
                continue
            content_hash = sha256_text(normalize_answer(doc["text"]))
            if content_hash in train_hashes:
                findings.append(
                    {
                        "severity": "critical",
                        "type": "document_content_overlap",
                        "train_doc_id": train_hashes[content_hash],
                        "evaluation_doc_id": doc["doc_id"],
                    }
                )
            if doc["split"] == "test" and content_hash in validation_hashes:
                findings.append(
                    {
                        "severity": "critical",
                        "type": "validation_test_document_content_overlap",
                        "validation_doc_id": validation_hashes[content_hash],
                        "test_doc_id": doc["doc_id"],
                    }
                )

    counts = Counter(item["severity"] for item in findings)
    report = {
        "passed": counts["critical"] == 0,
        "near_threshold": near_threshold,
        "fail_on_near": fail_on_near,
        "counts": {
            "train": len(train),
            "near_train": len(near_train),
            "held_out": len(held_out),
            "validation": len(validation),
            "test": len(test),
            "critical": counts["critical"],
            "warning": counts["warning"],
            "info": counts["info"],
        },
        "findings": findings,
        "notes": [
            "near_train intentionally reuses training document groups; it is not held out.",
            "A clean audit does not prove the absence of semantic or pretraining leakage.",
        ],
    }
    write_json(directory / "leakage_report.json", report)
    return report
