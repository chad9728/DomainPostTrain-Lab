"""Build deterministic, document-grounded SFT and evaluation datasets."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .io import read_jsonl, sha256_file, write_json, write_jsonl
from .leakage import audit_leakage
from .schemas import Document, QAExample
from .text import jaccard_similarity, normalize_answer, normalize_space


def _bucket(example: QAExample) -> str:
    if example.purpose in {"train", "near_train"}:
        return example.purpose
    return example.split


def _is_grounded(example: QAExample, document: Document) -> bool:
    if not example.answerable:
        return True
    haystack = normalize_answer(document.text)
    candidates = [normalize_answer(answer) for answer in example.references]
    return any(candidate and candidate in haystack for candidate in candidates)


def build_dataset(
    documents_path: str | Path,
    annotations_path: str | Path,
    output_dir: str | Path,
    *,
    near_duplicate_threshold: float = 0.90,
    min_question_chars: int = 4,
) -> dict[str, Any]:
    documents = [Document.from_dict(row) for row in read_jsonl(documents_path)]
    document_by_id = {document.doc_id: document for document in documents}
    if len(document_by_id) != len(documents):
        raise ValueError("Document doc_id values must be unique")
    annotations = read_jsonl(annotations_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    accepted: dict[str, list[QAExample]] = {
        "train": [],
        "near_train": [],
        "validation": [],
        "test": [],
    }
    rejected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_questions: dict[str, list[QAExample]] = {name: [] for name in accepted}

    for index, row in enumerate(annotations):
        row_id = str(row.get("id", f"row-{index}"))
        try:
            example = QAExample.from_dict(row)
            if example.id in seen_ids:
                raise ValueError("duplicate_id")
            seen_ids.add(example.id)
            reason = ""
            if example.task == "general":
                reason = "general_records_belong_in_evals"
            elif example.doc_id not in document_by_id:
                reason = "missing_document"
            else:
                document = document_by_id[example.doc_id]
                if example.split != document.split:
                    reason = "document_split_mismatch"
                elif example.purpose == "train" and example.split != "train":
                    reason = "training_record_outside_train_split"
                elif example.purpose == "near_train" and example.split != "train":
                    reason = "near_train_record_outside_train_split"
                elif example.purpose == "evaluation" and example.split == "train":
                    reason = "evaluation_record_in_train_split"
                elif len(normalize_space(example.question)) < min_question_chars:
                    reason = "question_too_short"
                elif example.answerable and not example.references:
                    reason = "empty_answer"
                elif not example.answerable and example.answer:
                    reason = "unanswerable_record_has_answer"
                elif not _is_grounded(example, document):
                    reason = "answer_not_grounded_in_document"
                elif example.topic != document.topic:
                    reason = "document_topic_mismatch"

            bucket = _bucket(example)
            if not reason and bucket not in accepted:
                reason = "unsupported_output_bucket"
            if not reason:
                normalized_question = normalize_answer(example.question)
                if any(
                    normalize_answer(item.question) == normalized_question
                    for item in seen_questions[bucket]
                ):
                    reason = "exact_duplicate_question"
                elif any(
                    jaccard_similarity(example.question, item.question) >= near_duplicate_threshold
                    for item in seen_questions[bucket]
                ):
                    reason = "near_duplicate_question"
            if reason:
                rejected.append({"id": row_id, "reason": reason, "sample": row})
                continue
            accepted[bucket].append(example)
            seen_questions[bucket].append(example)
        except (TypeError, ValueError) as exc:
            rejected.append({"id": row_id, "reason": str(exc), "sample": row})

    write_jsonl(output / "documents.jsonl", sorted(documents, key=lambda item: item.doc_id))
    write_jsonl(output / "raw.jsonl", annotations)
    write_jsonl(
        output / "raw_train.jsonl",
        [row for row in annotations if row.get("purpose", "evaluation") == "train"],
    )
    for name, examples in accepted.items():
        write_jsonl(output / f"{name}.jsonl", sorted(examples, key=lambda item: item.id))
    write_jsonl(output / "rejected.jsonl", rejected)

    reasons = Counter(item["reason"] for item in rejected)
    report = {
        "raw_count": len(annotations),
        "clean_count": sum(len(items) for items in accepted.values()),
        "rejected_count": len(rejected),
        "counts_by_split": {name: len(items) for name, items in accepted.items()},
        "rejection_reasons": dict(sorted(reasons.items())),
        "near_duplicate_threshold": near_duplicate_threshold,
        "min_question_chars": min_question_chars,
        "grounding_rule": (
            "At least one normalized reference answer must occur in the source document."
        ),
    }
    write_json(output / "quality_report.json", report)
    output_hashes = {path.name: sha256_file(path) for path in sorted(output.glob("*.jsonl"))}
    manifest = {
        "dataset_version": "0.1.0",
        "source_license": "CC0-1.0",
        "inputs": {
            "documents": sha256_file(documents_path),
            "annotations": sha256_file(annotations_path),
        },
        "outputs": output_hashes,
    }
    write_json(output / "manifest.json", manifest)
    audit = audit_leakage(output)
    return {"quality": report, "leakage": audit, "output_dir": str(output)}
