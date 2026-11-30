"""Run one Base/SFT/RAG/SFT+RAG arm and persist auditable artifacts."""

from __future__ import annotations

import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .backends import create_backend
from .config import ExperimentConfig
from .io import read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from .metrics import (
    aggregate_results,
    best_answer_recall,
    best_token_f1,
    exact_match,
    grounded_token_precision,
)
from .prompts import PROMPT_VERSION, GenerationRequest
from .retrieval import BM25Retriever, format_context, hits_to_dict
from .schemas import Document, QAExample
from .text import is_refusal
from .training import _git_commit


def _failure_type(row: dict[str, Any]) -> str:
    if row["task_success"]:
        return ""
    if not row["answerable"]:
        return "unsupported_answer"
    if row["refused"]:
        return "over_refusal"
    if row["task"] == "general":
        return "general_capability_error"
    if row["retrieval_performed"] and not row["retrieval_relevant"]:
        return "retrieval_miss"
    return "wrong_answer"


def _evaluate_row(
    example: QAExample,
    prediction: str,
    *,
    hits: list[dict[str, str | float]],
    context: str,
    retrieval_performed: bool,
    retrieval_ms: float,
    generation_ms: float,
    input_tokens: int,
    output_tokens: int,
    prompt_sha256: str,
) -> dict[str, Any]:
    references = example.references
    match = exact_match(prediction, references) if example.answerable else None
    refused = is_refusal(prediction)
    retrieval_relevant = any(hit["doc_id"] == example.doc_id for hit in hits)
    task_success = refused if not example.answerable else bool(match)
    row = {
        "id": example.id,
        "question": example.question,
        "doc_id": example.doc_id,
        "split": example.split,
        "purpose": example.purpose,
        "evaluation_scope": example.evaluation_scope,
        "task": example.task,
        "difficulty": example.difficulty,
        "answerable": example.answerable,
        "references": references,
        "prediction": prediction,
        "refused": refused,
        "task_success": task_success,
        "exact_match": match,
        "token_f1": best_token_f1(prediction, references) if example.answerable else None,
        "answer_recall": best_answer_recall(prediction, references) if example.answerable else None,
        "grounded_token_precision": (
            grounded_token_precision(prediction, context) if context else None
        ),
        "retrieval_performed": retrieval_performed,
        "retrieval_relevant": retrieval_relevant if retrieval_performed else None,
        "retrieved_documents": hits,
        "retrieval_ms": retrieval_ms,
        "generation_ms": generation_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "prompt_sha256": prompt_sha256,
    }
    row["failure_type"] = _failure_type(row)
    return row


def run_evaluation(
    config: ExperimentConfig,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Refusing to overwrite non-empty run directory: {output}")
        for name in (
            "predictions.jsonl",
            "summary.json",
            "metadata.json",
            "report.md",
            "failures.jsonl",
        ):
            path = output / name
            if path.exists():
                path.unlink()
    output.mkdir(parents=True, exist_ok=True)
    examples = [QAExample.from_dict(row) for row in read_jsonl(config.dataset)]
    if not examples:
        raise ValueError("Evaluation dataset is empty")
    if len({example.id for example in examples}) != len(examples):
        raise ValueError("Evaluation sample IDs must be unique")
    for example in examples:
        if example.answerable and not example.references:
            raise ValueError(f"{example.id}: answerable evaluation row has no reference")

    random.seed(config.seed)
    backend = create_backend(config.model)
    retriever = None
    if config.uses_rag:
        documents = [Document.from_dict(row) for row in read_jsonl(config.corpus or "")]
        retriever = BM25Retriever(documents, k1=config.retrieval.k1, b=config.retrieval.b)

    results: list[dict[str, Any]] = []
    for example in examples:
        hits = []
        context = ""
        retrieval_started = time.perf_counter()
        if retriever is not None:
            found = retriever.search(example.question, top_k=config.retrieval.top_k)
            hits = hits_to_dict(found)
            context = format_context(found)
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        request = GenerationRequest(question=example.question, context=context)
        prompt_hash = sha256_text(
            json.dumps(request.messages(), ensure_ascii=False, sort_keys=True)
        )
        generation_started = time.perf_counter()
        generated = backend.generate(
            request,
            max_new_tokens=config.generation.max_new_tokens,
            temperature=config.generation.temperature,
            seed=config.seed,
        )
        generation_ms = (time.perf_counter() - generation_started) * 1000
        results.append(
            _evaluate_row(
                example,
                generated.text,
                hits=hits,
                context=context,
                retrieval_performed=config.uses_rag,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                input_tokens=generated.input_tokens,
                output_tokens=generated.output_tokens,
                prompt_sha256=prompt_hash,
            )
        )

    metrics = aggregate_results(results)
    summary = {
        "name": config.name,
        "system": config.system,
        "seed": config.seed,
        "metrics": metrics,
    }
    backend_description = backend.describe()
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dptl_version": __version__,
        "prompt_version": PROMPT_VERSION,
        "git_commit": _git_commit(),
        "config": config.to_dict(),
        "dataset_sha256": sha256_file(config.dataset),
        "corpus_sha256": sha256_file(config.corpus) if config.corpus else None,
        "backend": backend_description,
        "research_valid": backend_description.get("research_valid", False),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "cost": {
            "monetary_cost": None,
            "note": (
                "Measured latency and tokens are reported; monetary cost requires external pricing."
            ),
        },
    }
    write_jsonl(output / "predictions.jsonl", results)
    write_jsonl(output / "failures.jsonl", [row for row in results if row["failure_type"]])
    write_json(output / "summary.json", summary)
    write_json(output / "metadata.json", metadata)
    from .report import write_run_report

    write_run_report(output)
    return summary
