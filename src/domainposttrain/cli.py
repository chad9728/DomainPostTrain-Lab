"""Command-line interface for the complete experiment lifecycle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .backends import create_backend
from .config import ExperimentConfig
from .data import build_dataset
from .evaluation import run_evaluation
from .io import read_jsonl
from .leakage import audit_leakage
from .prompts import GenerationRequest
from .report import compare_runs
from .retrieval import BM25Retriever, format_context
from .schemas import Document
from .training import train


def _json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dptl",
        description="Reproducible SFT, RAG, and SFT+RAG experiments for small domain models.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build-data", help="Clean, split, and audit source annotations")
    build.add_argument("--documents", default="data/source/documents.jsonl")
    build.add_argument("--annotations", default="data/source/annotations.jsonl")
    build.add_argument("--output", default="data/processed")
    build.add_argument("--near-duplicate-threshold", type=float, default=0.90)

    audit = commands.add_parser("audit-data", help="Re-run train/evaluation leakage checks")
    audit.add_argument("--data-dir", default="data/processed")
    audit.add_argument("--near-threshold", type=float, default=0.90)
    audit.add_argument("--fail-on-near", action="store_true")

    train_parser = commands.add_parser("train", help="Train a LoRA/QLoRA adapter")
    train_parser.add_argument("--config", required=True)

    evaluate = commands.add_parser("evaluate", help="Evaluate one experiment arm")
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--dataset", help="Override the evaluation dataset; recorded in metadata")
    evaluate.add_argument("--adapter-path", help="Override the LoRA adapter; recorded in metadata")
    evaluate.add_argument("--name", help="Override the run name")
    evaluate.add_argument("--overwrite", action="store_true")

    compare = commands.add_parser("compare", help="Compare paired runs and analyze failures")
    compare.add_argument("--runs", nargs="+", required=True)
    compare.add_argument("--output", required=True)
    compare.add_argument("--baseline", help="Run directory basename; defaults to the first run")
    compare.add_argument("--bootstrap-iterations", type=int, default=1000)

    ask = commands.add_parser("ask", help="Run one question through a configured system")
    ask.add_argument("--config", required=True)
    ask.add_argument("--question", required=True)
    ask.add_argument("--show-context", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "build-data":
            result = build_dataset(
                args.documents,
                args.annotations,
                args.output,
                near_duplicate_threshold=args.near_duplicate_threshold,
            )
            _json(result)
            return 0 if result["leakage"]["passed"] else 1
        if args.command == "audit-data":
            result = audit_leakage(
                args.data_dir,
                near_threshold=args.near_threshold,
                fail_on_near=args.fail_on_near,
            )
            _json(result)
            return 0 if result["passed"] else 1
        if args.command == "train":
            train(args.config)
            return 0
        if args.command == "evaluate":
            config = ExperimentConfig.from_yaml(args.config)
            if args.dataset:
                config.dataset = str(Path(args.dataset).expanduser().resolve())
            if args.adapter_path:
                config.model.adapter_path = str(Path(args.adapter_path).expanduser().resolve())
            if args.name:
                config.name = args.name
            config.__post_init__()
            summary = run_evaluation(config, args.output, overwrite=args.overwrite)
            _json(summary)
            return 0
        if args.command == "compare":
            if args.bootstrap_iterations <= 0:
                raise ValueError("bootstrap-iterations must be positive")
            result = compare_runs(
                args.runs,
                args.output,
                baseline=args.baseline,
                bootstrap_iterations=args.bootstrap_iterations,
            )
            _json(result)
            return 0
        if args.command == "ask":
            config = ExperimentConfig.from_yaml(args.config)
            backend = create_backend(config.model)
            hits = []
            context = ""
            if config.uses_rag:
                documents = [Document.from_dict(row) for row in read_jsonl(config.corpus or "")]
                retriever = BM25Retriever(documents, k1=config.retrieval.k1, b=config.retrieval.b)
                hits = retriever.search(args.question, top_k=config.retrieval.top_k)
                context = format_context(hits)
            generated = backend.generate(
                GenerationRequest(question=args.question, context=context),
                max_new_tokens=config.generation.max_new_tokens,
                temperature=config.generation.temperature,
                seed=config.seed,
            )
            if args.show_context and context:
                print(f"--- Retrieved context ---\n{context}\n-------------------------")
            _json(
                {
                    "answer": generated.text,
                    "sources": [hit.doc_id for hit in hits],
                    "model_id": generated.model_id,
                    "research_valid": backend.describe().get("research_valid", False),
                }
            )
            return 0
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    raise AssertionError(f"Unhandled command: {args.command}")


def entrypoint() -> None:
    sys.exit(main())


if __name__ == "__main__":
    main()
