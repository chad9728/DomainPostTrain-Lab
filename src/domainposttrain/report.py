"""Human-readable run and paired-comparison reports without fabricated results."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .io import read_jsonl, write_json, write_jsonl


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _number(value: Any, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (float, int)):
        return f"{value:.{digits}f}"
    return str(value)


def write_run_report(run_dir: str | Path) -> Path:
    directory = Path(run_dir)
    summary = _read(directory / "summary.json")
    metadata = _read(directory / "metadata.json")
    results = read_jsonl(directory / "predictions.jsonl")
    metrics = summary["metrics"]
    generation_latency = metrics["generation_latency_ms"]
    lines = [
        f"# Run report: {summary['name']}",
        "",
        f"- System: `{summary['system']}`",
        f"- Model: `{metadata['backend'].get('model_id', 'unknown')}`",
        f"- Dataset SHA256: `{metadata['dataset_sha256']}`",
        f"- Prompt version: `{metadata['prompt_version']}`",
        f"- Seed: `{summary['seed']}`",
        f"- Samples: **{metrics['n']}**",
        "",
    ]
    if not metadata["research_valid"]:
        lines.extend(
            [
                "> **Offline smoke test only.** This run does not use an LLM and cannot support "
                "claims about SFT or RAG effectiveness.",
                "",
            ]
        )
    if metrics["n"] < 30:
        lines.extend(
            ["> Small sample: report individual cases and avoid statistical generalization.", ""]
        )
    lines.extend(
        [
            "## Metrics",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Overall success | {_number(metrics['overall_success'])} |",
            f"| Exact match (answerable) | {_number(metrics['exact_match'])} |",
            f"| Token F1 (answerable) | {_number(metrics['token_f1'])} |",
            f"| General accuracy | {_number(metrics['general_accuracy'])} |",
            f"| Over-refusal rate | {_number(metrics['over_refusal_rate'])} |",
            f"| Unanswerable refusal rate | {_number(metrics['unanswerable_refusal_rate'])} |",
            f"| Unsupported answer rate | {_number(metrics['unsupported_answer_rate'])} |",
            f"| Retrieval Recall@K | {_number(metrics['retrieval_recall_at_k'])} |",
            f"| Grounded token precision | {_number(metrics['grounded_token_precision'])} |",
            f"| P50 generation latency (ms) | {_number(generation_latency['p50'], 2)} |",
            f"| P95 generation latency (ms) | {_number(generation_latency['p95'], 2)} |",
            f"| Output tokens/second | {_number(metrics['output_tokens_per_second'], 2)} |",
            "",
            "Metric definitions and their limitations are in `docs/evaluation.md`. "
            "Grounded token precision is lexical, not a semantic faithfulness judge.",
            "",
            "## Failure cases",
            "",
            "| ID | Type | Question | Prediction | References |",
            "|---|---|---|---|---|",
        ]
    )
    failures = [row for row in results if row["failure_type"]]
    if not failures:
        lines.append("| — | — | No failures in this run | — | — |")
    for row in failures:
        values = [
            row["id"],
            row["failure_type"],
            row["question"],
            row["prediction"],
            " / ".join(row["references"]) or "refusal expected",
        ]
        lines.append("| " + " | ".join(str(value).replace("|", "\\|") for value in values) + " |")
    destination = directory / "report.md"
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


def _bootstrap_delta(
    baseline: list[dict[str, Any]],
    treatment: list[dict[str, Any]],
    *,
    iterations: int = 1000,
    seed: int = 42,
) -> dict[str, float | int | None]:
    if len(baseline) != len(treatment) or not baseline:
        raise ValueError("Paired bootstrap requires equal, non-empty result lists")
    if iterations <= 0:
        raise ValueError("Bootstrap iterations must be positive")
    deltas = [
        float(b["task_success"]) - float(a["task_success"])
        for a, b in zip(baseline, treatment, strict=True)
    ]
    observed = sum(deltas) / len(deltas)
    generator = random.Random(seed)
    samples = []
    size = len(deltas)
    for _ in range(iterations):
        samples.append(sum(deltas[generator.randrange(size)] for _ in range(size)) / size)
    samples.sort()
    lower = samples[max(0, int(0.025 * iterations) - 1)]
    upper = samples[min(iterations - 1, int(0.975 * iterations))]
    return {
        "metric": "overall_success",
        "observed_delta": observed,
        "ci_95_low": lower,
        "ci_95_high": upper,
        "iterations": iterations,
        "note": "Paired bootstrap interval; not a proof of practical or causal significance.",
    }


def _controlled_differences(
    baseline: dict[str, Any], treatment: dict[str, Any]
) -> tuple[list[str], list[str]]:
    """Return hard mismatches and non-fatal provenance warnings for paired arms."""
    baseline_meta = baseline["metadata"]
    treatment_meta = treatment["metadata"]
    baseline_config = baseline_meta["config"]
    treatment_config = treatment_meta["config"]
    baseline_backend = baseline_meta["backend"]
    treatment_backend = treatment_meta["backend"]
    checks = {
        "model backend": (
            baseline_config["model"]["backend"],
            treatment_config["model"]["backend"],
        ),
        "base model": (
            baseline_config["model"]["model_name"],
            treatment_config["model"]["model_name"],
        ),
        "requested model revision": (
            baseline_config["model"].get("revision"),
            treatment_config["model"].get("revision"),
        ),
        "prompt version": (baseline_meta["prompt_version"], treatment_meta["prompt_version"]),
        "seed": (baseline_config["seed"], treatment_config["seed"]),
        "generation settings": (baseline_config["generation"], treatment_config["generation"]),
    }
    differences = [name for name, (left, right) in checks.items() if left != right]
    baseline_revision = baseline_backend.get("resolved_base_revision")
    treatment_revision = treatment_backend.get("resolved_base_revision")
    if baseline_revision and treatment_revision and baseline_revision != treatment_revision:
        differences.append("resolved base-model revision")
    rag_systems = {"rag", "sft_rag"}
    if baseline_config["system"] in rag_systems and treatment_config["system"] in rag_systems:
        if baseline_meta["corpus_sha256"] != treatment_meta["corpus_sha256"]:
            differences.append("RAG corpus hash")
        if baseline_config["retrieval"] != treatment_config["retrieval"]:
            differences.append("retrieval settings")

    warnings = []
    if baseline_revision != treatment_revision:
        warnings.append("resolved base-model revision is missing or differs")
    for field in ("dtype", "device"):
        if baseline_backend.get(field) != treatment_backend.get(field):
            warnings.append(f"{field} differs; inspect hardware/precision effects")
    if baseline_meta["dptl_version"] != treatment_meta["dptl_version"]:
        warnings.append("DomainPostTrain-Lab versions differ")
    if (
        baseline_config["system"] in {"sft", "sft_rag"}
        and treatment_config["system"] in {"sft", "sft_rag"}
        and baseline_config["model"]["adapter_path"] != treatment_config["model"]["adapter_path"]
    ):
        warnings.append("adapters differ; interpret this as an adapter ablation")
    return differences, warnings


def compare_runs(
    run_dirs: list[str | Path],
    output_dir: str | Path,
    *,
    baseline: str | None = None,
    bootstrap_iterations: int = 1000,
) -> dict[str, Any]:
    if len(run_dirs) < 2:
        raise ValueError("At least two runs are required for comparison")
    directories = [Path(path) for path in run_dirs]
    if baseline:
        matching = [path for path in directories if path.name == baseline]
        if len(matching) != 1:
            raise ValueError(f"Baseline must exactly match one run directory name: {baseline}")
        directories = [*matching, *[path for path in directories if path != matching[0]]]
    loaded = []
    for directory in directories:
        loaded.append(
            {
                "directory": directory,
                "summary": _read(directory / "summary.json"),
                "metadata": _read(directory / "metadata.json"),
                "results": read_jsonl(directory / "predictions.jsonl"),
            }
        )
    run_names = [run["summary"]["name"] for run in loaded]
    if len(set(run_names)) != len(run_names):
        raise ValueError("Compared runs must have unique names")
    reference_hash = loaded[0]["metadata"]["dataset_sha256"]
    reference_ids = [row["id"] for row in loaded[0]["results"]]
    control_warnings: list[str] = []
    for run in loaded[1:]:
        differences, warnings = _controlled_differences(loaded[0], run)
        if differences:
            name = run["summary"]["name"]
            raise ValueError(f"Run {name!r} differs in controlled fields: {', '.join(differences)}")
        control_warnings.extend(f"{run['summary']['name']}: {warning}" for warning in warnings)
        if run["metadata"]["dataset_sha256"] != reference_hash:
            raise ValueError("All compared runs must use byte-identical evaluation datasets")
        if [row["id"] for row in run["results"]] != reference_ids:
            raise ValueError("All compared runs must contain the same sample IDs in the same order")

    baseline_run = loaded[0]
    comparisons = []
    regressions: dict[str, Any] = {}
    all_failures = []
    for run in loaded:
        for row in run["results"]:
            if row["failure_type"]:
                all_failures.append(
                    {
                        "run_name": run["summary"]["name"],
                        "system": run["summary"]["system"],
                        **row,
                    }
                )
        if run is baseline_run:
            continue
        name = run["summary"]["name"]
        delta = _bootstrap_delta(
            baseline_run["results"], run["results"], iterations=bootstrap_iterations
        )
        comparisons.append(
            {
                "baseline": baseline_run["summary"]["name"],
                "treatment": name,
                "exact_match_delta": (
                    run["summary"]["metrics"]["exact_match"]
                    - baseline_run["summary"]["metrics"]["exact_match"]
                    if run["summary"]["metrics"]["exact_match"] is not None
                    and baseline_run["summary"]["metrics"]["exact_match"] is not None
                    else None
                ),
                "paired_bootstrap": delta,
            }
        )
        baseline_by_id = {row["id"]: row for row in baseline_run["results"]}
        changes = {"new_failures": [], "fixed": [], "persistent_failures": []}
        for row in run["results"]:
            before = baseline_by_id[row["id"]]
            if before["task_success"] and not row["task_success"]:
                changes["new_failures"].append(row["id"])
            elif not before["task_success"] and row["task_success"]:
                changes["fixed"].append(row["id"])
            elif not before["task_success"] and not row["task_success"]:
                changes["persistent_failures"].append(row["id"])
        regressions[name] = changes

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "baseline": baseline_run["summary"]["name"],
        "dataset_sha256": reference_hash,
        "runs": [
            {
                "name": run["summary"]["name"],
                "system": run["summary"]["system"],
                "path": str(run["directory"]),
                "research_valid": run["metadata"]["research_valid"],
                "metrics": run["summary"]["metrics"],
            }
            for run in loaded
        ],
        "comparisons": comparisons,
        "sample_changes": regressions,
        "control_warnings": control_warnings,
        "warnings": [
            "Only runs marked research_valid=true support model-training conclusions.",
            (
                "Inspect sample-level changes and confidence intervals; "
                "do not rely on mean scores alone."
            ),
            *control_warnings,
        ],
    }
    write_json(output / "comparison.json", report)
    write_jsonl(output / "failure_cases.jsonl", all_failures)

    lines = [
        "# Experiment comparison",
        "",
        f"Baseline: `{report['baseline']}`  ",
        f"Dataset SHA256: `{reference_hash}`",
        "",
        (
            "| Run | System | Valid research run | N | Exact match | Overall success | "
            "Token F1 | Unsupported answer | P95 latency ms |"
        ),
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    row_template = (
        "| {name} | {system} | {valid} | {n} | {em} | {success} | {f1} | {unsupported} | {p95} |"
    )
    for run in loaded:
        metrics = run["summary"]["metrics"]
        lines.append(
            row_template.format(
                name=run["summary"]["name"],
                system=run["summary"]["system"],
                valid=run["metadata"]["research_valid"],
                n=metrics["n"],
                em=_number(metrics["exact_match"]),
                success=_number(metrics["overall_success"]),
                f1=_number(metrics["token_f1"]),
                unsupported=_number(metrics["unsupported_answer_rate"]),
                p95=_number(metrics["generation_latency_ms"]["p95"], 2),
            )
        )
    lines.extend(["", "## Paired changes", ""])
    for comparison in comparisons:
        interval = comparison["paired_bootstrap"]
        lines.append(
            f"- **{comparison['treatment']} vs {comparison['baseline']}**: "
            f"overall success delta={_number(interval['observed_delta'])}, "
            f"paired bootstrap 95% interval=[{_number(interval['ci_95_low'])}, "
            f"{_number(interval['ci_95_high'])}]."
        )
    for name, changes in regressions.items():
        lines.extend(
            [
                "",
                f"### {name}",
                "",
                f"- New failures: {', '.join(changes['new_failures']) or 'none'}",
                f"- Fixed: {', '.join(changes['fixed']) or 'none'}",
                f"- Persistent failures: {', '.join(changes['persistent_failures']) or 'none'}",
            ]
        )
    if control_warnings:
        lines.extend(["", "## Provenance warnings", ""])
        lines.extend(f"- {warning}" for warning in control_warnings)
    if any(not run["metadata"]["research_valid"] for run in loaded):
        lines.extend(
            [
                "",
                (
                    "> At least one run is an offline smoke test. "
                    "This table is not evidence for model claims."
                ),
            ]
        )
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
