# DomainPostTrain-Lab

[简体中文](README.zh-CN.md) · English

**A reproducible experiment kit for answering one narrow question: when do SFT, RAG, and SFT+RAG help domain question answering with small language models—and what do they cost?**

This is not another LoRA notebook. It provides document-grouped data, contamination checks, real PEFT training, deterministic retrieval and metrics, four controlled systems, general-capability retention tests, cost metadata, and sample-level failure reports.

> **Status: v0.1 research code.** The offline loop is tested. No real-model score or improvement is claimed in this repository until the published commands have been run and the resulting artifacts reviewed. The included 12-document synthetic corpus validates the workflow; it is too small for broad research conclusions.

## Why this project

Domain QA comparisons often mix train/test documents, select hyperparameters on the test set, or report only one average score. DomainPostTrain-Lab makes the experimental contract explicit:

- **Document-disjoint evaluation:** validation and test documents never overlap SFT documents.
- **Four controlled arms:** Base, SFT, RAG, and SFT+RAG share generation and evaluation settings.
- **Required ablations:** raw vs cleaned data, two LoRA configurations, near-train vs held-out questions, and general-capability retention.
- **Failure-aware metrics:** exact match and token F1 are separated from over-refusal, unsupported answers, retrieval misses, and general errors.
- **Auditable provenance:** prompts, model/adapter paths, data hashes, seeds, dependency versions, latency, token counts, training time, and peak CUDA memory are recorded.
- **No fabricated certainty:** deterministic checks come first; lexical grounding is explicitly a proxy, and paired bootstrap intervals are not presented as causal proof.

## System architecture

```mermaid
flowchart LR
    A[Original JSONL documents + annotations] --> B[Grounding, cleaning and deduplication]
    B --> C[Document-group train / validation / test]
    C --> D[Leakage audit]
    C --> E[LoRA / QLoRA SFT]
    C --> F[BM25 corpus]
    G[Base HF model] --> H{Experiment arm}
    E --> H
    F --> H
    H --> I[Base / SFT / RAG / SFT+RAG predictions]
    I --> J[Deterministic metrics + latency + tokens]
    J --> K[Paired comparison + failure cases]
```

See [docs/architecture.md](docs/architecture.md) for component boundaries and artifact schemas.

## Quick start: offline in 10 minutes

Requires Python 3.10+ and pip. No GPU or model download is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e '.[dev]'
bash examples/run_offline.sh          # Windows: run the commands in examples/README.md
```

The script will:

1. build 15 train, 6 near-train, 6 validation, and 18 held-out test examples from 49 raw annotations;
2. reject four intentionally defective annotations and run leakage checks;
3. evaluate offline Base and RAG arms;
4. write `runs/offline-comparison/comparison.md`, per-run reports, predictions, and failure cases.

The `extractive` backend is only a transparent software test double. Reports from it always contain `research_valid=false` and **cannot support claims about SFT or LLM quality**.

Try one retrieved answer:

```bash
dptl ask \
  --config configs/experiments/offline_rag.yaml \
  --question 'AQ300 的防护等级是多少？' \
  --show-context
```

## Real LoRA/QLoRA training

Install a PyTorch build appropriate for your machine, then the training extras. QLoRA currently requires Linux, CUDA, and bitsandbytes; LoRA inference/training can run wherever the selected model and PyTorch backend are supported.

**Hardware note:** the supplied training YAMLs set `fp16: true` for CUDA. For CPU or Apple Silicon/MPS experiments, use ordinary LoRA and set `fp16: false` after confirming your PyTorch/model support. QLoRA remains CUDA-only. Inference `device: auto` currently selects CUDA when available and CPU otherwise; MPS is not auto-selected or claimed as tested. Pin `revision` to an immutable base-model commit for a research release.

```bash
pip install -e '.[train]'

# Configuration selection uses validation data, not the held-out test set.
dptl train --config configs/training/lora_r8_clean.yaml
dptl train --config configs/training/lora_r16_clean.yaml

# After choosing an adapter on validation, run the frozen test matrix.
ADAPTER="$PWD/artifacts/lora-r8-clean" bash examples/run_matrix.sh
```

The default configuration names `Qwen/Qwen2.5-0.5B-Instruct` as a replaceable base model. Model access and hardware are not bundled. Check the base model's current license and usage terms before downloading or redistributing any weights.

For the raw-data and QLoRA ablations:

```bash
dptl train --config configs/training/lora_r8_raw.yaml
dptl train --config configs/training/lora_r8_qlora.yaml
```

Training refuses non-empty output directories unless resuming, rejects test/near-train records in the SFT file, masks prompt tokens with `-100`, and refuses to truncate answers. Each adapter directory contains `training_summary.json`, `training_log.json`, tokenizer files, and a generated model card.

## Experiment matrix

| Question | Controlled comparison | Data |
|---|---|---|
| Does cleaning help? | `lora_r8_raw` vs `lora_r8_clean` | validation first, then frozen test |
| Which LoRA setting? | rank/alpha 8/16 vs 16/32 | validation |
| SFT, RAG, or both? | Base / SFT / RAG / SFT+RAG | held-out test |
| Memorization or generalization? | Base vs SFT on near-train and held-out sets | paired, separate reports |
| Capability regression? | Base vs SFT without retrieval | `evals/general.jsonl` |
| Refusal and hallucination proxy? | all domain arms | three unanswerable test cases |
| Cost? | training summaries + per-run token/latency metrics | actual measurements only |

Detailed commands and analysis rules are in [docs/evaluation.md](docs/evaluation.md). [docs/results.md](docs/results.md) is an explicit results ledger, not a pre-filled marketing table.

## CLI

```bash
dptl build-data                 # clean, split, hash, and audit the bundled source
# inspect data/processed/quality_report.json and leakage_report.json
dptl audit-data --fail-on-near # stricter held-out near-duplicate gate

dptl evaluate --config configs/experiments/base.yaml --output runs/base
dptl evaluate --config configs/experiments/sft.yaml --output runs/sft
dptl evaluate --config configs/experiments/rag.yaml --output runs/rag
dptl evaluate --config configs/experiments/sft_rag.yaml --output runs/sft-rag

dptl compare \
  --runs runs/base runs/sft runs/rag runs/sft-rag \
  --baseline base --output runs/comparison
```

Evaluation overrides such as `--dataset` and `--adapter-path` are resolved into the saved run metadata. A Base/RAG arm is rejected if an adapter is supplied, preventing accidental control-arm contamination.

## Repository layout

```text
src/domainposttrain/       data, retrieval, training, inference, metrics, reports, CLI
configs/training/          clean/raw data, LoRA r8/r16, and QLoRA configurations
configs/experiments/       offline smoke and four real-model experiment arms
data/source/               original documents and annotations (CC0)
data/processed/            deterministic clean data, manifests, and audit reports
evals/                     general-retention set and schema guide
examples/                  offline loop, training, and complete matrix scripts
tests/                     unit and integration tests
docs/                      architecture, evaluation, data/model cards, limitations
artifacts/                 local adapters (ignored)
runs/                      local evaluation artifacts (ignored)
```

## Development and CI

```bash
pip install -e '.[dev]'
ruff check .
pytest -q
pytest --cov=domainposttrain --cov-report=term-missing
python -m build
```

GitHub Actions runs lint, tests, deterministic data regeneration, the offline integration loop, and package build. Heavy model downloads and GPU training are intentionally not part of pull-request CI.

## Limitations

- The bundled dataset is a tiny, original, synthetic manual corpus for reproducibility tests—not a benchmark for broad domain claims.
- BM25 is a controlled sparse retriever; no claim is made about dense or hybrid retrieval.
- Exact/F1, refusal-string detection, and lexical groundedness cannot replace human semantic review.
- Eight general examples can reveal sample-level regressions but cannot measure broad capability retention.
- DPO, preference optimization, distributed training, and production deployment are outside v0.1.

Read [docs/limitations.md](docs/limitations.md) and the [technical decision framework](docs/technical_report.md) before drawing conclusions.

## Licenses and provenance

- **Code:** [Apache License 2.0](LICENSE).
- **Original documents and annotations:** [CC0 1.0](data/LICENSE.md); see [data/SOURCES.md](data/SOURCES.md).
- **Project documentation:** [CC BY 4.0](docs/LICENSE.md).
- **Models and adapters:** no third-party weights are included. Each trained adapter records its base model; the base model license still applies.

Private employer data, secrets, model outputs, and unlicensed scraped documents must not be committed. See [SECURITY.md](SECURITY.md) and [CONTRIBUTING.md](CONTRIBUTING.md).
