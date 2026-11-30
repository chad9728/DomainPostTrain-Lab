<div align="center">
  <img src="docs/assets/dptl-banner.png" alt="DomainPostTrain-Lab: controlled SFT, RAG, and SFT+RAG experiments" width="100%">

  <p>
    <a href="https://github.com/chad9728/DomainPostTrain-Lab/actions/workflows/ci.yml"><img src="https://github.com/chad9728/DomainPostTrain-Lab/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
    <a href="LICENSE"><img src="https://img.shields.io/badge/Code-Apache--2.0-22C55E?style=flat-square" alt="Apache 2.0"></a>
    <img src="https://img.shields.io/badge/Offline_demo-No_GPU-0EA5E9?style=flat-square" alt="Offline demo, no GPU">
  </p>

  <p>
    <a href="#quick-start">Quick Start</a> ·
    <a href="#four-controlled-systems">Four Systems</a> ·
    <a href="#experiment-matrix">Experiments</a> ·
    <a href="docs/architecture.md">Architecture</a> ·
    <a href="docs/results.md">Results</a> ·
    <a href="README.zh-CN.md"><strong>简体中文</strong></a>
  </p>
</div>

## Should you fine-tune, retrieve—or do both?

**DomainPostTrain-Lab is a reproducible experiment kit for comparing Base, SFT, RAG, and SFT+RAG on domain question answering—with leakage checks, cost tracking, and sample-level failure analysis built in.**

It is not another LoRA notebook. The repository turns an ambiguous “let's fine-tune it” into an explicit experimental contract: isolated documents, controlled arms, fixed evaluation data, auditable artifacts, and no prefilled benchmark claims.

> [!IMPORTANT]
> **v0.1 research code:** the offline software loop and remote CI pass. Real-model scores remain pending; the bundled 12-document fictional corpus tests the workflow and is not a broad benchmark.

## Built for trustworthy comparisons

| Clean data boundaries | Controlled model experiments | Evidence beyond averages |
|---|---|---|
| Document-grouped splits<br>Exact and near-duplicate checks<br>Grounding and content-leakage audits | LoRA and QLoRA with PEFT<br>Shared prompts and generation settings<br>Near-train, held-out, and general sets | Predictions and failure cases<br>Paired bootstrap intervals<br>Latency, tokens, training time, and memory |

**The goal is not to make one method win. It is to make the comparison believable.**

## Quick start

**Python 3.10+ · No GPU · No model download**

```bash
python3 -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e '.[dev]'
bash examples/run_offline.sh          # Windows: see examples/README.md
```

The script builds the dataset, rejects four intentional defects, audits leakage, evaluates offline Base and RAG, and writes a paired report to `runs/offline-comparison/comparison.md`.

| Deterministic sample data | Clean examples | Intentional rejects | Held-out test |
|---:|---:|---:|---:|
| 49 raw annotations | 45 | 4 | 18 |

Try one source-grounded retrieval answer:

```bash
dptl ask \
  --config configs/experiments/offline_rag.yaml \
  --question 'AQ300 的防护等级是多少？' \
  --show-context
```

> [!NOTE]
> The `extractive` backend is a transparent software test double, not an LLM. Its reports always contain `research_valid=false` and cannot support model-quality claims.

## Four controlled systems

| System | Domain knowledge source | Training cost | Primary question |
|---|---|---|---|
| **Base** | Pretrained weights only | None | What does the untouched model already know? |
| **SFT** | LoRA adapter trained on clean examples | Training required | Does domain supervision generalize? |
| **RAG** | BM25 context from the document corpus | No adapter training | Does external evidence close the knowledge gap? |
| **SFT+RAG** | Adapter plus retrieved context | Training and retrieval | Are the methods complementary in this setup? |

```mermaid
flowchart LR
    A[Documents + annotations] --> B[Clean · split · audit]
    M[Base HF model] --> C{Controlled arm}
    B --> C
    B --> S[LoRA / QLoRA adapter]
    B --> R[BM25 corpus]
    S --> C
    R --> C
    C --> D[Base / SFT / RAG / SFT+RAG]
    D --> E[Predictions + failures]
    E --> F[Metrics · costs · paired comparisons]
```

See [component boundaries and artifact schemas](docs/architecture.md) for implementation details.

## Experiment matrix

| Research question | Controlled comparison | Selection / evaluation rule |
|---|---|---|
| Does data cleaning help? | `lora_r8_raw` vs `lora_r8_clean` | Select on validation, then freeze test |
| Which LoRA capacity? | rank/alpha 8/16 vs 16/32 | Validation only |
| SFT, RAG, or both? | Base / SFT / RAG / SFT+RAG | Same held-out test and generation settings |
| Memorization or generalization? | Near-train vs held-out questions | Separate paired reports |
| Capability regression? | Base vs SFT without retrieval | `evals/general.jsonl` |
| Refusal and hallucination proxy? | All domain arms | Three unanswerable test cases |
| What does improvement cost? | Training summaries + runtime measurements | Actual measurements only |

The complete protocol is in [docs/evaluation.md](docs/evaluation.md). [docs/results.md](docs/results.md) is an explicit results ledger—not a marketing table populated before training.

## Real LoRA / QLoRA training

```bash
pip install -e '.[train]'

# Select configurations on validation—not held-out test.
dptl train --config configs/training/lora_r8_clean.yaml
dptl train --config configs/training/lora_r16_clean.yaml

# After selection, run the frozen matrix.
ADAPTER="$PWD/artifacts/lora-r8-clean" bash examples/run_matrix.sh
```

Additional ablations:

```bash
dptl train --config configs/training/lora_r8_raw.yaml
dptl train --config configs/training/lora_r8_qlora.yaml
```

The default configuration names `Qwen/Qwen2.5-0.5B-Instruct` as a replaceable base model. No third-party weights are bundled. Check the base model's license and pin `revision` to an immutable commit before a research release.

Training masks prompt tokens with `-100`, preserves answer+EOS loss, refuses answer truncation, rejects contaminated custom train/eval files, and saves tokenizer files, logs, provenance, and a generated model card.

<details>
<summary><strong>Hardware and precision notes</strong></summary>

- QLoRA requires Linux, CUDA, and a working bitsandbytes installation.
- Supplied training YAMLs use `fp16: true` for CUDA. For CPU or Apple Silicon/MPS experiments, use ordinary LoRA and set `fp16: false` after confirming model/PyTorch support.
- Inference `device: auto` selects CUDA when available and CPU otherwise. MPS is not auto-selected or claimed as tested.
- Heavy model downloads and GPU training are intentionally outside pull-request CI.

</details>

## What every run preserves

```text
predictions.jsonl       raw answers, retrieved sources, per-sample status
failures.jsonl          wrong answers, retrieval misses, refusal failures
metadata.json           model/revision, prompt, seed, data hashes, environment
summary.json            deterministic metrics, latency, and token counts
report.md               readable single-run report
```

Comparisons additionally verify controlled metadata and write `comparison.md`, paired intervals, changed cases, and provenance warnings.

<details>
<summary><strong>CLI reference</strong></summary>

```bash
dptl build-data
dptl audit-data --fail-on-near

dptl evaluate --config configs/experiments/base.yaml --output runs/base
dptl evaluate --config configs/experiments/sft.yaml --output runs/sft
dptl evaluate --config configs/experiments/rag.yaml --output runs/rag
dptl evaluate --config configs/experiments/sft_rag.yaml --output runs/sft-rag

dptl compare \
  --runs runs/base runs/sft runs/rag runs/sft-rag \
  --baseline base --output runs/comparison
```

Base/RAG arms reject adapter paths, preventing accidental control-arm contamination.

</details>

<details>
<summary><strong>Repository layout</strong></summary>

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

</details>

## Documentation

| Guide | What it covers |
|---|---|
| [Architecture](docs/architecture.md) | Module boundaries, data flow, and artifacts |
| [Evaluation protocol](docs/evaluation.md) | Metrics, paired comparisons, and selection rules |
| [Data card](docs/data_card.md) | Dataset construction, quality, and licensing |
| [Model card](docs/model_card.md) | Intended use, provenance, and release checklist |
| [Technical decision framework](docs/technical_report.md) | How to reason about SFT vs RAG trade-offs |
| [Limitations](docs/limitations.md) | Metric, data, hardware, and interpretation boundaries |
| [Roadmap](docs/roadmap.md) | Scope beyond v0.1 |

## Development

```bash
pip install -e '.[dev]'
ruff check .
pytest -q
pytest --cov=domainposttrain --cov-report=term-missing
python -m build
```

GitHub Actions checks lint, tests, deterministic data regeneration, the offline integration loop, and package builds. Contributions and reproducibility reports are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Limitations and licenses

The bundled corpus is tiny and fictional; BM25 is a controlled sparse baseline; lexical grounding and refusal detection are proxies; eight general examples are not a broad capability benchmark. DPO, distributed training, and production deployment are outside v0.1. Read [all limitations](docs/limitations.md) before interpreting results.

- **Code:** [Apache License 2.0](LICENSE)
- **Original documents and annotations:** [CC0 1.0](data/LICENSE.md) · [Sources](data/SOURCES.md)
- **Documentation:** [CC BY 4.0](docs/LICENSE.md)
- **Models and adapters:** no third-party weights included; base-model terms still apply

Never commit private employer data, secrets, private model outputs, or unlicensed scraped documents. See [SECURITY.md](SECURITY.md).
