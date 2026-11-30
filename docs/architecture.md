# Architecture

## Design goals

The repository optimizes for controlled comparisons rather than feature count. Each experiment arm differs only by adapter use and retrieval use. Configuration, data, prompts, and predictions are persisted so that a reported number can be traced back to concrete inputs.

## Components

```mermaid
flowchart TB
    subgraph Data
      D1[Document schema] --> D2[Grounding and quality filters]
      D3[QA annotation schema] --> D2
      D2 --> D4[Stable split buckets and deduplication]
      D4 --> D5[Group / exact / near / content leakage audit]
    end
    subgraph Training
      T1[train.jsonl only] --> T2[Shared prompt renderer]
      T2 --> T3[Prompt-masked causal LM loss]
      T3 --> T4[PEFT LoRA or QLoRA]
      T4 --> T5[Adapter + logs + hashes + cost]
    end
    subgraph Inference
      R1[documents.jsonl] --> R2[Deterministic BM25]
      M1[Base model] --> M2{Arm}
      T5 --> M2
      R2 --> M2
      M2 --> M3[Base / SFT / RAG / SFT+RAG]
    end
    subgraph Evaluation
      M3 --> E1[predictions.jsonl]
      E1 --> E2[Answer + refusal + retrieval metrics]
      E2 --> E3[Latency + token costs]
      E2 --> E4[Paired bootstrap + sample changes]
      E4 --> E5[Markdown / JSON failure reports]
    end
```

## Module boundaries

| Module | Responsibility | Does not do |
|---|---|---|
| `schemas.py` | Validate boundary records | Network or model I/O |
| `data.py` | Ground answers, filter, deduplicate, hash outputs | Randomly re-split source documents |
| `leakage.py` | Detect group, exact, near, and content overlap | Prove absence of pretraining leakage |
| `retrieval.py` | BM25 indexing and source-preserving context | Generate answers |
| `training.py` | SFT tokenization, answer-only loss, PEFT, custom-file isolation, provenance | Evaluate on test to select checkpoints |
| `backends.py` | Backend protocol and offline test double | Pretend extractive output is SFT |
| `hf_backend.py` | Optional HF/PEFT generation | Install packages implicitly |
| `metrics.py` | Deterministic per-sample and aggregate metrics | Claim semantic faithfulness |
| `evaluation.py` | Execute an arm and save artifacts | Select the best arm automatically |
| `report.py` | Paired comparison and failure analysis | Hide smoke-test status |

## Arm isolation

| Arm | Base model | LoRA adapter | BM25 context |
|---|---:|---:|---:|
| Base | yes | no | no |
| SFT | yes | yes | no |
| RAG | yes | no | yes |
| SFT+RAG | yes | yes | yes |

Configuration validation rejects an adapter on Base/RAG and rejects the offline backend for SFT arms. This is intentional guardrail logic, not just a documentation convention.

## Run artifacts

Each evaluation directory contains:

- `predictions.jsonl`: question, references, prediction, retrieved source IDs/scores, prompt hash, per-sample metrics, tokens, and latency;
- `failures.jsonl`: only unsuccessful rows with `failure_type`;
- `summary.json`: aggregate metrics and arm identity;
- `metadata.json`: resolved configuration, model/adapter, dataset/corpus SHA256, prompt/package versions, environment, and research-validity marker;
- `report.md`: human-readable metrics and every failure.

Comparisons additionally contain `comparison.json`, `comparison.md`, and `failure_cases.jsonl`. Runs require byte-identical evaluation data and identically ordered sample IDs before paired comparison.

## Training artifacts

Training writes the adapter and tokenizer plus:

- `training_summary.json`: complete config, data hashes, trainable parameter count, environment, measured wall time, and peak CUDA memory;
- `training_log.json`: Hugging Face Trainer history;
- `README.md`: generated adapter model card with limitations and provenance.

No monetary cost is inferred. Users must combine actual runtime with their provider and hourly price externally.
