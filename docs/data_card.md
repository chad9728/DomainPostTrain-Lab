# Dataset card: Synthetic AQ Device Manual QA v0.1

## Summary

This original synthetic dataset supports software verification and controlled SFT/RAG examples. It describes fictional AQ100, AQ200, and AQ300 environmental devices. No real company, product, customer, employer document, or scraped text was used.

- Language: predominantly Simplified Chinese, with technical identifiers and units.
- Documents: 12 short structured manual entries.
- Raw annotations: 49.
- Clean annotations: 45: 15 train, 6 near-train, 6 validation, and 18 test.
- General-retention set: 8 separate original examples in `evals/general.jsonl`.
- License: CC0 1.0 for original documents and annotations.

## Motivation and intended use

The data makes training/evaluation code executable without relying on ambiguous redistribution rights. It is suitable for testing data pipelines, leakage checks, retrieval, answer/refusal metrics, and report generation. It is not large or diverse enough to establish generally applicable SFT/RAG conclusions.

## Source and construction

All text and annotations were authored specifically for this repository. Each document contains short `field：value` statements. Each answerable annotation is accepted only when at least one normalized reference occurs in its source document. `acceptable_answers` can hold equivalent surface forms; it is not a second source document identifier.

Four intentionally defective raw annotations exercise quality filters: an exact duplicate, a near duplicate, an ungrounded answer, and a too-short question. They remain in `raw_train.jsonl` for the raw-data ablation and are removed from `train.jsonl`.

## Splits

| Bucket | Count | Document access | Intended use |
|---|---:|---|---|
| Train | 15 | AQ100/AQ200 training docs only | SFT |
| Near-train | 6 | Same document groups as train, new questions | In-domain/near generalization evaluation |
| Validation | 6 | Disjoint AQ100/AQ200 validation docs | Configuration selection |
| Test | 18 | Disjoint AQ300 docs | Final held-out evaluation |
| General | 8 | No domain document | Sample-level capability retention |

Fifteen test rows are answerable; three are explicitly unanswerable because the requested attribute is absent from the associated document. The RAG corpus contains all document groups by design: it evaluates open-book retrieval over a maintained knowledge base. This is different from SFT exposure and must be disclosed when interpreting RAG results.

## Quality and leakage checks

- Required IDs, fields, split, purpose, topic, and answerability types;
- Non-empty question and answer rules;
- Answer-to-source normalized substring grounding;
- Exact and character-3-gram near-duplicate filtering within each output bucket;
- Train/evaluation document-group and normalized document-content overlap checks;
- Validation↔test document-group, content, exact-question, and near-question checks;
- Exact and near question overlap reports across train and evaluation;
- Deterministic output ordering and SHA256 manifest.

The near-train bucket intentionally reuses train documents, so group overlap is not flagged there. Exact duplicate questions are still critical. `fail_on_near` can elevate held-out near-question findings to critical.

## Schema

See `evals/README.md` for JSONL examples. `purpose=train` is valid only on the train split; `purpose=near_train` is valid only on train document groups; held-out validation/test records use `purpose=evaluation`.

## Limitations and bias

- Tiny sample and templated language produce unstable or misleading aggregate percentages.
- Structured field-value text makes extractive QA easier than natural manuals.
- One domain and one language cannot demonstrate broad multilingual or cross-domain performance.
- Document-level audit cannot detect semantic paraphrase leakage or base-model pretraining exposure.
- Unanswerable examples test absence in a small corpus, not real-world unknowability.
- The general set is a smoke probe, not a replacement for established capability benchmarks.

## Maintenance

Changes to source documents or annotations require rebuilding `data/processed`, reviewing `quality_report.json` and `leakage_report.json`, updating this card, and treating previous test results as belonging to a different dataset hash.
