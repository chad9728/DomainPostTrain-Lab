# Evaluation protocol

## 1. Freeze the experiment contract

Before a real run, record the base-model revision you used, hardware, dependency lock or environment export, selected configuration, and any prompt changes. The supplied configs use seed 42 and temperature 0. Greedy decoding reduces sampling variance but does not guarantee bit-identical results across GPU kernels or library versions.

Use `data/processed/validation.jsonl` for configuration selection. Do not choose LoRA rank, checkpoint, prompt, or retrieval `top_k` by looking at `test.jsonl` and then present the same test as untouched.

## 2. Required checks

```bash
dptl build-data
dptl audit-data
# Optional stricter gate for held-out near duplicates:
dptl audit-data --fail-on-near
```

`passed=true` means no registered critical check failed. It does not rule out semantic paraphrases, benchmark contamination in a pretrained base model, or license problems.

## 3. Data-quality and LoRA ablations

Train the raw-data, clean-data, and second-LoRA arms:

```bash
dptl train --config configs/training/lora_r8_raw.yaml
dptl train --config configs/training/lora_r8_clean.yaml
dptl train --config configs/training/lora_r16_clean.yaml
```

Compare candidate adapters on validation before touching test. For example:

```bash
dptl evaluate --config configs/experiments/sft.yaml \
  --dataset data/processed/validation.jsonl \
  --adapter-path "$PWD/artifacts/lora-r8-clean" \
  --name sft-r8-validation --output runs/validation/sft-r8

dptl evaluate --config configs/experiments/sft.yaml \
  --dataset data/processed/validation.jsonl \
  --adapter-path "$PWD/artifacts/lora-r16-clean" \
  --name sft-r16-validation --output runs/validation/sft-r16

dptl compare --runs runs/validation/sft-r8 runs/validation/sft-r16 \
  --output runs/validation/r8-vs-r16
```

Repeat the same controlled procedure for raw vs clean. Report training tokens and time alongside quality; the raw set intentionally has different sample count, so equal-epoch comparisons are not equal-update comparisons. If update parity is desired, add a fixed-step configuration and disclose the change.

## 4. Four-arm held-out comparison

After selection, either set `ADAPTER` and run `bash examples/run_matrix.sh`, or run:

```bash
dptl evaluate --config configs/experiments/base.yaml --output runs/test/base
dptl evaluate --config configs/experiments/sft.yaml --output runs/test/sft
dptl evaluate --config configs/experiments/rag.yaml --output runs/test/rag
dptl evaluate --config configs/experiments/sft_rag.yaml --output runs/test/sft-rag

dptl compare --runs runs/test/base runs/test/sft runs/test/rag runs/test/sft-rag \
  --baseline base --output runs/test/comparison
```

The four configs share seed, maximum new tokens, and temperature. RAG arms share BM25 parameters and corpus hash. Base/RAG cannot load an adapter.

## 5. Near-train and general retention

```bash
dptl evaluate --config configs/experiments/base.yaml \
  --dataset data/processed/near_train.jsonl --name base-near --output runs/near/base
dptl evaluate --config configs/experiments/sft.yaml \
  --dataset data/processed/near_train.jsonl --name sft-near --output runs/near/sft
dptl compare --runs runs/near/base runs/near/sft --output runs/near/comparison

dptl evaluate --config configs/experiments/base.yaml \
  --dataset evals/general.jsonl --name base-general --output runs/general/base
dptl evaluate --config configs/experiments/sft.yaml \
  --dataset evals/general.jsonl --name sft-general --output runs/general/sft
dptl compare --runs runs/general/base runs/general/sft --output runs/general/comparison
```

Near-train examples deliberately reuse training document groups but not exact training questions. They are an in-domain condition, not held-out evidence. Compare near vs held-out gaps descriptively; their datasets differ, so `compare` intentionally rejects direct paired comparison between them.

## Metric definitions

| Metric | Population | Meaning and caveat |
|---|---|---|
| Overall success | all | Exact match for answerable rows, detected refusal for unanswerable rows |
| Exact match | answerable | Maximum normalized exact match over acceptable answers |
| Token F1 | answerable | Maximum counter-based token F1 over references |
| Answer recall | answerable | Whether a normalized reference occurs in the prediction |
| Retrieval Recall@K | answerable domain RAG | Gold `doc_id` appears in retrieved hits |
| Over-refusal rate | answerable | Refusal phrase detected despite available answer |
| Unanswerable refusal rate | unanswerable | Refusal detection recall |
| Unsupported answer rate | unanswerable | No refusal detected; a hallucination proxy, not a semantic proof |
| Grounded token precision | non-refusal with context | Fraction of answer tokens present in context; lexical proxy only |
| General accuracy | general rows | Exact match on the tiny retention set |
| P50/P95 generation latency | all | Measured backend generation time; retrieval is reported separately |
| Output tokens/second | all | Total output tokens divided by total measured generation time |

Normalization applies NFKC, case folding, whitespace, punctuation, and symbol normalization. This can hide meaningful formatting differences; inspect raw predictions. Refusal detection is phrase-based and may miss implicit refusals or produce false positives.

## Failure taxonomy

- `retrieval_miss`: unsuccessful domain RAG row whose gold document was not retrieved;
- `wrong_answer`: unsuccessful answerable row not explained by refusal or retrieval miss;
- `over_refusal`: refusal on an answerable row;
- `unsupported_answer`: non-refusal on an unanswerable row;
- `general_capability_error`: unsuccessful general-retention row.

Categories are deterministic triage aids. A retrieved gold document does not prove that the model used it, and a wrong answer with successful retrieval can still involve retrieval ranking or prompt issues.

## Paired comparison and human review

`compare` requires byte-identical datasets and matching sample order. It also rejects mismatched base model/backend, requested or resolved model revision, prompt version, seed, and generation settings. Two RAG arms must share corpus hash and retrieval settings. Device/dtype/version differences and adapter ablations produce explicit provenance warnings. It reports new failures, fixed cases, persistent failures, and a paired bootstrap interval for overall success. The interval captures resampling uncertainty under this sample; it does not account for model-selection bias, pretraining contamination, or all system randomness.

Manually review at least all changed cases and a sample of persistent successes. If adding an LLM judge, version its model and prompt, publish raw judgments, and compare with human labels. Do not replace deterministic metrics with one judge score.
