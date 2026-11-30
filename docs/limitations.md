# Known limitations and scope

## What v0.1 is

A tested experiment harness with a real optional PEFT training path, deterministic data/retrieval/metrics, and a no-download smoke backend. It is a starting point for a controlled study, not a published study with completed model results.

## What v0.1 does not solve

- **No automatic research conclusion.** The four arms and ablations must actually be run. Code availability does not establish that SFT or RAG is better.
- **Tiny demonstration corpus.** Twelve synthetic documents, 45 clean domain annotations, and eight general questions are for pipeline verification. Percentages from this set can be dominated by one sample.
- **No broad retrieval comparison.** Only BM25 is built in. Dense embeddings, hybrid retrieval, reranking, chunk-size ablations, and vector databases are outside the controlled first version.
- **No semantic judge by default.** Lexical token support and refusal phrases are limited proxies. Human review remains necessary.
- **No exhaustive leakage detection.** Group and string/content checks cannot detect every paraphrase or base-model pretraining exposure.
- **No full capability-retention benchmark.** Eight original general questions reveal individual regressions only.
- **No production service.** There is no authentication, multi-tenancy, model safety layer, queue, observability backend, or deployment manifest.
- **No DPO or preference optimization.** These are deliberately deferred to avoid expanding the first experiment.
- **No universal hardware guarantee.** GPU training/inference depends on PyTorch, Transformers, PEFT, bitsandbytes, model architecture, and available memory. QLoRA is CUDA/Linux-specific in this version. Training YAMLs default to FP16 for CUDA; CPU/MPS requires explicit adjustment and validation. Inference auto-selection covers CUDA/CPU, not MPS.

## Interpretation boundaries

RAG can access validation/test source documents as an open-book knowledge system; SFT cannot. This is a legitimate system comparison but not a comparison under identical information access. State it explicitly. Likewise, raw and clean datasets differ in sample count, so equal epochs imply different optimization work.

A higher exact match does not prove factual reliability, and a retrieved gold document does not prove the generator used it. Conversely, exact match can unfairly penalize semantically correct paraphrases. Always inspect predictions.

## Before real-world use

Use a larger licensed corpus, add semantic/human evaluation, expand unanswerable and adversarial cases, evaluate an established general benchmark, pin model revisions and dependencies, repeat seeds where feasible, and conduct domain safety review. Do not connect generated specifications to device control without independent verification.
