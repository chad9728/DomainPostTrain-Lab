# When should you choose SFT, RAG, or SFT+RAG?

## Status

This is the preregistered analysis and decision framework for the experiment, not a claim about measured outcomes. Fill the evidence sections from generated run artifacts only after executing `docs/evaluation.md`.

## Research question

For small-model domain QA, under what conditions does supervised fine-tuning help relative to retrieval, what additional value does combining both provide, and what training, inference, refusal, and capability-retention costs appear?

## Hypotheses, not conclusions

1. **H1 — Stable domain style and terminology:** SFT may improve concise answer formatting and consistent use of domain terms when questions resemble training tasks.
2. **H2 — Held-out factual knowledge:** RAG may be more robust when facts occur in documents absent from SFT, provided retrieval includes the relevant source.
3. **H3 — Complementarity:** SFT+RAG may combine answer-style alignment with source access, but longer prompts and adapter behavior can also increase unsupported answers or latency.
4. **H4 — Data quality:** Cleaning may help by removing duplicates and ungrounded answers, but equal-epoch raw/clean comparisons also change sample count and must be interpreted accordingly.
5. **H5 — Generalization trade-off:** Larger near-train gains than held-out gains would be consistent with memorization, but different datasets prevent a causal decomposition from scores alone.
6. **H6 — Capability regression:** Domain SFT may change general answers. The included probe can identify cases, not measure total regression.

These hypotheses are falsifiable by the generated predictions and comparisons. They must not be rewritten as findings unless the evidence supports them.

## Decision framework

| Observed condition | Candidate choice | Required evidence before acting |
|---|---|---|
| Facts change frequently or source attribution is essential | Start with RAG | Retrieval recall, source inspection, unsupported-answer review |
| Output style/format is inconsistent despite adequate base knowledge | Consider SFT | Held-out format and semantic review, not training accuracy alone |
| Both source access and stable response behavior are inadequate | Try SFT+RAG | Incremental value over both single interventions plus latency cost |
| SFT improves near-train but not held-out questions | Prefer data/task revision; avoid claiming knowledge injection | Exact-question audit, error slices, more held-out data |
| RAG fails because gold documents are absent at top K | Fix retrieval before more SFT | Recall@K and query/corpus inspection |
| Gold document is retrieved but answers remain wrong | Inspect prompt/generator | Context-use and human semantic review |
| SFT increases over-refusal or unsupported answers | Do not deploy based on average EM | Refusal slices and unanswerable cases |
| General probe regresses | Increase retention evaluation and adjust training | Base-vs-SFT paired cases and a broader benchmark |
| QLoRA quality approximates LoRA with lower measured memory | Consider QLoRA | Same data/config comparison, actual memory/time, compatible hardware |

## Evidence ledger to complete

### Main result

Insert the generated `comparison.md` table for Base/SFT/RAG/SFT+RAG. Include dataset hash, N, model revision, and hardware. Do not copy only the winning cells.

### Data and LoRA ablations

Link raw-vs-clean and r8-vs-r16 validation comparisons. Explain the selection rule and whether test was evaluated only after freezing it.

### Near-train vs held-out

Report both datasets separately. List examples of memorization-like behavior and counterexamples. Do not calculate a paired delta between different sample sets.

### General capability and failures

List every changed general case and representative domain failures by retrieval miss, wrong answer, over-refusal, and unsupported answer. Add human-review notes.

### Cost

Use training wall time, peak CUDA memory, trainable parameters, inference tokens, P50/P95 generation latency, and retrieval latency. State hardware and batch settings. Monetary cost remains unknown unless external pricing assumptions are supplied.

## Decision rule for the repository's first study

A system should be described as “promising for this sample” only if its improvements appear on held-out data without an unacceptable refusal/general-capability trade-off, and sample-level inspection supports the aggregate. With the bundled tiny corpus, even then the conclusion remains a software demonstration. A broader licensed study is required for practical recommendations.
