# Roadmap

## v0.1 — reproducible experiment harness

### Implemented in source

- [x] Original licensed sample corpus and data/model cards
- [x] Grounding, cleaning, deduplication, document-group splits, leakage audits
- [x] LoRA/QLoRA configs and answer-only SFT implementation
- [x] Base/SFT/RAG/SFT+RAG arms and offline test double
- [x] Near-train and general-retention evaluation paths
- [x] Deterministic metrics, cost metadata, paired reports, failure analysis
- [x] CLI, examples, tests, CI, bilingual README, community files

### Required before calling v0.1 a research release

- [ ] Run and archive real Base/SFT/RAG/SFT+RAG artifacts
- [ ] Complete raw/clean and LoRA r8/r16 comparisons on validation
- [ ] Review all changed cases and publish failure analysis
- [ ] Record hardware, exact model revision, dependency versions, and costs
- [ ] Have an independent user reproduce at least one real arm
- [ ] Verify repository/PyPI naming and final model/data redistribution terms

## v0.2 — stronger evidence, only after v0.1 review

- [ ] Larger externally licensed domain corpus with a documented source register
- [ ] More seeds and an established general-capability benchmark
- [ ] Human semantic evaluation template and agreement analysis
- [ ] Dense/hybrid retrieval as separately controlled arms
- [ ] Optional HTML report and resumable large-run prediction cache

## Deferred unless users demonstrate a need

- DPO and other preference optimization;
- Distributed training;
- Production inference service;
- UI-heavy demo;
- Additional model/framework adapters.

Roadmap items are not promises. Prioritize reproducibility defects, external reproduction feedback, and unresolved failure modes over feature count.
