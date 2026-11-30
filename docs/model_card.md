# Model card template: DomainPostTrain-Lab adapters

No pretrained adapter is bundled with this source repository. `dptl train` generates an adapter-specific card and `training_summary.json`; use this document as the review checklist before publication.

## Model details

- Adapter name: **fill after training**
- Base model and exact revision: **fill from resolved model/cache metadata**
- Base-model license and URL: **verify before release**
- Adapter license: **choose only if compatible with base and data rights**
- Training code version / commit: **recorded in `training_summary.json`**
- Prompt version: **recorded in summary**
- LoRA rank, alpha, dropout, target modules: **recorded in config snapshot**
- Quantization: **LoRA or QLoRA; record bitsandbytes and compute dtype**

## Intended use

Controlled research on domain QA with small causal language models. Suitable for reproducing a declared experiment arm with the matching data and prompt hash. Not intended for safety-critical industrial control, autonomous maintenance, medical, legal, or financial advice.

## Training data

Reference `docs/data_card.md`, the exact training file SHA256, source license, cleaning configuration, and sample count. Never include validation, test, near-train, private, or unlicensed data in the SFT file.

## Evaluation

Link only to generated run directories and report:

- Base/SFT/RAG/SFT+RAG dataset hashes and sample counts;
- Overall success, exact match, token F1, refusal and retrieval metrics;
- Near-train and held-out results separately;
- General-retention sample results;
- Failure cases and human-review method;
- Actual hardware, latency, tokens, training wall time, and peak memory.

**Do not write “state of the art,” “eliminates hallucination,” or an improvement percentage without the corresponding generated evidence and appropriate sample-size caveats.**

## Limitations and risks

Adapters can memorize source answers, produce unsupported statements, over-refuse, or lose general capabilities. BM25 context can be incomplete or wrong. Deterministic lexical metrics can disagree with semantic quality. Small synthetic data does not establish deployment readiness.

## Environmental and monetary cost

Report measured training time and hardware. Monetary cost is `null` by default because the framework does not know the provider, price, storage, or model-download costs. If estimating, disclose the pricing date and assumptions separately.

## Release checklist

- [ ] Base-model license permits intended adapter distribution.
- [ ] Data and generated-output redistribution rights are documented.
- [ ] No secrets, private data, checkpoints from other projects, or test labels are embedded.
- [ ] Config, data hash, code commit, dependencies, and prompt version are archived.
- [ ] Claims match generated artifacts and include sample sizes and limitations.
- [ ] Failure and general-capability reviews are complete.
