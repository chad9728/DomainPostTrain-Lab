# Results ledger

## Current status

**No real-model benchmark result is published with the source-only v0.1 snapshot.** No training time, accuracy, or improvement is estimated. The offline extractive backend is for CI and its ignored `runs/` output must not be presented as model evidence.

## Required main table

Complete from generated summaries after the protocol in `evaluation.md`. “Pending” is an honest status, not zero.

| System | Dataset SHA256 | N | Exact match | Overall success | Token F1 | Unsupported answer | P95 latency | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Base | — | 18 | — | — | — | — | — | Pending real run |
| SFT | — | 18 | — | — | — | — | — | Pending real run |
| RAG | — | 18 | — | — | — | — | — | Pending real run |
| SFT+RAG | — | 18 | — | — | — | — | — | Pending real run |

## Required ablations

| Comparison | Selection data | Training tokens/time | Outcome | Artifact link |
|---|---|---|---|---|
| Raw vs clean, LoRA r8 | Validation | Pending | Pending | Pending |
| Clean LoRA r8 vs r16 | Validation | Pending | Pending | Pending |
| LoRA vs QLoRA | Validation | Pending | Pending | Pending |
| Base vs SFT, near-train | Near-train | N/A | Pending | Pending |
| Base vs SFT, general retention | General | N/A | Pending | Pending |

## Publication checklist

- [ ] Record exact base-model revision and hardware.
- [ ] Link `training_summary.json` and `training_log.json` for every adapter.
- [ ] Link all run `metadata.json`, `summary.json`, and comparison reports.
- [ ] Include sample counts and changed-case analysis alongside averages.
- [ ] Separate near-train, held-out, and general datasets.
- [ ] Include failures, refusals, and limitations; do not cherry-pick successful examples.
- [ ] Have another person reproduce at least the offline loop and, for a research release, one real arm.
