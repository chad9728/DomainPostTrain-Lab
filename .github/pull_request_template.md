## Problem and change

<!-- Link the issue and explain the smallest change that solves it. -->

## Experimental integrity

- [ ] Base/RAG remain adapter-free and held-out data is not used for selection.
- [ ] New sources have documented redistribution rights; no private data or secrets are included.
- [ ] Prompt, metric, schema, or default changes are explained in documentation/changelog.
- [ ] No unmeasured score, improvement, cost, or research conclusion is claimed.

## Verification

- [ ] `ruff check .`
- [ ] `pytest -q`
- [ ] `dptl build-data && dptl audit-data`
- [ ] `bash examples/run_offline.sh`
- [ ] Documentation and data/model cards updated where needed

## Artifacts and limitations

<!-- Link public generated reports for experiment changes. Describe remaining limitations and unchecked hardware-specific paths. -->
