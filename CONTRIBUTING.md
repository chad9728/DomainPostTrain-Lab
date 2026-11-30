# Contributing

Thank you for improving the experiment harness. Changes should make comparisons more reproducible, data rights clearer, or failure analysis more useful—not add features without an experiment need.

## Set up

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
ruff check .
pytest -q
bash examples/run_offline.sh
```

GPU dependencies are optional. Do not make pull-request CI download a model or require private credentials.

## Contribution workflow

1. Open an issue describing the problem, controlled comparison, and acceptance criteria.
2. Keep pull requests focused. Add tests for behavior and update relevant documentation.
3. Run lint, tests, deterministic data build, and offline integration before requesting review.
4. Explain any change to metrics, prompts, splits, defaults, or artifact schemas in the changelog.
5. Do not commit `runs/`, `artifacts/`, model weights, caches, credentials, or large generated files.

## Data contributions

Every new source needs a `data/SOURCES.md` entry with origin, license, redistribution basis, and URL/access date where applicable. Public availability alone is not redistribution permission. Never submit employer-private material, confidential model output, personal data, or unlicensed scraped documents.

Assign document groups to splits before writing questions. Keep validation/test labels out of SFT and configuration selection. Run `dptl build-data` and review the quality/leakage reports. A passing audit is necessary but not sufficient; describe remaining semantic leakage risks in the data card.

## Experimental changes

- Keep Base/RAG adapter-free and keep SFT data out of held-out document groups.
- Use validation data for selection; disclose every test evaluation.
- Keep generation settings aligned across arms unless decoding itself is the controlled variable.
- Record actual sample counts, seeds, model revisions, data hashes, and dependencies.
- Never invent results or convert smoke-test metrics into model claims.
- Include failures and limitations with improvements. Distinguish lexical proxies from human semantic judgments.

## Good first contributions

- Additional deterministic metric tests and edge cases;
- Documentation translations that preserve commands and caveats;
- Failure-taxonomy examples with anonymized/original data;
- Optional dense-retriever or established general-benchmark adapters behind the existing interfaces;
- Reproduction reports with hardware and dependency details, clearly separated from source changes.

By contributing, you agree that your code is licensed under Apache-2.0 and original data/documentation contributions use the repository's stated data/documentation licenses.
