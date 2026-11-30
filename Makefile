.PHONY: setup data smoke test lint coverage dist check

setup:
	python3 -m pip install -e '.[dev]'

data:
	PYTHONPATH=src python3 -m domainposttrain build-data
	PYTHONPATH=src python3 -m domainposttrain audit-data

smoke:
	bash examples/run_offline.sh

test:
	PYTHONPATH=src python3 -m pytest -q

coverage:
	PYTHONPATH=src python3 -m pytest --cov=domainposttrain --cov-report=term-missing

lint:
	python3 -m ruff check .

dist:
	python3 -m build

check: lint test dist
