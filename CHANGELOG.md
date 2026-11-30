# Changelog

All notable changes follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and semantic versioning.

## [Unreleased]

### Added

- Deterministic data cleaning, grounded-answer validation, document-group splits, and leakage audits.
- Original CC0 synthetic device-manual corpus with train, near-train, validation, held-out test, and general-retention examples.
- LoRA/QLoRA training with answer-only loss, configuration/data hashes, logs, and cost metadata.
- Dependency-free BM25 RAG and optional Hugging Face inference.
- Base, SFT, RAG, and SFT+RAG evaluation, refusal/failure analysis, paired bootstrap intervals, and Markdown/JSON reports.
- Offline smoke backend, CLI, test suite, bilingual documentation, and GitHub CI.

### Research status

- Real model training and benchmark results are intentionally not included until the documented matrix has been run and reviewed.
