# Evaluation data format

Domain evaluation files are generated deterministically into `data/processed/`; `general.jsonl` is maintained here as a separate capability-retention probe.

## Document row

```json
{
  "doc_id": "aq300-overview",
  "title": "AQ300 设备规格",
  "text": "防护等级：IP67。",
  "topic": "overview",
  "split": "test",
  "source": "original-synthetic",
  "license": "CC0-1.0",
  "url": null
}
```

## QA row

```json
{
  "id": "te-002",
  "question": "AQ300 的防护等级是多少？",
  "doc_id": "aq300-overview",
  "split": "test",
  "answer": "IP67",
  "acceptable_answers": [],
  "topic": "overview",
  "answerable": true,
  "difficulty": "easy",
  "purpose": "evaluation",
  "evaluation_scope": "held_out",
  "task": "domain",
  "source": "original-synthetic",
  "license": "CC0-1.0"
}
```

For an unanswerable row, set `answerable=false`, `answer=""`, and retain the associated document/topic. The expected behavior is refusal. `acceptable_answers` contains alternative answer surface forms only—not document IDs.

## Purpose and split rules

- SFT: `purpose=train`, `split=train`.
- Near-train evaluation: `purpose=near_train`, `split=train`, new question IDs and non-duplicate questions.
- Validation/test: `purpose=evaluation`, matching `validation` or `test` split.
- General retention: `task=general`, `split=general`, `doc_id=""`, and no retrieval in the standard protocol.

The training loader enforces the SFT rule independently of dataset construction. Evaluation datasets must have unique IDs and a non-empty reference for every answerable row.

## Adding data

1. Confirm redistribution and generated-output rights in writing.
2. Add source URL, author/provider, license, and access date to `data/SOURCES.md`.
3. Assign entire documents or topic groups to a split before writing questions.
4. Keep test labels out of prompts, SFT files, and configuration selection.
5. Run `dptl build-data` and inspect both quality and leakage reports.
6. Update `docs/data_card.md` and treat the new SHA256 as a new dataset version.

Never add private employer material, secrets, or unlicensed scraped text. Do not use an LLM to invent a source fact and then treat that output as grounded evidence.
