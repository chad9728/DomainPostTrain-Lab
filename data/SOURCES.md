# Sources and licenses

## Bundled corpus

| Asset | Origin | License | Redistribution basis |
|---|---|---|---|
| `data/source/documents.jsonl` | Original fictional AQ100/AQ200/AQ300 manual text authored for this project | CC0 1.0 | Original project contribution |
| `data/source/annotations.jsonl` | Original questions, answers, split labels, and intentionally defective filter examples | CC0 1.0 | Original project contribution |
| `evals/general.jsonl` | Original arithmetic, language, programming, and common-knowledge prompts | CC0 1.0 | Original project contribution |
| `data/processed/*` | Deterministic transformation of the above | CC0 1.0 | Generated from bundled original assets |

No external manual, employer material, private model output, web scrape, or customer data is included. Device names and specifications are fictional. No external source URL applies.

## External assets used only at run time

The default experiment configuration refers to `Qwen/Qwen2.5-0.5B-Instruct` on Hugging Face. **The model and its weights are not bundled or relicensed by this repository.** Review the official model card and license before use:

- Model: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- License information is linked from that official model page.

Pin an exact model revision for a research release and record it with the adapter. If you substitute another model, update the experiment configuration, model card, source register, and redistribution review.

## License separation

Apache-2.0 applies to project code, CC0-1.0 to original data, and CC-BY-4.0 to project documentation. These choices do not override third-party model, tokenizer, dependency, or future dataset terms. Contributors must document any new source separately rather than assuming public availability implies redistribution permission.
