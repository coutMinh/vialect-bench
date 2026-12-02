# Generation robustness result bundle

See the [primary researcher report](../../docs/generation_robustness_owner_report.md) for methods, findings, and limitations. These are raw experimental records; dialect-style ratings have not been validated by human annotators.

| File | Contents |
| --- | --- |
| `generation_consistency_original_like_sentiment.jsonl` | Guided sentiment pilot, 108 sampled replies |
| `generation_consistency_original_like_greedy.jsonl` | Guided sentiment pilot, 36 greedy replies |
| `open_generation_12_candidate_manifest.json` | Fixed draw of 12 source cases and exact standard/dialect prompts |
| `open_generation_unrestricted_12_3seed.jsonl` | Raw open-generation replies, 2,520 rows across ten models |
| `open_generation_unrestricted_12_3seed_review.csv` | All replies in review format; human rating fields are blank |
| `open_generation_qualitative_examples.csv` | Thirty assistant-inspected outputs behind the report’s examples; ratings are provisional |

Each JSONL row records the prompt, model, seed, and generation settings. The generation code remains in the live Marimo notebook and has not been packaged as a clean rerun script.
