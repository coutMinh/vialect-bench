# Q2: matched base/Instruct comparison

We evaluated Qwen2.5 at 3B and 7B, each as a base and an Instruct checkpoint, on the complete frozen benchmark: 400 source cases, 100 per task, with one standard and six dialect variants (2,800 predictions per checkpoint). All model inference ran on the Molab RTX PRO 6000 Blackwell GPU. Llama-3.2 access returned HTTP 403 with both supplied credentials, so the second pair uses Qwen2.5-7B.

Suggested addition to the Q2 response:

> We added matched base/Instruct comparisons for Qwen2.5 at 3B and 7B on the full benchmark. Instruct checkpoints improve absolute dialect performance across all four tasks under our generation protocol, but do not consistently reduce the paired standard–dialect gap. Since base checkpoints frequently fail the requested answer format, we additionally evaluate ER, NLI and MCQA by ranking candidate answers under identical plain prompts for both checkpoints. This diagnostic also shows task-dependent changes rather than a uniform robustness benefit; all six source-case bootstrap intervals for the change in gap include zero. Thus, these within-family comparisons do not establish that post-training universally improves dialect robustness. They also do not isolate instruction tuning from other post-training stages or identify effects of undisclosed pretraining dialect proportions.

For the instruction-tuning question, lead with the common-prompt classification diagnostic below. Keep the generation table as the full four-task comparison, with its formatting caveat.

Each cell is **Standard / Dialect mean / Drop**. Classification scores are accuracy percentages; generation QA uses best-reference token F1. Drops are percentage points, computed before rounding. Dialect means average the six variants over the same 100 source cases per task.

| Checkpoint | ER | NLI | MCQA |
|---|---:|---:|---:|
| Qwen2.5-3B Base | 40.0 / 37.3 / 2.7 | 48.0 / 44.3 / 3.7 | 83.0 / 80.3 / 2.7 |
| Qwen2.5-3B Instruct | 44.0 / 40.7 / 3.3 | 54.0 / 50.7 / 3.3 | 87.0 / 86.0 / 1.0 |
| Qwen2.5-7B Base | 22.0 / 20.2 / 1.8 | 55.0 / 53.3 / 1.7 | 92.0 / 90.7 / 1.3 |
| Qwen2.5-7B Instruct | 37.0 / 35.2 / 1.8 | 64.0 / 64.2 / -0.2 | 92.0 / 88.5 / 3.5 |

The diagnostic ranks complete JSON label candidates by mean conditional token log-probability, following the existing runner's candidate-normalization convention. Both checkpoints receive exactly the same unwrapped prompt; prompt hashes are checked pairwise. It covers all 300 classification source cases and all seven variants (2,100 decisions per checkpoint). QA is excluded because it has no fixed candidate set. This protocol differs from the generation benchmark and should be identified explicitly.

| Checkpoint | ER | NLI | QA | MCQA |
|---|---:|---:|---:|---:|
| Qwen2.5-3B Base | 42.0 / 42.0 / 0.0 | 36.0 / 36.0 / 0.0 | 42.7 / 36.6 / 6.0 | 41.0 / 36.2 / 4.8 |
| Qwen2.5-3B Instruct | 51.0 / 44.8 / 6.2 | 55.0 / 54.3 / 0.7 | 69.2 / 62.7 / 6.4 | 92.0 / 88.0 / 4.0 |
| Qwen2.5-7B Base | 34.0 / 35.3 / -1.3 | 1.0 / 1.5 / -0.5 | 30.5 / 25.0 / 5.5 | 26.0 / 27.0 / -1.0 |
| Qwen2.5-7B Instruct | 38.0 / 38.3 / -0.3 | 64.0 / 61.5 / 2.5 | 75.0 / 69.9 / 5.1 | 91.0 / 87.8 / 3.2 |

Generation follows the current repository runner: tokenizer-provided chat templates for both base and Instruct, unchanged Vietnamese direct prompts and parser, greedy decoding, FP16, SDPA, batch size 16 and at most 48 generated tokens. The shipped templates differ in their default system messages. These generation results include instruction-following, template and parsing effects. In particular, 7B base returns valid NLI labels on only 5.7% of inputs. A small gap at poor absolute performance is insufficient evidence of dialect robustness. Zero mean drops can also hide offsetting harmful and beneficial flips.

The generation passes took approximately 146 / 51 seconds for 3B base/Instruct and 199 / 87 seconds for 7B base/Instruct, excluding downloads and setup. The four classification diagnostic passes took approximately 49 / 49 / 94 / 94 seconds. All four checkpoints were run afresh in the same environment: torch 2.11.0+cu130, transformers 5.14.1, Python 3.13.11. Model revisions and decoding metadata accompany the predictions. The 3B Instruct timing pilot matched all 56 cached predictions; full fresh runs differ from the historical cache on 7/2,800 predictions at each size. Therefore, the fresh table can differ slightly from submitted tables.

Validation: the original 119-file frozen bundle passes its integrity/coverage check; all 24 cached task metrics for the two Instruct checkpoints reproduce the existing EDA exports within rounding. All generation files have exactly 2,800 unique keys and matching golds. Candidate files have 2,100 unique keys, matching prompts, finite scores and complete candidate sets. Twelve independent full-sequence reference checks agree with batched candidate scores within 0.05 nats per token. Exploratory 95% intervals use 5,000 bootstrap samples, seed 20261029, resampling the 100 source cases within each task while retaining all six dialect variants and both checkpoints. No multiplicity adjustment is applied.

Artifacts:

- `outputs/direct_prompting/base_instruct_rebuttal/`: raw predictions, candidate scores, timing/model metadata, exact templates and cache agreement.
- `paper_artifacts/direct_prompting/base_instruct_rebuttal/`: Markdown/CSV/TeX tables, task/dialect metrics and bootstrap contrasts.
- `notebooks/base_instruct_rebuttal.py`: saved marimo notebook; the live Molab notebook has a bundle download button.
- `scripts/run_base_instruct_rebuttal.py`: standalone GPU generation/scoring runner. Run on Molab only; `--candidate-scoring` selects the diagnostic.
- `scripts/analyze_base_instruct_rebuttal.py`: cached-result analysis; repeated `--pair` and `--candidate-pair` arguments select the comparisons.

Example GPU command, from the repository root on Molab:

```bash
python scripts/run_base_instruct_rebuttal.py --root . \
  --model-id Qwen/Qwen2.5-3B --revision 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b \
  --slug qwen_2_5_3b_base --output-dir rebuttal_base_instruct --batch-size 16
```

For the diagnostic, add `--candidate-scoring --batch-size 64`, using an unused output filename. Preserve submitted caches. New artifacts live in nested directories so the existing EDA/checker still sees the original ten root-level model files.
