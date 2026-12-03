# Agent Guide — VialectBench Rebuttal Code (`rebuttal/namth` branch)

> This file describes the four rebuttal analysis scripts and their outputs added in this branch.
> Run all scripts from `vialect_github/vialect-bench/` as the working directory.

---

## What is in this branch

Four new scripts in `scripts/` and their pre-computed outputs cover three rebuttal questions
(N1, N2, T5) for the AAAI 2027 submission. One additional script covers annotation quality
(needed for general reviewer concerns about dataset reliability).

---

## Scripts and Outputs

### 1. `scripts/rebuttal/n1_qa_em_analysis.py` — Rebuttal N1

**Answers:** aS43 Q3 + Q5 — "QA uses F1 while other tasks use accuracy; provide EM alongside F1."

**Inputs (read-only):**
- `outputs/direct_prompting/*.jsonl` — 10 model prediction files (2,800 rows each)
- `paper_artifacts/direct_prompting/paper_table_task_dialect_performance_matrix.csv`

**Outputs → `paper_artifacts/rebuttal/n1_qa_em/`:**
| File | Contents |
|---|---|
| `rebuttal_table_qa_em_scores.csv` | QA Exact Match (%) per model × dialect |
| `rebuttal_table_qa_em_drops.csv` | EM drop per model × dialect vs. Standard |
| `rebuttal_table_qa_em_f1_combined.csv` | F1 and EM side-by-side |
| `rebuttal_table_cross_task_relative.csv` | Relative Δ (%) across all four tasks |
| `rebuttal_qa_report.txt` | Full human-readable report |

**Key numbers:** Mean EM drop across dialects = 2.7 pp; PNT3 largest (3.8 pp); QA relative Δ = 7.4% — consistent with F1 findings.

---

### 2. `scripts/rebuttal/n2_qa_error_taxonomy.py` — Rebuttal N2

**Answers:** S8qy Q2 — "Separate failures in understanding the dialectal question from failures in aligning it with the Standard context."

**Inputs (read-only):**
- `outputs/direct_prompting/*.jsonl`
- `data/Finalized/probe_dialects.jsonl`
- `data/vialectbench_finalized_6.json`
- `outputs/lexical_substitution_analysis/dialectal_substitution_records.csv`

**Outputs → `paper_artifacts/rebuttal/n2_qa_error_taxonomy/`:**
| File | Contents |
|---|---|
| `flip_localisation.csv` | Where the wrong span falls: gold-overlap, gold-sentence, question-echo, out-of-context |
| `wh_vs_anchor_flip_rates.csv` | Flip rate when interrogative vs. lexical-anchor word changed (with base-rate control) |
| `dialect_flip_summary.csv` | Flips per dialect, interrogative-trigger rate |
| `determinism_check.csv` | Pairs with identical Standard/dialect question — must have 0 flips |
| `case_studies_n2.csv` | Named examples (QA_1203, QA_16173, QA_17724) with full model outputs |

**Key finding:** 100% of 321 harmful flips produce a non-empty wrong span (rules out context-alignment failure); 97.8% are triggered by an interrogative word change (confirms question-comprehension failure). PNT2 and PNT3 show 100% interrogative-trigger rate.

---

### 3. `scripts/rebuttal/t5_linguistic_causes.py` — Rebuttal T5

**Answers:** aS43 Q6 — "Identify specific dialectal features that confuse LLMs."

**Inputs (read-only):**
- `outputs/direct_prompting/*.jsonl`
- `outputs/lexical_substitution_analysis/dialectal_substitution_records.csv`
- `data/vialectbench_finalized_6.json`

**Outputs → `paper_artifacts/rebuttal/t5_linguistic_causes/`:**
| File | Contents |
|---|---|
| `t1_category_flip_rate_and_adjusted_or.csv` | Adjusted odds ratio per linguistic category (logit with task + dialect + model FE) |
| `t2_category_by_task.csv` | Flip% with/without each category, by task |
| `t3_dose_response_spans.csv` | Flip rate by number of substitution spans per rewrite |
| `t3b_mean_spans_per_rewrite_by_dialect.csv` | Average substitution density per dialect |
| `t4_single_span_rewrites.csv` | Flip rates on minimal-pair rewrites (exactly 1 substitution) |
| `t5_word_pair_flip_rates.csv` | Per word-pair (e.g., "không → nỏ") flip rate on ≥30 pairs |
| `t7_category_prevalence_by_dialect.csv` | % of rewrites per dialect containing each category |
| `t8_nli_flip_type_by_negation.csv` | NLI flip type (polarity reversal vs. → neutral) by negation presence |
| `t10_case_studies.csv` | MCQA_0123_6, QA_22620, NLI_5143 across all dialects and all models |
| `t11a_variance_explained.csv` | How much of total failures interrogative + negation account for |
| `t11b_feature_effects_by_task.csv` | Adjusted OR per feature per task |
| `t12_mcqa_negation_by_negated_stem.csv` | MCQA negation failures: stem-negated vs. not |

**Key numbers:** Interrogatives adj OR ≈ 4.9 in QA; negation adj OR ≈ 2.2 in NLI; each extra substitution span raises flip odds (dose-response). PNT3 hardest because all categories co-occur at highest density.

---

### 4. `scripts/rebuttal/t2_annotation_metadata_quality.py` — Dataset Quality

**Purpose:** Reviewer-requested annotation quality metrics (pipeline acceptance rates, IAA proxy, label and length preservation).

**Inputs (read-only):**
- `data/vialectbench_finalized_6.json`

**Outputs → `outputs/rebuttal/t2_review_quality/annotation_metadata/`:**
| File | Contents |
|---|---|
| `annotation_quality_report.json` | Full JSON report (all 6 sections) |
| `annotation_quality_summary.txt` | Human-readable console summary |
| `s1_pipeline_*.csv` | Auto-pass / dual-review / expert-review rates by dialect and task |
| `s2_annotator_statistics.csv` | Per-annotator sample count, confidence rate, review-pass rate |
| `s3_label_preservation_*.csv` | Label preservation rate by task and dialect (100% expected) |
| `s4_length_ratio_*.csv` | Dialect/Standard token-length ratio by dialect and task |
| `s5_qualification_*.csv` | IAA proxy: Fleiss' kappa on binary label-preservation in qualification stage |
| `s6_within_annotator_consistency.csv` | Per-annotator label-preservation and confidence rates |

---

## Running Order

```bash
cd vialect_github/vialect-bench

# N1 — QA EM + cross-task relative drop
python scripts/rebuttal/n1_qa_em_analysis.py

# N2 — QA error taxonomy (depends on n1_qa_em_analysis for exact_match util)
python scripts/rebuttal/n2_qa_error_taxonomy.py

# T5 — linguistic causes (depends on n1_qa_em_analysis for exact_match util)
python scripts/rebuttal/t5_linguistic_causes.py

# Annotation quality (independent)
python scripts/rebuttal/t2_annotation_metadata_quality.py
```

Requirements: `pandas`, `numpy` — no model inference, all scripts read pre-computed predictions.

---

## Data Join Keys

Every model JSONL (`outputs/direct_prompting/<slug>.jsonl`) has 2,800 rows = 400 benchmark cases × 7 variants (standard + 6 dialects).
- `id` → matches `sample_id` in `data/Finalized/probe_dialects.jsonl` (e.g. `QA_1203`, `SENT_4861`)
- `variant` → `standard` | `PNB` | `PNN` | `PNT1` | `PNT2` | `PNT3` | `PNT4`
- For QA: `gold` is a list of acceptable strings; `prediction` is a single string.
- Lexical substitution join: `(sample_id, target_dialect)` in `dialectal_substitution_records.csv`.
