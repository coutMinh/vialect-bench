#!/usr/bin/env python3
"""Rebuttal M3 — sampling-strategy statistics (aS43 Q4, S8qy Q1).

Reproduces the source-selection funnel of `src/select_samples.py` on the four
HuggingFace source pools and reports the pool-level statistics promised to
S8qy Q1 (length distribution and dialect-trigger density on the full pool,
not only on the selected 100).

Stages per task:
  pool       every row of the source split (MCQA: every topic)
  candidates rows passing `passes_filter` (MCQA: valid question rows from
             general topics) — the "num_candidates" column of
             `data/selection_summary.csv`
  eligible   candidates additionally passing the lexicon filter
             (>=1 lexicon category, >7 tokens) — "num_eligible_candidates"
  selected   the 100 rows `select_high_lexicon_coverage` picks; verified
             against the committed `data/<task>_100.jsonl`

Read-only w.r.t. the frozen benchmark: nothing in `data/` is rewritten; all
outputs go to `paper_artifacts/rebuttal/m3_sampling/`.

Run from the repo root (needs network on first use; HF cache afterwards):
    python scripts/rebuttal/m3_sampling_stats.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.select_samples import (  # noqa: E402
    DATASETS,
    MAX_MCQA_QUESTIONS_PER_TOPIC,
    build_mcqa_question_rows,
    build_trigger_index,
    load_lexicon,
    normalize_row,
    passes_filter,
    passes_lexicon_filter,
    sample_text,
    select_high_lexicon_coverage,
    tokens,
)
from src.select_samples import lexicon_score  # noqa: E402

MIN_LEXICON_CATEGORIES = 1
MIN_TOKENS = 7
SAMPLE_SIZE = 100


def load_pool(task: str):
    from datasets import load_dataset

    cfg = DATASETS[task]
    return load_dataset(cfg["dataset_id"], split=cfg["split"])


def stage_stats(rows: list[dict], task: str, trigger_index: dict) -> dict:
    """Length and trigger-density statistics for one stage of the funnel."""
    lengths = [len(tokens(sample_text(task, row))) for row in rows]
    trigger_counts = []
    category_counts = []
    category_rows = Counter()
    for row in rows:
        _, metadata = lexicon_score(task, row, trigger_index)
        trigger_counts.append(metadata["lexicon_trigger_count"])
        category_counts.append(metadata["lexicon_category_count"])
        for category in metadata["dialect_categories"]:
            category_rows[category] += 1

    n = max(len(rows), 1)
    series = pd.Series(lengths)
    return {
        "n_rows": len(rows),
        "mean_tokens": round(series.mean(), 1) if rows else None,
        "median_tokens": round(float(series.median()), 1) if rows else None,
        "p10_tokens": round(float(series.quantile(0.10)), 1) if rows else None,
        "p90_tokens": round(float(series.quantile(0.90)), 1) if rows else None,
        "pct_with_trigger": round(
            100.0 * sum(1 for c in trigger_counts if c > 0) / n, 1
        ),
        "mean_triggers": round(sum(trigger_counts) / n, 2),
        "mean_categories": round(sum(category_counts) / n, 2),
        "_category_rows": category_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lexicon", type=Path, default=ROOT / "data" / "DIALECT_LEXICON_v2.xlsx"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "paper_artifacts" / "rebuttal" / "m3_sampling"
    )
    parser.add_argument("--tasks", nargs="+", default=["sentiment", "nli", "qa", "mcqa"])
    args = parser.parse_args()

    entries = load_lexicon(args.lexicon)
    trigger_index = build_trigger_index(entries)
    print(f"lexicon: {len(entries)} entries, {len(trigger_index)} trigger keys")

    # committed reference of the original run
    reference = pd.read_csv(ROOT / "data" / "selection_summary.csv").set_index("task")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    funnel_rows: list[dict] = []
    length_rows: list[dict] = []
    density_rows: list[dict] = []
    category_rows: list[dict] = []
    reproduction_rows: list[dict] = []

    for task in args.tasks:
        cfg = DATASETS[task]
        dataset = load_pool(task)
        pool_n = len(dataset)

        if task == "mcqa":
            candidates = build_mcqa_question_rows(dataset, cfg["dataset_id"])
        else:
            candidates = [
                normalize_row(task, cfg["dataset_id"], i, dataset[i])
                for i in range(pool_n)
                if passes_filter(task, dataset[i])
            ]

        eligible = [
            row
            for row in candidates
            if passes_lexicon_filter(
                task, row, MIN_LEXICON_CATEGORIES, MIN_TOKENS, trigger_index
            )
        ]

        selected = select_high_lexicon_coverage(
            candidates,
            task,
            SAMPLE_SIZE,
            min_lexicon_categories=MIN_LEXICON_CATEGORIES,
            min_tokens=MIN_TOKENS,
            trigger_index=trigger_index,
            max_per_topic=MAX_MCQA_QUESTIONS_PER_TOPIC if task == "mcqa" else None,
        )

        # -- verify the reproduction against the committed selection ----------
        committed = [
            json.loads(line)
            for line in (ROOT / "data" / f"{task}_100.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        if task == "mcqa":
            key = lambda row: (row["_source_index"], row["_question_index"])  # noqa: E731
        else:
            key = lambda row: row["_source_index"]  # noqa: E731
        committed_keys = {key(row) for row in committed}
        reproduced_keys = {key(row) for row in selected}
        overlap = len(committed_keys & reproduced_keys)

        ref = reference.loc[task]
        reproduction_rows.append(
            {
                "task": task,
                "pool_rows": pool_n,
                "candidates_reproduced": len(candidates),
                "candidates_reference": int(ref["num_candidates"]),
                "eligible_reproduced": len(eligible),
                "eligible_reference": int(ref["num_eligible_candidates"]),
                "selected_n": len(selected),
                "selected_overlap_with_committed": overlap,
                "selected_overlap_pct": round(100.0 * overlap / len(committed_keys), 1),
            }
        )

        # -- funnel statistics --------------------------------------------------
        if task == "mcqa":
            # MCQA "pool" stage: every question row of every topic (no validity
            # filter), so pool-level density is computed over all questions.
            from src.select_samples import to_builtin

            pool_rows = []
            for topic_index in range(pool_n):
                topic = to_builtin(dataset[topic_index])
                for q_index, (question, option_set, answer) in enumerate(
                    zip(
                        topic.get("questions") or [],
                        topic.get("options") or [],
                        topic.get("answers") or [],
                    )
                ):
                    pool_rows.append(
                        {
                            "_task": "mcqa",
                            "_source_index": topic_index,
                            "_question_index": q_index,
                            "question": question,
                            "options": option_set,
                            "answer": answer,
                            "article": topic.get("article"),
                            "title": topic.get("title"),
                            "grade": topic.get("grade"),
                        }
                    )
        else:
            pool_rows = [
                normalize_row(task, cfg["dataset_id"], i, dataset[i])
                for i in range(pool_n)
            ]
        stages = {
            "pool": pool_rows,
            "candidates": candidates,
            "eligible": eligible,
            "selected": selected,
        }

        for stage, rows in stages.items():
            stats = stage_stats(rows, task, trigger_index)
            funnel_rows.append({"task": task, "stage": stage, **{
                k: v for k, v in stats.items() if k != "_category_rows"
            }})
            length_rows.append(
                {
                    "task": task,
                    "stage": stage,
                    "n_rows": stats["n_rows"],
                    "mean_tokens": stats["mean_tokens"],
                    "median_tokens": stats["median_tokens"],
                    "p10_tokens": stats["p10_tokens"],
                    "p90_tokens": stats["p90_tokens"],
                }
            )
            density_rows.append(
                {
                    "task": task,
                    "stage": stage,
                    "n_rows": stats["n_rows"],
                    "pct_with_trigger": stats["pct_with_trigger"],
                    "mean_triggers": stats["mean_triggers"],
                    "mean_categories": stats["mean_categories"],
                }
            )
            pool_categories = stats["_category_rows"]
            for category, count in sorted(pool_categories.items()):
                category_rows.append(
                    {
                        "task": task,
                        "stage": stage,
                        "category": category,
                        "n_rows_with_category": count,
                        "pct_rows": round(100.0 * count / max(stats["n_rows"], 1), 1),
                    }
                )

        print(
            f"{task}: pool {pool_n} -> candidates {len(candidates)} "
            f"(ref {int(ref['num_candidates'])}) -> eligible {len(eligible)} "
            f"(ref {int(ref['num_eligible_candidates'])}) -> selected {len(selected)} "
            f"[overlap with committed {overlap}/100]"
        )

    pd.DataFrame(reproduction_rows).to_csv(
        args.output_dir / "m3_selection_reproduction.csv", index=False
    )
    pd.DataFrame(length_rows).to_csv(args.output_dir / "m3_length_stats.csv", index=False)
    pd.DataFrame(density_rows).to_csv(args.output_dir / "m3_trigger_density.csv", index=False)
    pd.DataFrame(category_rows).to_csv(
        args.output_dir / "m3_category_prevalence.csv", index=False
    )
    (args.output_dir / "m3_summary.json").write_text(
        json.dumps(
            {
                "reproduction": reproduction_rows,
                "funnel": funnel_rows,
                "conventions": {
                    "min_lexicon_categories": MIN_LEXICON_CATEGORIES,
                    "min_tokens": MIN_TOKENS,
                    "sample_size": SAMPLE_SIZE,
                    "note": (
                        "pool = full source split (MCQA: every question row of every topic); "
                        "candidates = passes_filter (MCQA: general-topic valid questions); "
                        "eligible = candidates with >=1 lexicon category and >7 tokens; "
                        "selected = select_high_lexicon_coverage, verified against data/<task>_100.jsonl"
                    ),
                },
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote M3 tables to {args.output_dir}")


if __name__ == "__main__":
    main()
