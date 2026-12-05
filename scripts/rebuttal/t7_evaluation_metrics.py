#!/usr/bin/env python3
"""Rebuttal T7 — evaluation-metric hardening requested by the AI review.

Answers the AI-review / aS43 Q3+Q5 items that need no new inference, from the
cached predictions in `outputs/direct_prompting/*.jsonl`:

  1. JSON parse-failure rate per model x dialect (and per model x task),
     replicating the JSON branch of `src/prompting.py:parse_prediction`.
  2. Harmful-flip rate in both denominators the reviewers asked for:
     unconditional (all paired rows, the EDA convention) and conditional on
     being correct on the Standard variant.
  3. Beneficial flips and total prediction disagreement (stability vs.
     floor-effect separation).
  4. Per-model mean gap (S_std - S_d, percentage points) with a paired
     cluster bootstrap over the 400 source instances (each id carries its
     six dialect rows), 2,000 resamples.
  5. QA exact match next to token F1.

Metric conventions follow AGENT.md / the EDA notebook: EM accuracy for
SENT/NLI/MCQA, token-F1 for QA (EM reported alongside); a harmful flip is
standard-correct and dialect-incorrect on the same source case.

Run from the repo root:
    python scripts/rebuttal/t7_evaluation_metrics.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from n1_qa_em_analysis import (  # noqa: E402  (reuse the exact paper metrics)
    DIALECT_ORDER,
    EXPECTED_MODELS,
    MODEL_LABELS,
    exact_match,
    normalize_answer,
    token_f1,
)

ROOT = Path(__file__).resolve().parents[2]
PRED_DIR = ROOT / "outputs" / "direct_prompting"
JSON_KEY_BY_TASK = {"sentiment": "label", "nli": "label", "qa": "answer", "mcqa": "answer"}
TASK_ORDER = ["sentiment", "nli", "qa", "mcqa"]
N_BOOTSTRAP = 2000
RNG_SEED = 20261205


def json_parse_ok(task: str, raw_output: str) -> bool:
    """Mirror the JSON branch of src/prompting.py:parse_prediction.

    True iff the raw output contains at least one {...} block that parses as
    JSON and carries the task's required key. The regex fallback that
    parse_prediction applies afterwards is NOT a successful JSON parse.
    """
    return _json_scan(task, raw_output)[0]


def _json_scan(task: str, raw_output: str) -> tuple[bool, bool]:
    """(schema_ok, any_json): required-key compliance vs any JSON object."""
    text = (raw_output or "").strip()
    any_json = False
    for json_text in reversed(re.findall(r"\{.*?\}", text, flags=re.DOTALL)):
        try:
            data = json.loads(json_text)
        except json.JSONDecodeError:
            continue
        any_json = True
        if task in {"sentiment", "nli"} and data.get("label"):
            return True, True
        if task in {"qa", "mcqa"} and (data.get("answer") or data.get("label")):
            return True, True
    return False, any_json


def score_row(task: str, prediction, gold) -> tuple[float, float]:
    """(score, em) with the paper's metric conventions; QA score = token F1."""
    if task == "qa":
        return token_f1(prediction, gold), exact_match(prediction, gold)
    return exact_match(prediction, gold), exact_match(prediction, gold)


def load_model_frame(slug: str) -> pd.DataFrame:
    rows = []
    path = PRED_DIR / f"{slug}.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        variant = row.get("dialect_group") or row.get("variant") or "standard"
        task = row["task"]
        score, em = score_row(task, row.get("prediction"), row.get("gold"))
        schema_ok, any_json = _json_scan(task, row.get("raw_output") or "")
        prediction = row.get("prediction")
        rows.append(
            {
                "id": row["id"],
                "task": task,
                "variant": variant,
                "score": score,
                "em": em,
                "parse_ok": schema_ok,
                "any_json": any_json,
                "empty_prediction": not str(prediction or "").strip(),
                "prediction": prediction,
            }
        )
    frame = pd.DataFrame(rows)
    if len(frame) != 2800:
        raise SystemExit(f"{slug}: expected 2800 rows, got {len(frame)}")
    return frame


def prediction_equal(task: str, a, b) -> bool:
    if task == "qa":
        return normalize_answer(a) == normalize_answer(b)
    return str(a) == str(b)


def per_model_metrics(frame: pd.DataFrame, slug: str) -> tuple[list[dict], list[dict]]:
    """Flip/parse tables per model x dialect."""
    std = frame[frame.variant.eq("standard")].set_index(["task", "id"])
    dia = frame[~frame.variant.eq("standard")]

    flip_rows: list[dict] = []
    parse_rows: list[dict] = []

    # parse failure per model x task (over dialect rows only — the metric the
    # reviewers asked for is dialect robustness of the output format)
    for (task, variant), group in dia.groupby(["task", "variant"]):
        parse_rows.append(
            {
                "model": MODEL_LABELS[slug],
                "task": task,
                "variant": variant,
                "n": len(group),
                "json_schema_ok_rate_pct": round(100.0 * group.parse_ok.mean(), 2),
                "json_schema_failure_rate_pct": round(100.0 * (1 - group.parse_ok.mean()), 2),
                "any_json_rate_pct": round(100.0 * group.any_json.mean(), 2),
                "no_json_object_rate_pct": round(100.0 * (1 - group.any_json.mean()), 2),
                "empty_prediction_rate_pct": round(100.0 * group.empty_prediction.mean(), 2),
            }
        )

    for variant, group in dia.groupby("variant"):
        merged = group.merge(
            std.reset_index().rename(
                columns={
                    "score": "std_score",
                    "em": "std_em",
                    "prediction": "std_prediction",
                }
            ),
            on=["task", "id"],
            how="left",
            validate="many_to_one",
        )
        if len(merged) != 400:
            raise SystemExit(f"{slug}/{variant}: expected 400 paired rows, got {len(merged)}")
        harmful = merged.std_em.eq(1) & merged.em.eq(0)
        beneficial = merged.std_em.eq(0) & merged.em.eq(1)
        std_correct = merged.std_em.eq(1)
        disagreement = pd.Series(
            [
                not prediction_equal(t, p, s)
                for t, p, s in zip(merged.task, merged.prediction, merged.std_prediction)
            ]
        )
        flip_rows.append(
            {
                "model": MODEL_LABELS[slug],
                "variant": variant,
                "n": len(merged),
                "std_correct_n": int(std_correct.sum()),
                "harmful_flips": int(harmful.sum()),
                "hfr_unconditional_pct": round(100.0 * harmful.mean(), 2),
                "hfr_conditional_pct": round(
                    100.0 * harmful[std_correct].mean() if std_correct.any() else 0.0, 2
                ),
                "beneficial_flips": int(beneficial.sum()),
                "beneficial_flip_pct": round(100.0 * beneficial.mean(), 2),
                "prediction_disagreement_pct": round(100.0 * disagreement.mean(), 2),
            }
        )
    return flip_rows, parse_rows


def bootstrap_gap_ci(frame: pd.DataFrame, task_filter: str | None) -> dict:
    """Cluster bootstrap over source ids for the mean gap (pp).

    gap = mean over the six dialect variants of (S_std - S_d) computed on the
    same source cases, i.e. the paper's per-model drop averaged over dialects.
    Each source id contributes one row of six per-variant gaps; resampling ids
    keeps the six dialect rows of a case together.
    """
    std = frame[frame.variant.eq("standard")]
    dia = frame[~frame.variant.eq("standard")]
    if task_filter:
        std = std[std.task.eq(task_filter)]
        dia = dia[dia.task.eq(task_filter)]

    std_scores = std.set_index("id")["score"]
    gap_rows = []
    for case_id, std_score in std_scores.items():
        case_dia = dia[dia.id.eq(case_id)]
        if len(case_dia) == 0:
            continue
        gap_rows.append(
            np.array([std_score - s for s in case_dia.sort_values("variant")["score"]])
        )
    if not gap_rows:
        return {"gap_pp": None, "ci95_low_pp": None, "ci95_high_pp": None}
    widths = {len(r) for r in gap_rows}
    if widths != {6}:
        raise SystemExit(f"unexpected dialect-row counts per case: {sorted(widths)}")
    gap_matrix = np.vstack(gap_rows)  # (n_cases, 6)

    rng = np.random.default_rng(RNG_SEED)
    n_cases = gap_matrix.shape[0]
    idx = rng.integers(0, n_cases, size=(N_BOOTSTRAP, n_cases))
    stats = gap_matrix[idx].mean(axis=(1, 2)) * 100.0

    point = 100.0 * float(gap_matrix.mean())
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {
        "gap_pp": round(point, 2),
        "ci95_low_pp": round(float(lo), 2),
        "ci95_high_pp": round(float(hi), 2),
    }


def instability_table(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """App. K instability table: prediction-change rate per task x dialect.

    Classification tasks only (QA free-form string changes are not comparable
    to label changes), averaged equally over the ten models. Comparison rule
    matches the EDA notebook: normalize_answer equality for mcqa/nli, plain
    string equality for sentiment labels.
    """
    rows = []
    for task in ["mcqa", "nli", "sentiment"]:
        for variant in DIALECT_ORDER:
            rates = []
            for slug, frame in frames.items():
                std = frame[
                    frame.variant.eq("standard") & frame.task.eq(task)
                ].set_index("id")["prediction"]
                dia = frame[
                    frame.variant.eq(variant) & frame.task.eq(task)
                ]
                merged = dia.merge(
                    std.rename("std_prediction").reset_index(), on="id", validate="many_to_one"
                )
                if task == "sentiment":
                    disagree = merged.prediction.astype(str) != merged.std_prediction.astype(str)
                else:
                    disagree = merged.prediction.map(normalize_answer) != merged.std_prediction.map(
                        normalize_answer
                    )
                rates.append(float(disagree.mean()))
            rows.append(
                {
                    "task": {"mcqa": "MCQA", "nli": "NLI", "sentiment": "ER"}[task],
                    "variant": variant,
                    "instability_pct": round(100.0 * sum(rates) / len(rates), 1),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "paper_artifacts" / "rebuttal" / "t7_evaluation_metrics",
    )
    global N_BOOTSTRAP
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    args = parser.parse_args()
    N_BOOTSTRAP = args.n_bootstrap

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_flips: list[dict] = []
    all_parse: list[dict] = []
    gap_rows: list[dict] = []
    frames: dict[str, pd.DataFrame] = {}

    for slug, _label in EXPECTED_MODELS:
        frame = load_model_frame(slug)
        frames[slug] = frame
        flip_rows, parse_rows = per_model_metrics(frame, slug)
        all_flips.extend(flip_rows)
        all_parse.extend(parse_rows)

        overall = bootstrap_gap_ci(frame, None)
        gap_rows.append(
            {"model": MODEL_LABELS[slug], "task": "overall", **overall}
        )
        for task in TASK_ORDER:
            gap_rows.append(
                {
                    "model": MODEL_LABELS[slug],
                    "task": task,
                    **bootstrap_gap_ci(frame, task),
                }
            )
        print(
            f"{MODEL_LABELS[slug]}: overall gap {overall['gap_pp']:.2f} pp "
            f"[{overall['ci95_low_pp']:.2f}, {overall['ci95_high_pp']:.2f}]"
        )

    flips = pd.DataFrame(all_flips)
    parse = pd.DataFrame(all_parse)
    gaps = pd.DataFrame(gap_rows)

    instability = instability_table(frames)
    instability.to_csv(
        args.output_dir / "t7_prediction_instability_by_task_dialect.csv", index=False
    )

    variant_order = {v: i for i, v in enumerate(DIALECT_ORDER)}
    model_order = {label: i for i, (_, label) in enumerate(EXPECTED_MODELS)}
    flips = flips.assign(
        m=flips.model.map(model_order), v=flips.variant.map(variant_order)
    ).sort_values(["m", "v"]).drop(columns=["m", "v"])
    parse = parse.assign(
        m=parse.model.map(model_order), v=parse.variant.map(variant_order)
    ).sort_values(["m", "task", "v"]).drop(columns=["m", "v"])

    flips.to_csv(args.output_dir / "t7_flip_rates_by_model_dialect.csv", index=False)
    parse.to_csv(args.output_dir / "t7_parse_failure_by_model_task_dialect.csv", index=False)
    gaps.to_csv(args.output_dir / "t7_model_gap_bootstrap.csv", index=False)

    # QA EM vs F1 drops per model x dialect (task-level companion of the gap table)
    qa_rows = []
    for slug, _label in EXPECTED_MODELS:
        frame = frames[slug]
        std = frame[frame.variant.eq("standard") & frame.task.eq("qa")]
        dia = frame[~frame.variant.eq("standard") & frame.task.eq("qa")]
        std_f1 = std.set_index("id")["score"].mean()
        std_em = std.set_index("id")["em"].mean()
        for variant, group in dia.groupby("variant"):
            qa_rows.append(
                {
                    "model": MODEL_LABELS[slug],
                    "variant": variant,
                    "f1_std_pct": round(100 * std_f1, 1),
                    "f1_dialect_pct": round(100 * group.score.mean(), 1),
                    "f1_drop_pp": round(100 * (std_f1 - group.score.mean()), 1),
                    "em_std_pct": round(100 * std_em, 1),
                    "em_dialect_pct": round(100 * group.em.mean(), 1),
                    "em_drop_pp": round(100 * (std_em - group.em.mean()), 1),
                }
            )
    pd.DataFrame(qa_rows).assign(
        m=lambda d: d.model.map(model_order), v=lambda d: d.variant.map(variant_order)
    ).sort_values(["m", "v"]).drop(columns=["m", "v"]).to_csv(
        args.output_dir / "t7_qa_em_vs_f1_by_model_dialect.csv", index=False
    )

    (args.output_dir / "t7_summary.json").write_text(
        json.dumps(
            {
                "n_bootstrap": N_BOOTSTRAP,
                "rng_seed": RNG_SEED,
                "conventions": {
                    "score": "EM accuracy for sentiment/nli/mcqa, token-F1 for QA",
                    "gap": "mean over 6 dialect variants of (S_std - S_d) in percentage points",
                    "bootstrap": "cluster resampling over the 400 source ids (each id carries its 6 dialect rows)",
                    "hfr_unconditional": "P(std correct & dialect wrong) over all 400 paired rows per dialect",
                    "hfr_conditional": "P(dialect wrong | std correct)",
                    "parse_failure": (
                        "json_schema_failure: raw_output contains no JSON object with the "
                        "task's required key (label for sentiment/nli, answer for qa/mcqa); "
                        "the regex fallback of parse_prediction counts as failure. "
                        "no_json_object: no parseable {...} block at all. Vistral 7B "
                        "systematically returns JSON with a Vietnamese key "
                        "({'trả lời': ...}), which violates the schema but is still "
                        "recovered by the fallback parser."
                    ),
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote T7 tables to {args.output_dir}")


if __name__ == "__main__":
    main()
