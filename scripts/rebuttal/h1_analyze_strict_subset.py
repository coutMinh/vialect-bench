#!/usr/bin/env python3
"""H1 (S8qy Q3): performance gaps and harmful-flip rates on the fully-passing subset.

Subset definitions (from outputs/rebuttal/t2_review_quality/t2_final_review_join.csv, built on the
finalized annotations by t2_analyze_review_quality.py):
  dialect_yes_worst: every available review rates dialect authenticity = YES
  dialect_yes_best : at least one review rates dialect authenticity = YES

Metrics follow the EDA conventions: accuracy (exact match) for MCQA/NLI/SENT,
token F1 for QA (with correct = exact match); harmful flip = correct on the
standard variant and incorrect on the dialect variant of the same source case;
drop = standard score minus dialect score on the same cases.

Run from the vialect-bench root (no GPU/API needed, reads cached predictions):
    python scripts/rebuttal/h1_analyze_strict_subset.py
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TASK_MAP = {"mcqa": "MCQA", "nli": "NLI", "qa": "QA", "sentiment": "SENT", "sent": "SENT"}
MODELS = [
    ("qwen_2_5_0_5b_instruct", "Qwen2.5 0.5B"), ("qwen_2_5_3b_instruct", "Qwen2.5 3B"),
    ("qwen_2_5_7b_instruct", "Qwen2.5 7B"), ("llama_3_1_8b_instruct", "Llama 3.1 8B"),
    ("mistral_7b_instruct_v0_3", "Mistral 7B"), ("gemma_2_9b_it", "Gemma 2 9B"),
    ("gemma_3_4b_it", "Gemma 3 4B"), ("vistral_7b_chat", "Vistral 7B"),
    ("seallm_7b_chat", "SeaLLM 7B"), ("gpt_4o", "GPT-4o"),
]


def normalize_answer(value) -> str:
    if isinstance(value, list):
        value = value[0] if value else ""
    if value is None:
        return ""
    text = str(value).lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[\.,;:!?\(\)\[\]\{\}\"'`]+", "", text)
    return text.strip()


def exact_match(prediction, gold) -> float:
    golds = gold if isinstance(gold, list) else [gold]
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(g) for g in golds))


def token_f1(prediction, gold) -> float:
    if isinstance(gold, list):
        return max([token_f1(prediction, g) for g in gold] or [0.0])
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def load_predictions(direct_dir: Path) -> pd.DataFrame:
    records = []
    for slug, _ in MODELS:
        with (direct_dir / f"{slug}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                task = TASK_MAP.get(str(row.get("task", "")).lower(),
                                    str(row.get("task", "")).upper())
                variant = row.get("dialect_group") or row.get("variant") or "standard"
                variant = "standard" if str(variant).lower() == "standard" else str(variant)
                pred, gold = row.get("prediction"), row.get("gold")
                em = exact_match(pred, gold)
                score = token_f1(pred, gold) if task == "QA" else em
                records.append({
                    "model": slug, "task": task, "id": str(row.get("id")),
                    "variant": variant, "score": score, "correct": bool(em),
                })
    return pd.DataFrame(records)


def summarize(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for slug, short in MODELS:
        m = frame[frame.model == slug]
        if m.empty:
            continue
        rows.append({
            "label": label, "model": short,
            "std": m.std_score.mean(), "dialect": m.score.mean(),
            "drop": m.std_score.mean() - m.score.mean(),
            "harmful": m.harmful.mean(), "beneficial": m.beneficial.mean(),
            "flip": m.flip.mean(), "n_pairs": len(m),
        })
    return pd.DataFrame(rows)


def summarize_task(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for slug, short in MODELS:
        for task in ("MCQA", "NLI", "QA", "SENT"):
            m = frame[(frame.model == slug) & (frame.task == task)]
            if m.empty:
                continue
            rows.append({
                "label": label, "model": short, "task": task,
                "std": m.std_score.mean(), "dialect": m.score.mean(),
                "drop": m.std_score.mean() - m.score.mean(),
                "harmful": m.harmful.mean(), "n_pairs": len(m),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--join", type=Path,
                        default=ROOT / "outputs" / "rebuttal" / "t2_review_quality" / "t2_final_review_join.csv")
    parser.add_argument("--direct-dir", type=Path, default=ROOT / "outputs" / "direct_prompting")
    parser.add_argument("--artifact-dir", type=Path, default=ROOT / "paper_artifacts" / "rebuttal" / "h1_strict_subset")
    args = parser.parse_args()
    args.artifact_dir.mkdir(parents=True, exist_ok=True)

    flags = pd.read_csv(args.join)
    for c in ("dialect_yes_worst", "dialect_yes_best", "all3_yes_worst"):
        flags[c] = flags[c].astype(bool)
    flag_map = {(r.sample_id, r.target_dialect): r for r in flags.itertuples()}

    df = load_predictions(args.direct_dir)
    print("prediction rows:", len(df))

    std = df[df.variant == "standard"].rename(
        columns={"score": "std_score", "correct": "std_correct"})[
        ["model", "task", "id", "std_score", "std_correct"]]
    dia = df[df.variant != "standard"].merge(std, on=["model", "task", "id"], validate="many_to_one")
    assert len(dia) == 24000, len(dia)
    dia["harmful"] = dia.std_correct & ~dia.correct
    dia["beneficial"] = ~dia.std_correct & dia.correct
    dia["flip"] = dia.correct != dia.std_correct

    dia["flag_worst"] = [flag_map[(i, v)].dialect_yes_worst
                         if (i, v) in flag_map else False
                         for i, v in zip(dia.id, dia.variant)]
    dia["flag_best"] = [flag_map[(i, v)].dialect_yes_best
                        if (i, v) in flag_map else False
                        for i, v in zip(dia.id, dia.variant)]
    dia["reviewed"] = [(i, v) in flag_map and
                       (flag_map[(i, v)].n_expert_reviews + flag_map[(i, v)].n_checker_reviews) > 0
                       for i, v in zip(dia.id, dia.variant)]
    print("dialect rows in subsets: worst=%d best=%d reviewed=%d (of 24000)" % (
        dia.flag_worst.sum(), dia.flag_best.sum(), dia.reviewed.sum()))

    model_tables = [summarize(dia, "full"),
                    summarize(dia[dia.reviewed], "reviewed_only"),
                    summarize(dia[dia.flag_worst], "dialect_yes_worst"),
                    summarize(dia[dia.flag_best], "dialect_yes_best")]
    for name, tbl in zip(("FULL", "REVIEWED", "WORST (fully passing)", "BEST"), model_tables):
        print(f"\n=== {name} ===")
        print(tbl[["model", "std", "dialect", "drop", "harmful", "beneficial", "flip", "n_pairs"]]
              .to_string(index=False, float_format=lambda x: f"{100 * x:.1f}"))

    task_tables = [summarize_task(dia, "full"),
                   summarize_task(dia[dia.flag_worst], "dialect_yes_worst"),
                   summarize_task(dia[dia.flag_best], "dialect_yes_best")]
    for name, tbl in zip(("FULL", "WORST (fully passing)", "BEST"), task_tables):
        agg = tbl.groupby("task")[["std", "dialect", "drop", "harmful"]] \
                 .mean().reindex(["MCQA", "NLI", "QA", "SENT"])
        print(f"\n=== {name}: task averages over models ===")
        print(agg.to_string(float_format=lambda x: f"{100 * x:.1f}"))

    pd.concat(model_tables).to_csv(args.artifact_dir / "h1_model_summary.csv", index=False)
    pd.concat(task_tables).to_csv(args.artifact_dir / "h1_task_summary.csv", index=False)
    print(f"\nwrote h1_model_summary.csv, h1_task_summary.csv in {args.artifact_dir}")

    # bootstrap CIs (row-level resampling, 2000 replicates)
    rng = np.random.default_rng(7)
    bootstrap = {}
    for label, mask in (("full", np.ones(len(dia), bool)),
                        ("dialect_yes_worst", dia.flag_worst.values),
                        ("dialect_yes_best", dia.flag_best.values)):
        d = (dia.std_score - dia.score).values[mask]
        h = dia.harmful.values[mask].astype(float)
        boots = [rng.choice(d, len(d), replace=True).mean() for _ in range(2000)]
        boots_h = [rng.choice(h, len(h), replace=True).mean() for _ in range(2000)]
        bootstrap[label] = {
            "n_rows": int(len(d)),
            "mean_drop_pp": round(100 * d.mean(), 2),
            "mean_drop_ci_pp": [round(100 * np.percentile(boots, 2.5), 2),
                                round(100 * np.percentile(boots, 97.5), 2)],
            "harmful_flip_pct": round(100 * h.mean(), 2),
            "harmful_flip_ci_pp": [round(100 * np.percentile(boots_h, 2.5), 2),
                                   round(100 * np.percentile(boots_h, 97.5), 2)],
        }
        print(f"{label}: mean drop={100 * d.mean():.2f}pp "
              f"CI=[{100 * np.percentile(boots, 2.5):.2f},{100 * np.percentile(boots, 97.5):.2f}] "
              f"harmful={100 * h.mean():.2f}% n={len(d)}")
    (args.artifact_dir / "h1_bootstrap_summary.json").write_text(
        json.dumps(bootstrap, indent=2) + "\n", encoding="utf-8")
    print(f"wrote h1_bootstrap_summary.json in {args.artifact_dir}")


if __name__ == "__main__":
    main()
