#!/usr/bin/env python3
"""T4 (78qm Q2): rewrite statistics — how much each dialect rewrite changes.

Computes word/character-level change statistics between each standard baseline
and its dialect rewrite (task-bearing field, 2,400 rows from the intrinsic
pairwise cache), plus lexical-category composition by dialect from the reviewed
substitution records.

Outputs:
  outputs/rebuttal/t4_rewrite_stats/t4_per_sentence_changes.csv — per-rewrite change counts
  paper_artifacts/rebuttal/t4_rewrite_stats/t4_summary_statistics.csv
  paper_artifacts/rebuttal/t4_rewrite_stats/t4_spans_distribution.csv
  paper_artifacts/rebuttal/t4_rewrite_stats/t4_by_dialect.csv
  paper_artifacts/rebuttal/t4_rewrite_stats/t4_category_by_dialect.csv

Run from the vialect-bench root:
    python scripts/rebuttal/t4_analyze_rewrite_stats.py
"""
from __future__ import annotations

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DIALECTS = ["PNB", "PNN", "PNT1", "PNT2", "PNT3", "PNT4"]
TASKS = ["MCQA", "NLI", "QA", "SENT"]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairwise", type=Path,
                        default=ROOT / "outputs" / "finalized_6_complete_six_intrinsic_analysis"
                        / "perplexity_pairwise_results.csv")
    parser.add_argument("--substitutions", type=Path,
                        default=ROOT / "outputs" / "lexical_substitution_analysis"
                        / "dialectal_substitution_records.csv")
    parser.add_argument("--per-sentence-out", type=Path,
                        default=ROOT / "outputs" / "rebuttal" / "t4_rewrite_stats" / "t4_per_sentence_changes.csv")
    parser.add_argument("--artifact-dir", type=Path, default=ROOT / "paper_artifacts" / "rebuttal" / "t4_rewrite_stats")
    args = parser.parse_args()
    args.artifact_dir.mkdir(parents=True, exist_ok=True)

    pw = pd.read_csv(args.pairwise)
    rows = []
    for r in pw.itertuples():
        std = norm(r.baseline_text)
        dial = norm(r.dialect_text_eval)
        a, b = std.split(), dial.split()
        sm = SequenceMatcher(a=a, b=b, autojunk=False)
        ops = [op for op in sm.get_opcodes() if op[0] != "equal"]
        n_std_changed = sum(op[2] - op[1] for op in ops)
        n_dial_changed = sum(op[4] - op[3] for op in ops)
        lev = levenshtein(std, dial)
        rows.append({
            "sample_id": r.sample_id, "task": r.task, "target_dialect": r.target_dialect,
            "n_tokens_std": len(a), "n_tokens_dial": len(b),
            "n_spans": len(ops),
            "n_std_changed": n_std_changed, "n_dial_changed": n_dial_changed,
            "pct_tokens_changed": n_std_changed / len(a) if a else 0.0,
            "char_levenshtein": lev,
            "pct_chars_changed": lev / len(std) if std else 0.0,
            "identical": std == dial,
        })
    d = pd.DataFrame(rows)
    args.per_sentence_out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.per_sentence_out, index=False)

    ch = d[~d.identical]
    print(f"n = {len(d)} rewrites (task-bearing field)")
    print(f"verbatim copies: {d.identical.sum()} ({100 * d.identical.mean():.1f}%)")
    print(f"\nAmong changed rewrites (n={len(ch)}):")
    print(f"  mean substitution spans: {ch.n_spans.mean():.2f} (median {ch.n_spans.median():.0f})")
    print(f"  mean tokens changed (std side): {ch.n_std_changed.mean():.2f}; "
          f"dialect side: {ch.n_dial_changed.mean():.2f}")
    print(f"  mean % tokens changed: {100 * ch.pct_tokens_changed.mean():.1f} "
          f"(median {100 * ch.pct_tokens_changed.median():.1f})")
    print(f"  mean % chars changed (Levenshtein/len): {100 * ch.pct_chars_changed.mean():.1f} "
          f"(median {100 * ch.pct_chars_changed.median():.1f})")
    print(f"  mean length (tokens, std side): {ch.n_tokens_std.mean():.1f}")

    bins = pd.cut(d.n_spans, [-1, 0, 1, 2, 3, 5, 100],
                  labels=["0", "1", "2", "3", "4-5", "6+"])
    dist = bins.value_counts().reindex(["0", "1", "2", "3", "4-5", "6+"])
    dist_pct = (100 * dist / len(d)).round(1)
    spans_dist = pd.DataFrame({"spans": dist.index, "n": dist.values,
                               "pct": dist_pct.values})
    spans_dist.to_csv(args.artifact_dir / "t4_spans_distribution.csv", index=False)
    print("\nSpans per rewrite (all 2,400):")
    print(spans_dist.to_string(index=False))
    print(f"single-span rewrites: {100 * (d.n_spans == 1).mean():.1f}%; "
          f"2+ spans: {100 * (d.n_spans >= 2).mean():.1f}%")

    by_dialect = d.groupby("target_dialect").agg(
        n=("n_spans", "size"),
        pct_changed=("identical", lambda s: 100 * (1 - s.mean())),
        mean_spans=("n_spans", "mean"),
        mean_tokens_changed=("n_std_changed", "mean"),
        pct_tokens=("pct_tokens_changed", lambda s: 100 * s.mean()),
        pct_chars=("pct_chars_changed", lambda s: 100 * s.mean()),
    ).reindex(DIALECTS).round(2)
    by_dialect.to_csv(args.artifact_dir / "t4_by_dialect.csv")
    print("\nBy dialect (all 2,400, zeros included):")
    print(by_dialect.to_string())

    by_task = d.groupby("task").agg(
        pct_changed=("identical", lambda s: 100 * (1 - s.mean())),
        mean_spans=("n_spans", "mean"),
        pct_tokens=("pct_tokens_changed", lambda s: 100 * s.mean()),
        mean_len=("n_tokens_std", "mean"),
    ).reindex(TASKS).round(2)
    print("\nBy task (all 2,400):")
    print(by_task.to_string())

    # lexical category composition by dialect (kept rows only)
    lex = pd.read_csv(args.substitutions)
    lex = lex[lex.kept_in_analysis == True]
    print(f"\nLexical substitution records kept: {len(lex)} spans")
    # single-word span = one word on the standard side (dialect side may add/drop words)
    single_word = 100 * (lex.standard_span_len == 1).mean()
    print(f"single-word spans (standard side): {single_word:.1f}%")
    cat = lex.groupby(["target_dialect", "category"]).size().unstack(fill_value=0)
    cat_pct = (cat.div(cat.sum(axis=1), axis=0) * 100).round(1)
    cat_pct.reindex(DIALECTS).to_csv(args.artifact_dir / "t4_category_by_dialect.csv")
    print("\nCategory % within dialect:")
    print(cat_pct.reindex(DIALECTS).to_string())
    top = lex.groupby("category").size().sort_values(ascending=False)
    top_pct = (100 * top / len(lex)).round(1)
    print("\nTop categories overall:")
    print(pd.DataFrame({"n": top, "pct": top_pct}).head(9).to_string())

    summary = {
        "n_rewrites": int(len(d)),
        "pct_changed": round(100 * float((~d.identical).mean()), 1),
        "n_changed": int((~d.identical).sum()),
        "changed": {
            "mean_spans": round(float(ch.n_spans.mean()), 2),
            "median_spans": float(ch.n_spans.median()),
            "mean_words_replaced_std_side": round(float(ch.n_std_changed.mean()), 2),
            "mean_words_replaced_dialect_side": round(float(ch.n_dial_changed.mean()), 2),
            "mean_pct_tokens_changed": round(100 * float(ch.pct_tokens_changed.mean()), 1),
            "median_pct_tokens_changed": round(100 * float(ch.pct_tokens_changed.median()), 1),
            "mean_pct_chars_changed": round(100 * float(ch.pct_chars_changed.mean()), 1),
            "median_pct_chars_changed": round(100 * float(ch.pct_chars_changed.median()), 1),
            "mean_length_tokens": round(float(ch.n_tokens_std.mean()), 1),
        },
        "pct_single_span": round(100 * float((d.n_spans == 1).mean()), 1),
        "pct_two_plus_spans": round(100 * float((d.n_spans >= 2).mean()), 1),
        "n_categorized_spans": int(len(lex)),
        "pct_single_word_spans": round(single_word, 1),
    }
    (args.artifact_dir / "t4_summary_statistics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame([summary]).to_csv(args.artifact_dir / "t4_summary_statistics.csv", index=False)
    print(f"\nwrote t4_* artifacts in {args.artifact_dir}")


if __name__ == "__main__":
    main()
