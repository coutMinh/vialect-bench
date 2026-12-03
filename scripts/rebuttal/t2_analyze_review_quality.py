#!/usr/bin/env python3
"""T2 (aS43 Q2): dataset quality — Table 1 rating distribution, reviewer agreement,
and fully-passing subset flags on the 2,400 finalized rewrites.

Inputs:
  data/rebuttal_export/{annotations,reviews,screening_reviews,sample_assignments}_rows.csv
    (produced by scripts/rebuttal/t2_export_reviews.py; read-only Supabase export)
  data/vialectbench_finalized_6.json — 2,400 finalized rewrites

Outputs:
  outputs/rebuttal/t2_review_quality/t2_final_review_join.csv — per (sample, dialect) review flags
  paper_artifacts/rebuttal/t2_review_quality/t2_rating_distribution.csv
  paper_artifacts/rebuttal/t2_review_quality/t2_agreement.csv
  paper_artifacts/rebuttal/t2_review_quality/t2_hard_examples.csv
  paper_artifacts/rebuttal/t2_review_quality/t2_summary.json

Run from the vialect-bench root:
    python scripts/rebuttal/t2_export_reviews.py
    python scripts/rebuttal/t2_analyze_review_quality.py
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CRITERIA = ["semantic_preservation", "dialect_authenticity", "guideline_preservation"]
RATING_ORDER = {"YES": 0, "PARTIAL": 1, "NO": 2}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def resolve_final_annotations(v6: list[dict], ann: list[dict]) -> dict[tuple[str, str], str]:
    """Map each finalized (sample, dialect) slot to its annotation id in the DB.

    The v6 export applies text cleaning, so when dialect_text differs from the DB
    row we fall back to the unique annotation with the same (sample, annotator).
    """
    ann_by_sa: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for a in ann:
        ann_by_sa[(a["sample_id"], a["annotator_id"])].append(a)
    final_ann_id: dict[tuple[str, str], str] = {}
    fuzzy = 0
    for r in v6:
        pair = (r["sample_id"], r["target_dialect"])
        cands = [a for a in ann_by_sa.get((r["sample_id"], r["annotator_id"]), [])
                 if a["dialect_text"] == r["dialect_text"]]
        if not cands:
            pool = ann_by_sa.get((r["sample_id"], r["annotator_id"]), [])
            if len(pool) == 1:
                cands = pool
                fuzzy += 1
        if len(cands) == 1:
            final_ann_id[pair] = cands[0]["id"]
        elif len(cands) > 1:
            submitted = [c for c in cands if c["status"] == "submitted"]
            final_ann_id[pair] = (submitted or cands)[0]["id"]
        else:
            raise ValueError(f"Cannot resolve finalized annotation for {pair}")
    print(f"finalized annotations resolved: {len(final_ann_id)}/2400 "
          f"(text-cleaned fallback: {fuzzy})")
    return final_ann_id


def cohen_kappa(r1: list[str], r2: list[str], cats=("YES", "PARTIAL", "NO")):
    n = len(r1)
    po = sum(a == b for a, b in zip(r1, r2)) / n
    m1, m2 = Counter(r1), Counter(r2)
    pe = sum((m1.get(c, 0) / n) * (m2.get(c, 0) / n) for c in cats)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def weighted_agreement(r1: list[str], r2: list[str]) -> float:
    """Partial-credit agreement on the ordered scale YES > PARTIAL > NO."""
    return sum(1 - abs(RATING_ORDER[a] - RATING_ORDER[b]) / 2
               for a, b in zip(r1, r2)) / len(r1)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", type=Path, default=ROOT / "data" / "rebuttal_export")
    parser.add_argument("--finalized", type=Path, default=ROOT / "data" / "vialectbench_finalized_6.json")
    parser.add_argument("--join-out", type=Path, default=ROOT / "outputs" / "rebuttal" / "t2_review_quality" / "t2_final_review_join.csv")
    parser.add_argument("--artifact-dir", type=Path, default=ROOT / "paper_artifacts" / "rebuttal" / "t2_review_quality")
    args = parser.parse_args()

    v6 = json.loads(args.finalized.read_text(encoding="utf-8"))
    ann = read_csv(args.export_dir / "annotations_rows.csv")
    human = read_csv(args.export_dir / "reviews_rows.csv")
    screening = read_csv(args.export_dir / "screening_reviews_rows.csv")
    asg = read_csv(args.export_dir / "sample_assignments_rows.csv")
    print(f"expert reviews: {len(human)}  automated-checker reviews: {len(screening)}  v6 rows: {len(v6)}")

    final_ann_id = resolve_final_annotations(v6, ann)

    rev_h_by_ann: dict[str, list[dict]] = defaultdict(list)
    for r in human:
        rev_h_by_ann[r["annotation_id"]].append(r)
    rev_s_by_ann: dict[str, list[dict]] = defaultdict(list)
    for r in screening:
        rev_s_by_ann[r["annotation_id"]].append(r)

    pair_reviews = {pair: (rev_h_by_ann.get(aid, []), rev_s_by_ann.get(aid, []))
                    for pair, aid in final_ann_id.items()}
    stats = Counter((len(hr), len(sr)) for hr, sr in pair_reviews.values())
    print("reviews per finalized annotation (n_human, n_ai):")
    for key in sorted(stats):
        print(f"  {key}: {stats[key]}")

    n_any = sum(1 for hr, sr in pair_reviews.values() if hr or sr)
    n_dual_h = sum(1 for hr, sr in pair_reviews.values() if len(hr) >= 2)
    n_hs1 = sum(1 for hr, sr in pair_reviews.values() if len(hr) == 1 and len(sr) == 1)
    print(f"finalized pairs with >=1 review: {n_any}/2400; "
          f"dual expert: {n_dual_h}; single expert + single checker: {n_hs1}")

    # ---- Table 1 rating distribution (ratings on finalized annotations) ----
    all_h = [r for hr, sr in pair_reviews.values() for r in hr]
    all_s = [r for hr, sr in pair_reviews.values() for r in sr]
    dist_rows = []
    for label, rows in (("expert", all_h), ("automated_checker", all_s), ("combined", all_h + all_s)):
        for crit in CRITERIA:
            cnt = Counter(str(r[crit]).upper() for r in rows)
            n = sum(cnt.values())
            dist_rows.append({
                "source": label, "criterion": crit, "n_ratings": n,
                "yes": cnt.get("YES", 0), "partial": cnt.get("PARTIAL", 0), "no": cnt.get("NO", 0),
                "yes_pct": round(100 * cnt.get("YES", 0) / n, 1),
                "partial_pct": round(100 * cnt.get("PARTIAL", 0) / n, 1),
                "no_pct": round(100 * cnt.get("NO", 0) / n, 1),
            })
            print(f"[{label}] {crit}: " + "  ".join(
                f"{k}={cnt.get(k, 0)} ({100 * cnt.get(k, 0) / n:.1f}%)"
                for k in ("YES", "PARTIAL", "NO")))
    write_csv(args.artifact_dir / "t2_rating_distribution.csv", dist_rows)

    # ---- agreement: dual expert pairs, and expert-checker pairs ----
    agreement_rows = []
    dual_pairs = [hr for hr, sr in pair_reviews.values() if len(hr) == 2]
    hs_pairs = [(hr[0], sr[0]) for hr, sr in pair_reviews.values()
                if len(hr) == 1 and len(sr) == 1]
    for label, pairs in (("dual_expert", [(p[0], p[1]) for p in dual_pairs]),
                         ("expert_checker", hs_pairs)):
        print(f"\n{label} pairs: {len(pairs)}")
        for crit in CRITERIA:
            r1 = [str(a[crit]).upper() for a, _ in pairs]
            r2 = [str(b[crit]).upper() for _, b in pairs]
            if not r1:
                continue
            po, kappa = cohen_kappa(r1, r2)
            pabak = (3 * po - 1) / 2
            weighted = weighted_agreement(r1, r2)
            agreement_rows.append({
                "pair_type": label, "criterion": crit, "n_pairs": len(r1),
                "exact_agreement": round(100 * po, 1),
                "cohen_kappa": round(kappa, 3),
                "pabak": round(pabak, 3),
                "weighted_agreement": round(100 * weighted, 1),
            })
            print(f"  {crit}: exact={100 * po:.1f}% kappa={kappa:.3f} "
                  f"PABAK={pabak:.3f} weighted={100 * weighted:.1f}% n={len(r1)}")
    write_csv(args.artifact_dir / "t2_agreement.csv", agreement_rows)

    # ---- hard examples: dual human pairs with any disagreement ----
    hard_rows = []
    for hr in dual_pairs:
        if all(hr[0][c] == hr[1][c] for c in CRITERIA):
            continue
        hard_rows.append({
            "sample_id": hr[0]["sample_id"], "dialect": hr[0]["dialect"],
            **{f"r1_{c}": hr[0][c] for c in CRITERIA},
            **{f"r2_{c}": hr[1][c] for c in CRITERIA},
            "r1_comments": hr[0].get("comments", ""),
            "r2_comments": hr[1].get("comments", ""),
        })
    if hard_rows:
        write_csv(args.artifact_dir / "t2_hard_examples.csv", hard_rows)
        print(f"\nhard examples (dual human disagreements): {len(hard_rows)}")

    # ---- fully-passing subsets for H1 ----
    def combined(pair, crit):
        hr, sr = pair_reviews[pair]
        vals = [str(r[crit]).upper() for r in hr + sr]
        if not vals:
            return None, None
        worst = max(vals, key=lambda v: RATING_ORDER[v])
        best = min(vals, key=lambda v: RATING_ORDER[v])
        return worst, best

    subsets = {"dialect_yes_worst": set(), "dialect_yes_best": set(),
               "all3_yes_worst": set(), "reviewed": set()}
    for pair in final_ann_id:
        hr, sr = pair_reviews[pair]
        if hr or sr:
            subsets["reviewed"].add(pair)
        worst_d, best_d = combined(pair, "dialect_authenticity")
        if worst_d == "YES":
            subsets["dialect_yes_worst"].add(pair)
        if best_d == "YES":
            subsets["dialect_yes_best"].add(pair)
        if all(combined(pair, c)[0] == "YES" for c in CRITERIA):
            subsets["all3_yes_worst"].add(pair)
    n_rev = len(subsets["reviewed"])
    subset_counts = {}
    for name, s in subsets.items():
        subset_counts[name] = len(s)
        print(f"{name}: {len(s)} ({100 * len(s) / n_rev:.1f}% of reviewed {n_rev}; "
              f"{100 * len(s) / 2400:.1f}% of 2400)")
    for name in ("dialect_yes_worst", "dialect_yes_best"):
        by_d = Counter(d for _, d in subsets[name])
        by_d_rev = Counter(d for _, d in subsets["reviewed"])
        print(f"{name} by dialect:",
              {d: f"{by_d[d]}/{by_d_rev[d]}" for d in sorted(by_d_rev)})

    # ---- timing windows ----
    h_dates = sorted(r["created_at"] for r in human)
    a_dates = sorted(r["reviewed_at"] for r in screening if r["reviewed_at"])
    asg_dates = sorted(a["updated_at"] for a in asg if a.get("updated_at"))
    timing = {
        "expert_review_window": [h_dates[0], h_dates[-1]],
        "checker_review_window": [a_dates[0], a_dates[-1]],
        "assignment_finalized_window": [asg_dates[0], asg_dates[-1]],
    }
    print("expert review window:", *timing["expert_review_window"])
    print("automated-checker review window:", *timing["checker_review_window"])

    # ---- export the per-pair join used by the H1 script ----
    out = []
    for pair in sorted(final_ann_id):
        hr, sr = pair_reviews[pair]
        worst_d, best_d = combined(pair, "dialect_authenticity")
        worsts = {c: combined(pair, c)[0] for c in CRITERIA}
        out.append({
            "sample_id": pair[0], "target_dialect": pair[1],
            "n_expert_reviews": len(hr), "n_checker_reviews": len(sr),
            "dialect_worst": worst_d or "", "dialect_best": best_d or "",
            **{f"{c}_worst": worsts[c] or "" for c in CRITERIA},
            "dialect_yes_worst": worst_d == "YES",
            "dialect_yes_best": best_d == "YES",
            "all3_yes_worst": all(worsts[c] == "YES" for c in CRITERIA),
        })
    write_csv(args.join_out, out)
    print(f"wrote {len(out)} rows to {args.join_out}")

    summary = {
        "n_finalized": 2400,
        "n_expert_reviews": len(human),
        "n_checker_reviews": len(screening),
        "n_ratings_on_finalized": len(all_h) + len(all_s),
        "n_reviewed_pairs": n_rev,
        "n_dual_expert_pairs": n_dual_h,
        "n_expert_checker_pairs": n_hs1,
        "subsets": subset_counts,
        "timing": timing,
        "note": ("Table 1 in the submission was computed from the rating pool at paper "
                 "submission time (1,652 ratings: 652 expert + the then-existing 1,000 "
                 "automated-checker ratings). The current pool adds automated-checker "
                 "ratings collected "
                 "later; per-criterion Yes shares on finalized annotations are in "
                 "t2_rating_distribution.csv."),
    }
    (args.artifact_dir / "t2_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.artifact_dir / 't2_summary.json'}")


if __name__ == "__main__":
    main()
