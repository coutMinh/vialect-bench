"""
scripts/rebuttal/n2_qa_error_taxonomy.py
=====================================
Rebuttal analysis for N2 (S8qy Q2): separate "failed to understand the dialectal
question" (Type A) from "failed to align the question with the Standard context"
(Type B) on QA harmful flips.  No model inference is re-run.

Design (why not just "0 empty predictions"):
  An empty prediction is a weak discriminator -- a JSON-forced LLM that cannot
  align a question with its passage still emits *some* span.  We therefore use
  four observable signals, each with a control:

  1. Grounding / localisation of the wrong answer (is it in the context? does it
     overlap the gold span? is it in the gold sentence? is it an echo of the
     question?).  Partial overlap with gold => alignment *succeeded*.
  2. Which part of the question was rewritten: interrogative (wh) vs. a content
     word that also occurs in the passage ("lexical anchor").  Type A predicts
     wh-substitution; Type B predicts anchor loss.
  3. A base-rate control.  "X% of flips involve a wh change" is uninformative
     unless compared with P(wh change) among NON-flipped pairs.  We report
     P(flip | condition) and relative risk with an id-level bootstrap CI.
  4. A determinism control: pairs whose dialect question is textually identical
     to the Standard one must never flip (greedy decoding).

Run from vialect-bench/ :
    python scripts/rebuttal/n2_qa_error_taxonomy.py
Outputs -> paper_artifacts/rebuttal/n2_qa_error_taxonomy/
"""

from __future__ import annotations

import difflib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from n1_qa_em_analysis import (  # noqa: E402  (reuse the exact paper metrics)
    DIALECT_ORDER, EXPECTED_MODELS, MODEL_LABELS, exact_match, normalize_answer, token_f1,
)

ROOT = Path(".")
PROBE_PATH = ROOT / "data" / "Finalized" / "probe_dialects.jsonl"
FINAL_PATH = ROOT / "data" / "vialectbench_finalized_6.json"
PRED_DIR = ROOT / "outputs" / "direct_prompting"
OUT_DIR = ROOT / "paper_artifacts" / "rebuttal" / "n2_qa_error_taxonomy"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Lexicons ────────────────────────────────────────────────────────────────
# Interrogative syllables, Standard + regional (chi/mô/răng/rứa-free; see lexicon xlsx).
# "mấy" is deliberately excluded: in PNT3 it is the plural marker (Mấy toán hạng = các toán hạng).
WH = {"gì", "chi", "nào", "mô", "đâu", "sao", "răng", "ai", "bao", "nhiêu"}
STOP = {
    "và", "của", "là", "có", "được", "các", "những", "một", "thì", "mà", "đã", "sẽ",
    "cũng", "này", "đó", "ở", "trong", "không", "cho", "với", "để", "bị", "từ", "như",
    "khi", "vào", "ra", "lên", "về", "người", "nên", "rằng", "nhưng", "hay", "hoặc",
    "thế", "bởi", "do", "tại", "vì", "nó", "ấy", "kia", "đang", "mấy", "các",
}
RNG = np.random.default_rng(0)


def syl(text: str) -> list[str]:
    """Lower-cased syllable tokens (Vietnamese syllables are whitespace-separated)."""
    return re.sub(r"[^\w\s]", " ", str(text).lower()).split()


def in_text(needle_norm: str, hay_norm: str) -> bool:
    return bool(needle_norm) and f" {needle_norm} " in f" {hay_norm} "


# ── Loading ─────────────────────────────────────────────────────────────────
def load_probe() -> dict[str, dict]:
    """Context/gold from probe_dialects.jsonl; questions from vialectbench_finalized_6.json.

    NOTE: in the checked-in probe_dialects.jsonl, 188/600 QA dialect slots have an empty
    question (and 7 differ from the finalized text), yet the saved predictions clearly
    answer the finalized rewrites (e.g. QA_16173/PNT3 echoes "như răng rựa", which exists
    only in the finalized file).  The finalized file is therefore the question source.
    """
    probe = {}
    for line in PROBE_PATH.open(encoding="utf-8"):
        r = json.loads(line)
        if r["task"] == "qa":
            probe[r["id"]] = {"context": r["variants"]["standard"]["context"],
                              "q": {"standard": r["variants"]["standard"]["question"]}, "gold": r["answers"]}
    n_fill = 0
    for r in json.load(FINAL_PATH.open(encoding="utf-8")):
        if r["task"] == "QA" and r["sample_id"] in probe:
            probe[r["sample_id"]]["q"][r["target_dialect"]] = r["dialect_text"].strip()
            n_fill += 1
    print(f"[load] filled {n_fill} dialect questions from {FINAL_PATH.name}")
    return probe


def load_predictions() -> pd.DataFrame:
    rows = []
    for slug, label in EXPECTED_MODELS:
        for line in (PRED_DIR / f"{slug}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            if r["task"] == "qa":
                rows.append((label, r["id"], r["variant"], r["prediction"], r["gold"]))
    return pd.DataFrame(rows, columns=["model", "id", "variant", "pred", "gold"])


# ── Question-level features (model independent) ─────────────────────────────
def question_features(std_q: str, dia_q: str, ctx: str) -> dict:
    s, d = syl(std_q), syl(dia_q)
    ctx_set = set(syl(ctx))
    wh_changed = Counter(t for t in s if t in WH) != Counter(t for t in d if t in WH)

    # Std-side tokens that were replaced/deleted in the dialect question
    sm = difflib.SequenceMatcher(a=s, b=d, autojunk=False)
    removed = [t for op, i1, i2, _, _ in sm.get_opcodes() if op in ("replace", "delete") for t in s[i1:i2]]
    anchors_lost = [t for t in removed if t in ctx_set and t not in WH and t not in STOP and len(t) > 1]

    def overlap(q):  # share of content syllables of q found in the passage
        c = [t for t in q if t not in WH and t not in STOP]
        return sum(t in ctx_set for t in c) / len(c) if c else np.nan

    return {
        "q_changed": s != d,
        "wh_changed": wh_changed,
        "anchor_lost": bool(anchors_lost) and not wh_changed,
        "anchor_and_wh": bool(anchors_lost) and wh_changed,
        "anchors_lost": "|".join(anchors_lost),
        "d_overlap": overlap(s) - overlap(d),  # >0: dialect question matches passage worse
        "std_wh": "|".join(t for t in s if t in WH),
        "dia_wh": "|".join(t for t in d if t in WH),
    }


# ── Prediction-level features (per flip) ────────────────────────────────────
def sentence_spans(ctx: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"[^.!?\n]+[.!?]?", ctx)]


def locate(norm_ctx_text: str, span_norm: str) -> int:
    return norm_ctx_text.find(span_norm) if span_norm else -1


def prediction_features(pred, golds, dia_q: str, ctx: str) -> dict:
    p = normalize_answer(pred)
    g_list = [normalize_answer(g) for g in golds]
    ctx_n = normalize_answer(ctx)
    q_n = normalize_answer(dia_q)
    f1 = token_f1(pred, golds)

    gold_best = max(g_list, key=lambda g: token_f1(g, [p]) if p else 0)
    contains = bool(p) and (in_text(gold_best, p) or in_text(p, gold_best))
    grounded = in_text(p, ctx_n)
    echo = bool(p) and not grounded and in_text(p, q_n)   # answer is a piece of the (dialectal) question
    echo_partial = bool(p) and in_text(p, q_n)

    # same-sentence test: does the prediction fall in the sentence that holds gold?
    same_sent = False
    gpos, ppos = locate(ctx_n, gold_best), locate(ctx_n, p)
    if grounded and gpos >= 0:
        sents = [s for s in re.split(r"[.!?\n]+", ctx_n) if s.strip()]
        same_sent = any(in_text(gold_best, s) and in_text(p, s) for s in sents)

    if not p:
        kind = "empty"
    elif echo or (echo_partial and f1 == 0):
        kind = "echoes_question"
    elif not grounded and f1 == 0:
        kind = "ungrounded"
    elif contains or f1 > 0:
        kind = "boundary_near_miss"        # gold region WAS found -> alignment succeeded
    elif same_sent:
        kind = "right_sentence_wrong_span"  # evidence sentence found, wrong constituent
    else:
        kind = "wrong_region"               # evidence not found (only kind that supports Type B)
    ratio = len(p.split()) / max(1, len(gold_best.split()))
    return {"pred_kind": kind, "f1": f1, "len_ratio": ratio,
            "extent": "over-extracts" if ratio > 1.2 else "under-extracts" if ratio < 0.8 else "same length"}


def attribute(row) -> str:
    """Primary cause, from question-side evidence + where the wrong answer landed."""
    wh, anchor = row["wh_changed"], row["anchor_lost"] or row["anchor_and_wh"]
    if wh and anchor:
        return "A+B ambiguous (wh + anchor both rewritten)"
    if wh:
        return "A: interrogative not understood"
    if anchor:
        return "B: lexical anchor lost" if row["pred_kind"] in ("wrong_region", "ungrounded") \
            else "B-candidate, but gold region found"
    return "Other (no wh/anchor change)"


# ── Statistics ──────────────────────────────────────────────────────────────
def rel_risk(df: pd.DataFrame, flag: str, ref_mask=None, n_boot=2000):
    """P(flip|flag) vs P(flip|~flag) among Standard-correct, question-changed pairs; id-bootstrap CI."""
    ids = df["id"].unique()
    by_id = {i: g for i, g in df.groupby("id")}

    def rr(sub):
        a, b = sub[sub[flag]], sub[~sub[flag]]
        if len(a) == 0 or len(b) == 0 or b["flip"].mean() == 0:
            return np.nan
        return a["flip"].mean() / b["flip"].mean()

    point = rr(df)
    boots = [rr(pd.concat([by_id[i] for i in RNG.choice(ids, len(ids))])) for _ in range(n_boot)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return point, lo, hi


def main() -> None:
    probe, preds = load_probe(), load_predictions()
    print(f"[load] {len(probe)} QA cases, {len(preds)} prediction rows")

    # ---- build matched (model, id, dialect) pairs ---------------------------------------
    std = preds[preds.variant == "standard"].set_index(["model", "id"])
    dia = preds[preds.variant.isin(DIALECT_ORDER)]
    recs = []
    for r in dia.itertuples():
        s = std.loc[(r.model, r.id)]
        pr = probe[r.id]
        std_ok = exact_match(s["pred"], pr["gold"])
        dia_ok = exact_match(r.pred, pr["gold"])
        recs.append({
            "model": r.model, "id": r.id, "dialect": r.variant, "std_pred": s["pred"], "dia_pred": r.pred,
            "gold": " || ".join(pr["gold"]), "std_q": pr["q"]["standard"], "dia_q": pr["q"][r.variant],
            "std_ok": std_ok, "dia_ok": dia_ok, "flip": int(std_ok == 1 and dia_ok == 0),
            "beneficial": int(std_ok == 0 and dia_ok == 1),
        })
    pairs = pd.DataFrame(recs)
    qf = pd.DataFrame([question_features(r.std_q, r.dia_q, probe[r.id]["context"]) for r in pairs.itertuples()])
    pairs = pd.concat([pairs, qf], axis=1)

    # ---- control 1: unchanged question must not flip ---------------------------------------
    unchanged = pairs[~pairs.q_changed & (pairs.std_ok == 1)]
    print(f"[control] Standard-correct pairs with textually IDENTICAL question: {len(unchanged)}; "
          f"flips among them: {int(unchanged.flip.sum())} (expected ~0 under greedy decoding)")

    total_flips = int(pairs.flip.sum())
    flips_all = pairs[pairs.flip == 1].copy()
    flips = flips_all[flips_all.q_changed].copy()
    print(f"[flips] harmful flips (EM) total={total_flips}; with a genuinely rewritten question={len(flips)}")

    # ---- per-flip prediction features + attribution -------------------------------------------------
    pf = pd.DataFrame([
        prediction_features(r.dia_pred, probe[r.id]["gold"], r.dia_q, probe[r.id]["context"])
        for r in flips.itertuples()
    ], index=flips.index)
    flips = pd.concat([flips, pf], axis=1)
    flips["cause"] = flips.apply(attribute, axis=1)

    # ---- table 1: where did the wrong answer land? (alignment diagnostics) -------------------------------
    t1 = flips.pred_kind.value_counts().rename_axis("wrong-answer type").reset_index(name="n")
    t1["%"] = (100 * t1.n / t1.n.sum()).round(1)
    t1["reading"] = t1["wrong-answer type"].map({
        "boundary_near_miss": "gold region found -> alignment OK, boundary error",
        "right_sentence_wrong_span": "evidence sentence found -> alignment OK, wrong constituent",
        "echoes_question": "answer copied from the dialectal question -> question not parsed",
        "wrong_region": "evidence not located -> only outcome compatible with Type B",
        "ungrounded": "span absent from passage and question",
        "empty": "no span",
    })

    # ---- table 2: attribution -------------------------------------------------------------------------------
    t2 = flips.cause.value_counts().rename_axis("primary cause").reset_index(name="n")
    t2["%"] = (100 * t2.n / t2.n.sum()).round(1)

    # ---- table 3: base-rate control (the sharp test) ---------------------------------------------------------
    pop = pairs[(pairs.std_ok == 1) & pairs.q_changed].copy()
    pop["only_anchor"] = pop.anchor_lost
    rows = []
    for wh in (True, False):
        for anc in (True, False):
            if wh:
                m = pop.wh_changed & ((pop.anchor_lost | pop.anchor_and_wh) == anc)
            else:
                m = ~pop.wh_changed & (pop.anchor_lost == anc)
            sub = pop[m]
            rows.append({"interrogative rewritten": wh, "content anchor rewritten": anc, "n pairs": len(sub),
                         "flips": int(sub.flip.sum()),
                         "P(flip) %": round(100 * sub.flip.mean(), 1) if len(sub) else np.nan})
    t3 = pd.DataFrame(rows)
    rr, lo, hi = rel_risk(pop, "wh_changed")
    print(f"[RR] interrogative rewritten vs not: RR={rr:.2f}  95% id-bootstrap CI [{lo:.2f}, {hi:.2f}]")
    pop["any_anchor"] = pop.anchor_lost | pop.anchor_and_wh
    rr2, lo2, hi2 = rel_risk(pop, "any_anchor")
    print(f"[RR] anchor rewritten vs not:        RR={rr2:.2f}  95% id-bootstrap CI [{lo2:.2f}, {hi2:.2f}]")

    # ---- table 3c: marginal contrasts with formal hypothesis tests -------------------------------------------
    # The 2x2 in T3 has very unequal group sizes, so its two marginal contrasts are tested
    # explicitly: interrogative rewritten (294/1307 vs 27/411) and content anchor rewritten
    # (53/257 vs 268/1461).  Pairs sharing a question id are dependent (10 models x 6 dialects
    # ask about the same source question), so next to the naive tests (which treat pairs as
    # independent and are therefore anti-conservative) we report a question-id cluster
    # bootstrap: 10,000 resamples of the ids, seed 0.
    def marginal_tests(df: pd.DataFrame, flag: str, label: str, n_boot: int = 10_000) -> dict:
        k1, n1 = int(df.loc[df[flag], "flip"].sum()), int(df[flag].sum())
        k0, n0 = int(df.loc[~df[flag], "flip"].sum()), int((~df[flag]).sum())
        p1, p0 = k1 / n1, k0 / n0
        p_pool = (k1 + k0) / (n1 + n0)
        z = (p1 - p0) / np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n0))
        p_z = 2 * norm.sf(abs(z))
        p_chi2 = chi2_contingency([[k1, n1 - k1], [k0, n0 - k0]], correction=False)[1]
        p_fisher = fisher_exact([[k1, n1 - k1], [k0, n0 - k0]])[1]
        g = df.groupby([df["id"], flag])["flip"].agg(["sum", "size"]).unstack(fill_value=0)
        kT, kF = g[("sum", True)].to_numpy(), g[("sum", False)].to_numpy()
        nT, nF = g[("size", True)].to_numpy(), g[("size", False)].to_numpy()
        diffs, rrs = np.empty(n_boot), np.empty(n_boot)
        for b in range(n_boot):
            idx = RNG.integers(0, len(kT), len(kT))
            a1, b1 = kT[idx].sum(), nT[idx].sum()
            a0, b0 = kF[idx].sum(), nF[idx].sum()
            diffs[b] = a1 / b1 - a0 / b0
            rrs[b] = (a1 / b1) / (a0 / b0) if a0 else np.nan
        p_boot = 2 * min((np.sum(diffs <= 0) + 1) / (n_boot + 1),
                         (np.sum(diffs >= 0) + 1) / (n_boot + 1))
        dlo, dhi = np.percentile(diffs, [2.5, 97.5])
        rlo, rhi = np.nanpercentile(rrs, [2.5, 97.5])
        return {
            "contrast": label,
            "rewritten": f"{k1}/{n1} ({100 * p1:.1f}%)",
            "not rewritten": f"{k0}/{n0} ({100 * p0:.1f}%)",
            "diff (pp)": round(100 * (p1 - p0), 1),
            "risk ratio": round(p1 / p0, 2),
            "95% CI RR (cluster boot)": f"[{rlo:.2f}, {rhi:.2f}]",
            "z": round(float(z), 2),
            "p (two-prop z)": f"{p_z:.2g}",
            "p (Fisher exact)": f"{p_fisher:.2g}",
            "95% CI diff (cluster boot, pp)": f"[{100 * dlo:.1f}, {100 * dhi:.1f}]",
            "p (cluster boot)": f"{p_boot:.2g}",
        }

    t3c = pd.DataFrame([
        marginal_tests(pop, "wh_changed", "interrogative (wh) word rewritten"),
        marginal_tests(pop, "any_anchor", "content anchor rewritten"),
    ])
    t3c.to_csv(OUT_DIR / "t3c_marginal_tests.csv", index=False)
    print("\n== T3c marginal contrasts, hypothesis tests "
          "(naive p anti-conservative: pairs clustered by question id) ==\n",
          t3c.to_string(index=False))
    ext = flips.groupby("extent").size().rename("n").reset_index()
    print("\n[extent of wrong span]\n", ext.to_string(index=False))

    # ---- scope check + breakdown of the headline rate -----------------------------------------------------------
    # Universe: QA only (100 questions); all 10 models; all 6 dialects (PNB, PNN, PNT1-4);
    # Standard-correct (EM) pairs whose dialect question differs from the Standard question.
    def flip_table(by):
        g = pop.groupby([by, "wh_changed"]).flip.agg(["sum", "size"]).unstack(fill_value=0)
        out = pd.DataFrame({
            "flips|wh": g[("sum", True)], "n|wh": g[("size", True)],
            "flip%|wh": (100 * g[("sum", True)] / g[("size", True)]).round(1),
            "flips|no-wh": g[("sum", False)], "n|no-wh": g[("size", False)],
            "flip%|no-wh": (100 * g[("sum", False)] / g[("size", False)].replace(0, np.nan)).round(1),
        })
        return out.reset_index()
    tot = pop.groupby("wh_changed").flip.agg(["sum", "size"])
    print(f"[scope] QA only | models={pop.model.nunique()} | dialects={sorted(pop.dialect.unique())} | "
          f"universe={len(pop)} Std-correct pairs with rewritten question")
    print(f"[scope] pooled: wh rewritten {int(tot.loc[True,'sum'])}/{int(tot.loc[True,'size'])} = "
          f"{100*tot.loc[True,'sum']/tot.loc[True,'size']:.1f}% ; not rewritten {int(tot.loc[False,'sum'])}/"
          f"{int(tot.loc[False,'size'])} = {100*tot.loc[False,'sum']/tot.loc[False,'size']:.1f}%")
    # Mantel-Haenszel risk ratio stratified by dialect: removes the confound that the
    # "interrogative NOT rewritten" pairs sit mostly in the mild dialects (PNB/PNN/PNT1).
    num = den = 0.0
    for _, g in pop.groupby("dialect"):
        a, n1 = g[g.wh_changed].flip.sum(), g.wh_changed.sum()
        c, n0 = g[~g.wh_changed].flip.sum(), (~g.wh_changed).sum()
        if n1 and n0:
            num += a * n0 / (n1 + n0)
            den += c * n1 / (n1 + n0)
    print(f"[MH] within-dialect risk ratio (interrogative rewritten vs not) = {num/den:.2f}")
    pooled = pd.DataFrame([
        {"interrogative rewritten": True, "flips": int(tot.loc[True, "sum"]), "pairs": int(tot.loc[True, "size"]),
         "flip rate %": round(100 * tot.loc[True, "sum"] / tot.loc[True, "size"], 1)},
        {"interrogative rewritten": False, "flips": int(tot.loc[False, "sum"]), "pairs": int(tot.loc[False, "size"]),
         "flip rate %": round(100 * tot.loc[False, "sum"] / tot.loc[False, "size"], 1)},
    ])
    pooled["risk ratio (pooled)"] = round(rr, 2)
    pooled["95% CI (bootstrap over questions)"] = f"[{lo:.2f}, {hi:.2f}]"
    pooled["risk ratio (dialect-matched, MH)"] = round(num / den, 2)
    pooled.to_csv(OUT_DIR / "t6_interrogative_flip_rate_pooled.csv", index=False)
    print("\n== T6 pooled headline claim ==\n", pooled.to_string(index=False))
    t5_model, t5_dialect = flip_table("model"), flip_table("dialect")
    t5_model.to_csv(OUT_DIR / "t5_flip_rate_by_model.csv", index=False)
    t5_dialect.to_csv(OUT_DIR / "t5_flip_rate_by_dialect.csv", index=False)
    print("\n== T5a flip rate by model ==\n", t5_model.to_string(index=False))
    print("\n== T5b flip rate by dialect ==\n", t5_dialect.to_string(index=False))

    # share of flips with wh change vs share among preserved-correct pairs (the "97.8%" caveat)
    kept = pop[pop.flip == 0]
    base = pd.DataFrame({
        "group": ["harmful flips", "preserved-correct pairs"],
        "n": [len(flips), len(kept)],
        "% with interrogative rewritten": [round(100 * flips.wh_changed.mean(), 1), round(100 * kept.wh_changed.mean(), 1)],
        "% with lexical anchor rewritten": [round(100 * (flips.anchor_lost | flips.anchor_and_wh).mean(), 1),
                                            round(100 * (kept.anchor_lost | kept.anchor_and_wh).mean(), 1)],
        "mean d_overlap (q-passage)": [round(flips.d_overlap.mean(), 3), round(kept.d_overlap.mean(), 3)],
    })

    # ---- table 4: by dialect, by model ---------------------------------------------------------------------------
    by_d = pairs[pairs.dialect.isin(DIALECT_ORDER)].groupby("dialect").apply(
        lambda g: pd.Series({
            "std-correct pairs": int((g.std_ok == 1).sum()),
            "flips (all)": int(g.flip.sum()),
            "flips w/ rewritten q": int((g.flip.eq(1) & g.q_changed).sum()),
            "% wh-changed among those": round(100 * g[g.flip.eq(1) & g.q_changed].wh_changed.mean(), 1),
        }), include_groups=False).reindex(DIALECT_ORDER).reset_index()

    ex = flips[(flips.cause.str.startswith("A")) & (flips.pred_kind == "echoes_question")].head(5)

    # ---- write ---------------------------------------------------------------------------------------------------
    cols = ["model", "id", "dialect", "std_q", "dia_q", "gold", "std_pred", "dia_pred", "std_wh", "dia_wh",
            "anchors_lost", "pred_kind", "cause"]
    flips[cols].to_csv(OUT_DIR / "qa_flip_taxonomy_cases.csv", index=False)
    for name, t in [("t1_wrong_answer_type", t1), ("t2_attribution", t2), ("t3_base_rate_control", t3),
                    ("t3b_flip_vs_preserved", base), ("t4_by_dialect", by_d)]:
        t.to_csv(OUT_DIR / f"{name}.csv", index=False)

    pd.set_option("display.width", 200, "display.max_colwidth", 80)
    print("\n== T1 where the wrong answer landed ==\n", t1.to_string(index=False))
    print("\n== T2 primary cause ==\n", t2.to_string(index=False))
    print("\n== T3 base-rate control (Std-correct pairs, question rewritten) ==\n", t3.to_string(index=False))
    print("\n== T3b flips vs preserved ==\n", base.to_string(index=False))
    print("\n== T4 by dialect ==\n", by_d.to_string(index=False))
    print("\n== sample echo cases ==\n", ex[["model", "id", "dialect", "dia_q", "gold", "dia_pred"]].to_string(index=False))
    print(f"\n[done] cases + tables -> {OUT_DIR}")


if __name__ == "__main__":
    main()
