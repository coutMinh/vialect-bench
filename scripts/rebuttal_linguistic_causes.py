"""
scripts/rebuttal_linguistic_causes.py
=====================================
Rebuttal analysis for T5 (aS43 Q6): which linguistic features of the dialectal
rewrites cause LLM failures?  Uses only saved artifacts -- no inference.

Unit of analysis: a *harmful flip* = a (model, question, dialect) triple that the model
answers correctly on the Standard input and incorrectly on the dialectal rewrite
(accuracy for ER/NLI/MCQA, exact match for QA -- the paper's flip definition).

Linguistic annotation: every standard->dialect substitution span of every rewrite, with a
lexicon category (outputs/lexical_substitution_analysis/dialectal_substitution_records.csv).

Why this is more than a list of examples -- three controls:
  1. Base rate.   A category is "implicated" only if flip rate is higher WITH it than
                  WITHOUT it (not merely frequent among flips).
  2. Confounds.   Categories co-occur with each other and with hard dialects/tasks, so we
                  fit a logistic model with all categories + task + dialect + model fixed
                  effects and report adjusted odds ratios (95% CI: bootstrap over questions).
  3. Minimal pairs. Rewrites with exactly ONE substitution span isolate a single phenomenon;
                  we report their flip rates and mine concrete cases from them.

Run from vialect-bench/ :
    python scripts/rebuttal_linguistic_causes.py
Outputs -> paper_artifacts/direct_prompting/rebuttal_t5/
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rebuttal_qa_em_analysis import DIALECT_ORDER, EXPECTED_MODELS, exact_match  # noqa: E402

ROOT = Path(".")
PRED_DIR = ROOT / "outputs" / "direct_prompting"
SUBS_PATH = ROOT / "outputs" / "lexical_substitution_analysis" / "dialectal_substitution_records.csv"
FINAL_PATH = ROOT / "data" / "vialectbench_finalized_6.json"
OUT_DIR = ROOT / "paper_artifacts" / "direct_prompting" / "rebuttal_t5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TASK_OF = {"mcqa": "MCQA", "nli": "NLI", "qa": "QA", "sentiment": "ER"}
# Spans that are not linguistic substitutions (annotation noise / unclassifiable)
DROP_CATEGORIES = {"Noise/Non-linguistic", "Unknown", "Out-of-scope"}
CATS = ["Interrogatives", "Negation", "Function words (other)", "Pronouns", "Demonstratives/Deixis",
        "Connectives/Aspect markers", "Kinship/Honorific terms", "Predicate vocabulary",
        "Discourse particles", "Orthographic variant", "Idiomatic expressions"]
SHORT = {c: c.split("/")[0].split(" ")[0].replace("Kinship", "Kinship").lower() for c in CATS}
SHORT.update({"Negation": "negation", "Function words (other)": "function", "Connectives/Aspect markers": "connective",
              "Demonstratives/Deixis": "demonstrative", "Predicate vocabulary": "predicate",
              "Discourse particles": "particle", "Orthographic variant": "orthographic",
              "Idiomatic expressions": "idiom", "Kinship/Honorific terms": "kinship",
              "Interrogatives": "interrogative", "Pronouns": "pronoun"})



# ── category refinement ─────────────────────────────────────────────────────
# The released lexicon labels are noisy in two ways that matter for a causal reading:
#  (i) "nào→mô" etc. are frequently co-labelled "Negation/Function words" as well as
#      "Interrogatives" (the regional "mô" also behaves as a function word);
#  (ii) "Negation/Function words" mixes true negation (không→nỏ) with plural/classifier
#      words (các→mấy, cái→cấy).
# We therefore relabel deterministically from the span text itself.
WH = {"gì", "chi", "nào", "mô", "đâu", "sao", "răng", "ai", "bao", "nhiêu"}
NEG_STD = {"không", "chưa", "chẳng", "đừng", "chả", "khỏi"}
NEG_DIA = {"nỏ", "hông", "hổng", "chả", "chẳng", "khung", "không", "chưa", "đừng", "khỏi", "kệ"} - {"kệ"}


def toks(x) -> set[str]:
    return set(str(x).lower().replace("∅", " ").split()) if isinstance(x, str) else set()


def refine(std, dia, cat: str) -> list[str]:
    cats = [c.strip() for c in cat.split(";")]
    if toks(std) & WH or toks(dia) & WH:
        return ["Interrogatives"]
    if "Negation/Function words" in cats:
        is_neg = bool(toks(std) & NEG_STD) or bool(toks(dia) & NEG_DIA)
        return [c for c in cats if c != "Negation/Function words"] + (["Negation"] if is_neg else ["Function words (other)"])
    return cats

# ── load ────────────────────────────────────────────────────────────────────
def correct(task: str, pred, gold) -> int:
    if task == "QA":
        return int(exact_match(pred, gold) == 1.0)
    return int(str(pred).strip().lower() == str(gold).strip().lower())


def misaligned_rewrites(thr: float = 0.3) -> set[tuple[str, str]]:
    """Rewrites whose dialect text shares <30% of its word types with the Standard source.

    Audit finding: 6/2,400 finalized rewrites (all PNT2/PNT3; 4 are EXPERT_AUTO_PASS, i.e. never
    reviewed) are a different sentence from their source.  They are excluded from all T5 statistics.
    """
    tk = lambda x: set(re.sub(r"[^\w\s]", " ", str(x).lower()).split())
    bad = set()
    for r in json.load(FINAL_PATH.open(encoding="utf-8")):
        std = r["hypothesis"] if r["task"] == "NLI" else r["original_text"]
        a, b = tk(std), tk(r["dialect_text"])
        if len(a & b) / max(1, len(a | b)) < thr:
            bad.add((r["sample_id"], r["target_dialect"]))
    return bad


def load_pairs() -> pd.DataFrame:
    rows = []
    for slug, label in EXPECTED_MODELS:
        recs = [json.loads(l) for l in (PRED_DIR / f"{slug}.jsonl").open(encoding="utf-8")]
        std = {r["id"]: r for r in recs if r["variant"] == "standard"}
        for r in recs:
            if r["variant"] == "standard":
                continue
            s, task = std[r["id"]], TASK_OF[r["task"]]
            rows.append((label, r["id"], task, r["variant"], correct(task, s["prediction"], s["gold"]),
                         correct(task, r["prediction"], r["gold"]), str(s["prediction"]), str(r["prediction"]),
                         str(r["gold"])))
    p = pd.DataFrame(rows, columns=["model", "id", "task", "dialect", "std_ok", "dia_ok", "std_pred", "dia_pred", "gold"])
    p["flip"] = ((p.std_ok == 1) & (p.dia_ok == 0)).astype(int)
    bad = misaligned_rewrites()
    drop = p.apply(lambda r: (r["id"], r["dialect"]) in bad, axis=1)
    print(f"[audit] excluding {len(bad)} misaligned rewrites ({int(drop.sum())} model-pairs): {sorted(bad)}")
    return p[~drop].reset_index(drop=True)


def load_rewrite_features() -> pd.DataFrame:
    s = pd.read_csv(SUBS_PATH)
    s = s[~s.category.isin(DROP_CATEGORIES)].copy()
    s["cats"] = [refine(a, b, c) for a, b, c in zip(s.standard_span, s.dialect_span, s.category)]
    s["category"] = s.cats.apply(lambda xs: xs[0])
    g = s.groupby(["sample_id", "target_dialect"])
    f = pd.DataFrame({
        "n_spans": g.size(),
        "cats": g.cats.apply(lambda c: sorted({x for xs in c for x in xs})),
        "pairs": g.apply(lambda d: " | ".join(f"{a}→{b}" for a, b in zip(d.standard_span.fillna("∅"), d.dialect_span.fillna("∅")))),
    }).reset_index().rename(columns={"sample_id": "id", "target_dialect": "dialect"})
    for c in CATS:
        f[SHORT[c]] = f.cats.apply(lambda xs, c=c: int(c in xs))
    f["n_cats"] = f.cats.apply(len)
    return f


# ── stats helpers ───────────────────────────────────────────────────────────
def rate_table(df: pd.DataFrame, flag: str) -> dict:
    a, b = df[df[flag] == 1], df[df[flag] == 0]
    return {"n_with": len(a), "flip%_with": 100 * a.flip.mean() if len(a) else np.nan,
            "n_without": len(b), "flip%_without": 100 * b.flip.mean() if len(b) else np.nan}


def logit_coefs(X: np.ndarray, y: np.ndarray, ridge: float = 1e-4, iters: int = 50) -> np.ndarray:
    """Logistic regression by Newton/IRLS (numpy only; tiny ridge for stability). Returns coefs (no intercept)."""
    X = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (y - mu) - ridge * w
        H = X.T @ (X * (mu * (1 - mu))[:, None]) + ridge * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w[1:]


def main() -> None:
    pairs, feats = load_pairs(), load_rewrite_features()
    d = pairs.merge(feats, on=["id", "dialect"], how="inner")
    base = d[d.std_ok == 1].copy()           # Standard-correct pairs whose rewrite has >=1 linguistic span
    base["span_cnt"] = np.minimum(base.n_spans, 8)
    print(f"[data] pairs={len(pairs)} | with annotated spans={len(d)} | Standard-correct universe={len(base)} "
          f"| flips={int(base.flip.sum())} ({100*base.flip.mean():.1f}%) | rewrites={base[['id','dialect']].drop_duplicates().shape[0]}")
    print(base.groupby("task").flip.agg(["sum", "size", "mean"]).round(3).to_string())

    # ---- T1: raw rates per category + adjusted odds ratios ----------------------------------
    cat_cols = [SHORT[c] for c in CATS]
    rows = []
    for c in cat_cols:
        r = rate_table(base, c)
        r["category"] = c
        r["share of rewrites %"] = 100 * base.drop_duplicates(["id", "dialect"])[c].mean()
        rows.append(r)
    t1 = pd.DataFrame(rows).set_index("category")

    def fit_or(df: pd.DataFrame, num_cols: list[str], fe=("task", "dialect", "model")) -> pd.Series:
        X = pd.concat([df[num_cols].astype(float), pd.get_dummies(df[list(fe)], drop_first=True).astype(float)], axis=1)
        coefs = logit_coefs(X.values, df.flip.values.astype(float))
        return pd.Series(np.exp(coefs[: len(num_cols)]), index=num_cols)

    rng = np.random.default_rng(0)
    groups = {i: g for i, g in base.groupby("id")}
    ids = np.array(list(groups))

    def boot_or(num_cols, n_boot=200):
        out = []
        for _ in range(n_boot):
            samp = pd.concat([groups[i] for i in rng.choice(ids, len(ids))], ignore_index=True)
            try:
                out.append(fit_or(samp, num_cols))
            except Exception:
                pass
        return pd.DataFrame(out)

    point = fit_or(base, cat_cols)
    boots = boot_or(cat_cols)
    for c in cat_cols:
        t1.loc[c, "adj OR"] = point[c]
        t1.loc[c, "OR 95% lo"], t1.loc[c, "OR 95% hi"] = np.percentile(boots[c], [2.5, 97.5])
        t1.loc[c, "p"] = 2 * min((boots[c] <= 1).mean(), (boots[c] >= 1).mean())   # bootstrap two-sided
    t1 = t1.round(3).sort_values("adj OR", ascending=False)
    t1.to_csv(OUT_DIR / "t1_category_flip_rate_and_adjusted_or.csv")
    print("\n== T1 category effect (Standard-correct pairs; adj OR from logit w/ task+dialect+model FE, cluster SE) ==\n",
          t1[["share of rewrites %", "n_with", "flip%_with", "flip%_without", "adj OR", "OR 95% lo", "OR 95% hi", "p"]].round(2).to_string())

    # ---- T2: by task ------------------------------------------------------------------------------
    rows = []
    for task, g in base.groupby("task"):
        for c in cat_cols:
            r = rate_table(g, c)
            if r["n_with"] >= 30 and r["n_without"] >= 30:
                rows.append({"task": task, "category": c, **r})
    t2 = pd.DataFrame(rows).round(1)
    t2.to_csv(OUT_DIR / "t2_category_by_task.csv", index=False)
    print("\n== T2 flip% with vs without category, by task (n>=30 both) ==\n", t2.to_string(index=False))

    # ---- T3: dose-response (compound shifts) -------------------------------------------------------
    base["spans_bin"] = pd.cut(base.n_spans, [0, 1, 2, 3, 5, 99], labels=["1", "2", "3", "4-5", "6+"])
    t3 = base.groupby("spans_bin").flip.agg(["sum", "size", "mean"]).reset_index()
    t3["flip%"] = (100 * t3["mean"]).round(1)
    t3 = t3.drop(columns="mean")
    or_span = fit_or(base, ["span_cnt"])["span_cnt"]
    bs = boot_or(["span_cnt"], n_boot=200)["span_cnt"]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    t3.to_csv(OUT_DIR / "t3_dose_response_spans.csv", index=False)
    print(f"\n== T3 flip rate by number of substitution spans in the rewrite ==\n{t3.to_string(index=False)}"
          f"\n[adjusted] each extra span (capped at 8): OR={or_span:.2f} [{lo:.2f}, {hi:.2f}]")
    dens = (pairs[["id", "dialect"]].drop_duplicates().merge(feats, on=["id", "dialect"], how="left")
            .assign(n_spans=lambda x: x.n_spans.fillna(0)).groupby("dialect").n_spans.mean().reindex(DIALECT_ORDER).round(2))
    dens.to_csv(OUT_DIR / "t3b_mean_spans_per_rewrite_by_dialect.csv")
    print("\n[mean substitution spans per rewrite, by dialect]\n", dens.to_string())

    # ---- T7: which phenomena make PNT2/PNT3 hard?  prevalence of each category per dialect -----------------------------
    rew = pairs[["id", "dialect"]].drop_duplicates().merge(feats, on=["id", "dialect"], how="left")
    prev = rew.groupby("dialect")[cat_cols].apply(lambda g: 100 * g.fillna(0).mean()).reindex(DIALECT_ORDER).round(1)
    prev["flip% (Std-correct)"] = (100 * base.groupby("dialect").flip.mean()).reindex(DIALECT_ORDER).round(1)
    prev.to_csv(OUT_DIR / "t7_category_prevalence_by_dialect.csv")
    print("\n== T7 % of rewrites containing each category, by dialect ==\n", prev.to_string())

    # ---- T8: NLI polarity signature of negation loss ----------------------------------------------------------------------
    # If a model fails to read "nỏ"/"hông" as negation, an entailment<->contradiction pair should swap labels
    # (polarity reversal), rather than drift to "neutral".
    nli = base[(base.task == "NLI") & (base.flip == 1)].copy()
    nli["gold_l"] = nli.gold.str.lower()
    nli["pred_l"] = nli.dia_pred.str.lower()
    nli["type"] = np.where(((nli.gold_l == "entailment") & (nli.pred_l == "contradiction")) |
                           ((nli.gold_l == "contradiction") & (nli.pred_l == "entailment")), "polarity reversal",
                           np.where(nli.pred_l == "neutral", "to neutral", "from neutral"))
    nli["negation present"] = nli.negation == 1
    t8 = pd.crosstab(nli["negation present"], nli["type"], normalize="index").mul(100).round(1)
    t8["n flips"] = nli.groupby("negation present").size()
    t8.to_csv(OUT_DIR / "t8_nli_flip_type_by_negation.csv")
    print("\n== T8 NLI harmful flips: type of wrong label (row %), negation substituted or not ==\n", t8.to_string())

    # ---- T11: which task does each feature matter for?  + how much of ALL failures do the two features explain? --------------
    base["exposed"] = ((base.interrogative == 1) | (base.negation == 1)).astype(int)
    excess = 0.0
    for (_, _), g in base.groupby(["task", "dialect"]):
        u = g[g.exposed == 0]
        if len(u) >= 20:
            excess += g[g.exposed == 1].flip.sum() - g.exposed.sum() * u.flip.mean()
    summ = pd.DataFrame([{"flips": int(base.flip.sum()),
                          "flips in rewrites with interrogative or negation": int(base[base.exposed == 1].flip.sum()),
                          "share of Std-correct pairs with either": round(100 * base.exposed.mean(), 1),
                          "excess flips vs same task x dialect without either": round(excess),
                          "excess as % of all flips": round(100 * excess / base.flip.sum(), 1),
                          "pairs with either": int(base.exposed.sum()), "flips with either": int(base[base.exposed == 1].flip.sum()),
                          "flip% with either": round(100 * base[base.exposed == 1].flip.mean(), 1),
                          "pairs with neither": int((base.exposed == 0).sum()), "flips with neither": int(base[base.exposed == 0].flip.sum()),
                          "flip% with neither": round(100 * base[base.exposed == 0].flip.mean(), 1)}])
    summ.to_csv(OUT_DIR / "t11a_variance_explained.csv", index=False)
    print("\n== T11a how much of all failures the two features account for ==\n", summ.T.to_string(header=False))
    rows = []
    for tk, g in base.groupby("task"):
        g = g.reset_index(drop=True)
        cols = [c for c in cat_cols if g[c].sum() >= 40]
        pt = fit_or(g, cols, fe=("dialect", "model"))
        grp = {i: x for i, x in g.groupby("id")}
        idl = np.array(list(grp))
        bsr = []
        for _ in range(150):
            try:
                bsr.append(fit_or(pd.concat([grp[i] for i in rng.choice(idl, len(idl))], ignore_index=True), cols, fe=("dialect", "model")))
            except Exception:
                pass
        bsr = pd.DataFrame(bsr)
        for c in cols:
            rows.append({"task": tk, "feature": c, "share of rewrites %": round(100 * g[c].mean()), "adj OR": round(pt[c], 2),
                         "OR 95% lo": round(bsr[c].quantile(.025), 2), "OR 95% hi": round(bsr[c].quantile(.975), 2),
                         "flips in task": int(g.flip.sum()),
                         "% of task flips in rewrites with interrogative/negation": round(100 * g[g.exposed == 1].flip.sum() / g.flip.sum())})
    t11 = pd.DataFrame(rows)
    t11.to_csv(OUT_DIR / "t11b_feature_effects_by_task.csv", index=False)
    print("\n== T11b feature effect by task (adjusted OR; dialect+model FE; CI = bootstrap over questions) ==\n",
          t11[t11.feature.isin(["interrogative", "negation", "orthographic", "demonstrative", "pronoun"])].to_string(index=False))

    # ---- T12: MCQA -- is the negation effect tied to questions whose stem is itself negated? --------------------------------------
    neg_re = re.compile(r"\b(không|chẳng|chả|chưa|đừng)\b", re.I)
    fin_q = {(r["sample_id"], r["target_dialect"]): r for r in json.load(FINAL_PATH.open(encoding="utf-8"))}
    mq = base[(base.task == "MCQA") & (base.negation == 1)].copy()
    mq["stem is negated (Standard)"] = [bool(neg_re.search(fin_q[(i, dl)]["original_text"].split("\nA.")[0])) for i, dl in zip(mq.id, mq.dialect)]
    t12 = mq.groupby("stem is negated (Standard)").flip.agg(["sum", "size"]).assign(**{"flip%": lambda x: (100 * x["sum"] / x["size"]).round(1)})
    t12.to_csv(OUT_DIR / "t12_mcqa_negation_by_negated_stem.csv")
    print(f"\n== T12 MCQA pairs whose rewrite changes a negation (MCQA overall flip% = {100*base[base.task=='MCQA'].flip.mean():.1f}) ==\n", t12.to_string())

    # ---- T4: minimal pairs (exactly one span) ---------------------------------------------------------
    single = base[base.n_spans == 1].copy()
    single["category"] = single.cats.apply(lambda x: x[0] if len(x) == 1 else "multi-label")
    t4 = single.groupby("category").flip.agg(["sum", "size"]).assign(**{"flip%": lambda x: (100 * x["sum"] / x["size"]).round(1)})
    t4 = t4.sort_values("flip%", ascending=False)
    t4.to_csv(OUT_DIR / "t4_single_span_rewrites.csv")
    print(f"\n== T4 rewrites with exactly one substitution span (n pairs={len(single)}, flip%={100*single.flip.mean():.1f}) ==\n",
          t4.to_string())

    # ---- T5: word-pair level ------------------------------------------------------------------------------
    sp = pd.read_csv(SUBS_PATH)
    sp = sp[~sp.category.isin(DROP_CATEGORIES)].copy()
    sp["category"] = [refine(a, b, c)[0] for a, b, c in zip(sp.standard_span, sp.dialect_span, sp.category)]
    sp["std"] = sp.standard_span.fillna("∅").str.lower().str.strip()
    sp["dia"] = sp.dialect_span.fillna("∅").str.lower().str.strip()
    sp["pair"] = sp["std"] + " → " + sp["dia"]
    ex = sp[["sample_id", "target_dialect", "pair", "category"]].rename(columns={"sample_id": "id", "target_dialect": "dialect"})
    ex = ex.drop_duplicates(["id", "dialect", "pair"])
    bp = base.merge(ex, on=["id", "dialect"])
    t5 = bp.groupby("pair").agg(category=("category", "first"), rewrites=("id", lambda s: 0),
                                n=("flip", "size"), flips=("flip", "sum"))
    t5["rewrites"] = bp.groupby("pair").apply(lambda g: g[["id", "dialect"]].drop_duplicates().shape[0])
    t5["flip%"] = (100 * t5.flips / t5.n).round(1)
    t5 = t5[(t5.rewrites >= 5) & (t5.n >= 30)].sort_values("flip%", ascending=False)
    t5.to_csv(OUT_DIR / "t5_word_pair_flip_rates.csv")
    print(f"\n== T5 substitution pairs with >=5 rewrites (overall flip%={100*base.flip.mean():.1f}); top 20 / bottom 5 ==\n",
          t5.head(20).to_string(), "\n...\n", t5.tail(5).to_string())

    # ---- T9: same-sentence word contrasts (item x model matched) ---------------------------------------------------------
    # For a regional form F of Standard word W, compare the SAME model on the SAME question when
    #   (a) the rewrite contains W->F, versus (b) another rewrite of that question leaves W untouched
    #   (or uses another regional form of W).  Sentence content and model are held fixed.
    from math import comb
    def sign_test(b: int, c: int) -> float:
        n = b + c
        if n == 0:
            return np.nan
        k = min(b, c)
        return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)

    sp_all = sp.copy()
    sp_all["std_tokens"] = sp_all["std"].apply(lambda x: set(x.split()))
    rw = sp_all.groupby(["sample_id", "target_dialect"]).agg(pairs=("pair", set), std_tokens=("std_tokens", lambda x: set().union(*x))).reset_index()
    rw = rw.rename(columns={"sample_id": "id", "target_dialect": "dialect"})
    all_rw = pairs[["id", "dialect"]].drop_duplicates().merge(rw, on=["id", "dialect"], how="left")
    all_rw["pairs"] = all_rw.pairs.apply(lambda x: x if isinstance(x, set) else set())
    all_rw["std_tokens"] = all_rw.std_tokens.apply(lambda x: x if isinstance(x, set) else set())
    flipmap = base.set_index(["model", "id", "dialect"]).flip.to_dict()
    models_ok = base.groupby("id").model.unique().to_dict()

    def contrast(pair_a: str, word: str, pair_b: str | None):
        """pair_a rewrites vs (pair_b rewrites | rewrites where `word` is untouched), matched on (model, id)."""
        wtok = word.split()
        rows = []
        for iid, g in all_rw.groupby("id"):
            A = g[g.pairs.apply(lambda x: pair_a in x)].dialect.tolist()
            if pair_b:
                B = g[g.pairs.apply(lambda x: pair_b in x)].dialect.tolist()
            else:
                B = g[g.std_tokens.apply(lambda x: not (set(wtok) & x)) & g.pairs.apply(lambda x: pair_a not in x)].dialect.tolist()
            if not A or not B:
                continue
            for mdl in models_ok.get(iid, []):
                fa = [flipmap[(mdl, iid, d)] for d in A if (mdl, iid, d) in flipmap]
                fb = [flipmap[(mdl, iid, d)] for d in B if (mdl, iid, d) in flipmap]
                if fa and fb:
                    rows.append((max(fa), max(fb), iid, mdl))
        if len(rows) == 0:
            return None
        rdf = pd.DataFrame(rows, columns=["a", "b", "id", "model"])
        r = rdf[["a", "b"]].values.astype(int)
        n_models_worse = int((rdf.groupby("model").apply(lambda g: g.a.mean() - g.b.mean()) > 0).sum())
        b, c = int(((r[:, 0] == 1) & (r[:, 1] == 0)).sum()), int(((r[:, 0] == 0) & (r[:, 1] == 1)).sum())
        return {"form": pair_a, "compared with": pair_b or f"'{word}' left unchanged", "matched (model,question)": len(r), "distinct questions": rdf.id.nunique(), "models where form is worse": f"{n_models_worse}/{rdf.model.nunique()}",
                "error% with form": round(100 * r[:, 0].mean(), 1), "error% comparison": round(100 * r[:, 1].mean(), 1),
                "only form wrong": b, "only comparison wrong": c, "sign-test p": round(sign_test(b, c), 4)}

    specs = [("không → nỏ", "không", "không → hông"), ("không → nỏ", "không", None), ("không → hông", "không", None),
             ("nào → mô", "nào", None), ("thế nào → răng", "thế nào", None), ("gì → chi", "gì", None),
             ("này → ni", "này", None), ("vậy → rứa", "vậy", None), ("tao → tau", "tao", None)]
    t9 = pd.DataFrame([x for x in (contrast(*a) for a in specs) if x])
    # NOTE: superseded by T13. T9 takes max() over all rewrites on each side, which inflates the side with more
    # rewrites (e.g. 'không left unchanged' has up to 4). T13 uses every (form rewrite, comparison rewrite) pair instead.
    t9.to_csv(OUT_DIR / "t9_superseded_max_aggregation.csv", index=False)
    print("\n== T9 same-sentence contrasts (model x question matched) ==\n", t9.to_string(index=False))

    # ---- T10: case studies: one question, six dialect versions, every model's wrong answer ---------------------------------
    fin_all = {(r["sample_id"], r["target_dialect"]): r for r in json.load(FINAL_PATH.open(encoding="utf-8"))}
    case_rows = []
    for iid in ["MCQA_0123_6", "QA_22620", "NLI_5143"]:
        for dia in DIALECT_ORDER:
            g = pairs[(pairs.id == iid) & (pairs.dialect == dia) & (pairs.std_ok == 1)]
            r = fin_all[(iid, dia)]
            case_rows.append({"id": iid, "dialect": dia, "text": r["dialect_text"].replace("\n", " / "),
                              "substitutions": feats[(feats.id == iid) & (feats.dialect == dia)].pairs.squeeze() if len(feats[(feats.id == iid) & (feats.dialect == dia)]) else "",
                              "gold": g.gold.iloc[0] if len(g) else "", "std-correct models": len(g), "now wrong": int(g.flip.sum()),
                              "wrong answers": " ; ".join(f"{a}: {b}" for a, b in zip(g[g.flip == 1].model, g[g.flip == 1].dia_pred))})
    pd.DataFrame(case_rows).to_csv(OUT_DIR / "t10_case_studies.csv", index=False)
    print(f"\n[T10] case studies written to {OUT_DIR / 't10_case_studies.csv'}")

    # ---- T12b: MCQA negation row -- how many distinct questions, and does one item drive it? ------------------------------------
    mq["bucket"] = np.where(mq["stem is negated (Standard)"], "stem negated", "stem not negated")
    rows = []
    for label, sub in [("all", mq), ("excluding MCQA_0123_6", mq[mq.id != "MCQA_0123_6"])]:
        for bkt, g in sub.groupby("bucket"):
            qf = g.groupby("id").flip.sum()
            rows.append({"set": label, "bucket": bkt, "pairs": len(g), "flips": int(g.flip.sum()),
                         "flip%": round(100 * g.flip.mean(), 1), "distinct questions": g.id.nunique(),
                         "questions with >=1 flip": int((qf > 0).sum())})
        rows.append({"set": label, "bucket": "both", "pairs": len(sub), "flips": int(sub.flip.sum()),
                     "flip%": round(100 * sub.flip.mean(), 1), "distinct questions": sub.id.nunique(),
                     "questions with >=1 flip": int((sub.groupby("id").flip.sum() > 0).sum())})
    mcq = base[base.task == "MCQA"]
    for label, sub in [("MCQA all rewrites", mcq), ("MCQA all rewrites excl. MCQA_0123_6", mcq[mcq.id != "MCQA_0123_6"])]:
        rows.append({"set": label, "bucket": "-", "pairs": len(sub), "flips": int(sub.flip.sum()), "flip%": round(100 * sub.flip.mean(), 1),
                     "distinct questions": sub.id.nunique(), "questions with >=1 flip": int((sub.groupby("id").flip.sum() > 0).sum())})
    # adjusted OR for negation in MCQA without that item (same model as T11b)
    g = mcq[mcq.id != "MCQA_0123_6"].reset_index(drop=True)
    cols = [c for c in cat_cols if g[c].sum() >= 40]
    pt = fit_or(g, cols, fe=("dialect", "model"))
    grp = {i: x for i, x in g.groupby("id")}; idl = np.array(list(grp)); bsr = []
    for _ in range(200):
        try:
            bsr.append(fit_or(pd.concat([grp[i] for i in rng.choice(idl, len(idl))], ignore_index=True), cols, fe=("dialect", "model")))
        except Exception:
            pass
    bsr = pd.DataFrame(bsr)
    rows.append({"set": "MCQA negation adj OR excl. MCQA_0123_6", "bucket": "-", "pairs": len(g), "flips": int(g.flip.sum()),
                 "flip%": round(pt["negation"], 2), "distinct questions": round(bsr["negation"].quantile(.025), 2),
                 "questions with >=1 flip": round(bsr["negation"].quantile(.975), 2)})   # flip% col = OR, last two = 95% CI
    t12b = pd.DataFrame(rows)
    t12b.to_csv(OUT_DIR / "t12b_mcqa_negation_distinct_questions.csv", index=False)
    print("\n== T12b MCQA negation row: distinct questions, with/without MCQA_0123_6 (last row: OR and CI in flip%/last two cols) ==\n", t12b.to_string(index=False))

    # ---- T13: question-clustered tests for the word contrasts; strict minimal-pair version -------------------------------------------
    def clustered(rdf: pd.DataFrame, n_perm: int = 20000, n_boot: int = 5000, seed: int = 1) -> dict:
        q = rdf.groupby("id").agg(n=("a", "size"), sa=("a", "sum"), sb=("b", "sum"))
        d = (q.sa - q.sb).values.astype(float); n = q.n.values.astype(float); sa, sb = q.sa.values.astype(float), q.sb.values.astype(float)
        r = np.random.default_rng(seed)
        T = d.sum()
        signs = r.choice([-1.0, 1.0], size=(n_perm, len(d)))
        p = (1 + (np.abs(signs @ d) >= abs(T) - 1e-9).sum()) / (n_perm + 1)
        idx = r.integers(0, len(d), size=(n_boot, len(d)))
        diff = 100 * (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
        return {"perm p (questions)": round(p, 4), "diff pts": round(100 * T / n.sum(), 1),
                "diff 95% CI lo": round(np.percentile(diff, 2.5), 1), "diff 95% CI hi": round(np.percentile(diff, 97.5), 1)}

    def contrast2(pair_a, word, pair_b, strict):
        wtok = set(word.split()); out = []
        for iid, g in all_rw.groupby("id"):
            recs = list(zip(g.dialect, g.pairs, g.std_tokens))
            for da, PA, _ in recs:
                if pair_a not in PA:
                    continue
                for db, PB, TB in recs:
                    if db == da or pair_a in PB:
                        continue
                    if strict:
                        want = (PA - {pair_a}) | ({pair_b} if pair_b else set())
                        if PB != want or not PB:
                            continue
                    else:
                        if pair_b:
                            if pair_b not in PB:
                                continue
                        elif wtok & TB:
                            continue
                    for mdl in models_ok.get(iid, []):
                        if (mdl, iid, da) in flipmap and (mdl, iid, db) in flipmap:
                            out.append((flipmap[(mdl, iid, da)], flipmap[(mdl, iid, db)], iid, mdl, len(PA) - 1, len(PB) - (1 if pair_b else 0)))
        return pd.DataFrame(out, columns=["a", "b", "id", "model", "other_a", "other_b"])

    rows = []
    for pa, w, pb in specs:
        for strict in (False, True):
            rdf = contrast2(pa, w, pb, strict)
            if len(rdf) < 20:
                rows.append({"form": pa, "compared with": pb or f"'{w}' unchanged", "version": "minimal" if strict else "all", "matched pairs": len(rdf)})
                continue
            rows.append({"form": pa, "compared with": pb or f"'{w}' unchanged", "version": "minimal (identical other edits)" if strict else "all",
                         "matched pairs": len(rdf), "distinct questions": rdf.id.nunique(),
                         "error% with form": round(100 * rdf.a.mean(), 1), "error% comparison": round(100 * rdf.b.mean(), 1),
                         "mean other edits (form side)": round(rdf.other_a.mean(), 2), "mean other edits (comparison)": round(rdf.other_b.mean(), 2),
                         **clustered(rdf)})
    t13 = pd.DataFrame(rows)
    t13["Bonferroni p (x9)"] = (t13["perm p (questions)"] * 9).clip(upper=1).round(4)
    t13.to_csv(OUT_DIR / "t13_word_contrasts_clustered_and_minimal.csv", index=False)
    print("\n== T13 word contrasts: question-clustered permutation test; 'minimal' = other edits identical ==\n", t13.to_string(index=False))

    # ---- T14: single-edit rewrites by word pair (no other edits at all) -------------------------------------------------------------------
    sg = single.copy(); sg["pair_l"] = sg.pairs.str.lower().str.strip()
    rows = []
    for w in ["không→nỏ", "không→hông", "nào→mô", "gì→chi", "này→ni", "vậy→rứa", "tao→tau"]:
        g = sg[sg.pair_l == w]
        if len(g):
            rows.append({"word pair": w, "pairs": len(g), "flips": int(g.flip.sum()), "flip%": round(100 * g.flip.mean(), 1), "distinct questions": g.id.nunique()})
    rest = sg[~sg.pair_l.isin([r["word pair"] for r in rows])]
    rows.append({"word pair": "all other single-edit rewrites", "pairs": len(rest), "flips": int(rest.flip.sum()), "flip%": round(100 * rest.flip.mean(), 1), "distinct questions": rest.id.nunique()})
    t14 = pd.DataFrame(rows); t14.to_csv(OUT_DIR / "t14_single_edit_by_word.csv", index=False)
    print("\n== T14 rewrites with exactly one edit, by word pair ==\n", t14.to_string(index=False))

    # ---- T16: dialect-adjusted word contrasts -----------------------------------------------------------------------------------------------
    # The comparison side of T13 is mostly PNB / PNN (near-Standard). Two fixes:
    #  (a) drop PNB from the comparison side;
    #  (b) difference-in-differences by dialect pair (da, db): subtract the gap between those same two dialects on matched
    #      (model, question) pairs where NEITHER rewrite touches the word. Permutation over questions as in T13.
    def contrast3(pair_a, word, pair_b):
        wtok = set(word.split()); out = []; neutral = []
        for iid, g in all_rw.groupby("id"):
            recs = list(zip(g.dialect, g.pairs, g.std_tokens))
            for da, PA, TA in recs:
                for db, PB, TB in recs:
                    if db == da:
                        continue
                    for mdl in models_ok.get(iid, []):
                        if not ((mdl, iid, da) in flipmap and (mdl, iid, db) in flipmap):
                            continue
                        fa, fb = flipmap[(mdl, iid, da)], flipmap[(mdl, iid, db)]
                        if not (wtok & TA) and not (wtok & TB):
                            neutral.append((da, db, fa - fb))
                        if pair_a in PA and pair_a not in PB and (pair_b in PB if pair_b else not (wtok & TB)):
                            out.append((da, db, fa, fb, iid))
        o = pd.DataFrame(out, columns=["da", "db", "a", "b", "id"])
        nb = pd.DataFrame(neutral, columns=["da", "db", "d"]).groupby(["da", "db"]).d.mean().to_dict()
        o["base"] = [nb.get((x, y), 0.0) for x, y in zip(o.da, o.db)]
        return o

    def adj_stats(o, n_perm=20000, n_boot=5000, seed=1):
        o = o.assign(dd=o.a - o.b - o.base)
        q = o.groupby("id").agg(n=("dd", "size"), s=("dd", "sum"))
        d, n = q.s.values.astype(float), q.n.values.astype(float)
        r = np.random.default_rng(seed); T = d.sum()
        p = (1 + (np.abs(r.choice([-1.0, 1.0], size=(n_perm, len(d))) @ d) >= abs(T) - 1e-9).sum()) / (n_perm + 1)
        idx = r.integers(0, len(d), size=(n_boot, len(d)))
        bs = 100 * d[idx].sum(1) / n[idx].sum(1)
        return {"excess pts (dialect-adjusted)": round(100 * T / n.sum(), 1), "CI lo": round(np.percentile(bs, 2.5), 1),
                "CI hi": round(np.percentile(bs, 97.5), 1), "perm p": round(p, 4)}

    rows = []
    for pa, w, pb in specs:
        o = contrast3(pa, w, pb)
        for label, sub in [("all comparison dialects", o), ("excluding PNB", o[o.db != "PNB"])]:
            if sub.id.nunique() < 5:
                rows.append({"form": pa, "compared with": pb or f"'{w}' unchanged", "set": label, "pairs": len(sub), "questions": sub.id.nunique()})
                continue
            row = {"form": pa, "compared with": pb or f"'{w}' unchanged", "set": label, "pairs": len(sub), "questions": sub.id.nunique(),
                   "error% form": round(100 * sub.a.mean(), 1), "error% comparison": round(100 * sub.b.mean(), 1),
                   "raw diff pts": round(100 * (sub.a - sub.b).mean(), 1), "mean baseline gap pts (same dialect pairs, word untouched)": round(100 * sub.base.mean(), 1)}
            row.update(adj_stats(sub)); rows.append(row)
    t16 = pd.DataFrame(rows)
    t16["Bonferroni p (x9)"] = (t16["perm p"] * 9).clip(upper=1).round(4)
    t16.to_csv(OUT_DIR / "t16_dialect_adjusted_word_contrasts.csv", index=False)
    print("\n== T16 dialect-adjusted word contrasts ==\n", t16.to_string(index=False))
    # dialect composition of the comparison side
    comp = []
    for pa, w, pb in specs[:5]:
        o = contrast3(pa, w, pb)
        comp.append({"form": pa, "compared with": pb or f"'{w}' unchanged", **{f"share comparison={d}%": round(100 * (o.db == d).mean(), 1) for d in DIALECT_ORDER}})
    pd.DataFrame(comp).to_csv(OUT_DIR / "t16b_comparison_side_dialect_mix.csv", index=False)
    print(pd.DataFrame(comp).to_string(index=False))

    # ---- T17: task table with word-specific flags (nỏ, mô) split out of the broad negation / interrogative flags ------------------------
    # 'interrogative' = ANY rewritten question word (nào->mô, gì->chi, thế nào->răng ...); 'negation' = ANY rewritten negation.
    # Here each is split into the specific Central form and "the rest", so the task table says which word is behind the category.
    fl = all_rw[["id", "dialect", "pairs"]].copy()
    fl["mo_form"] = fl.pairs.apply(lambda s: int("nào → mô" in s))
    fl["no_form"] = fl.pairs.apply(lambda s: int("không → nỏ" in s))
    b2 = base.merge(fl[["id", "dialect", "mo_form", "no_form"]], on=["id", "dialect"], how="left")
    b2["other_interrog"] = ((b2.interrogative == 1) & (b2.mo_form == 0)).astype(int)
    b2["other_negation"] = ((b2.negation == 1) & (b2.no_form == 0)).astype(int)
    rows = []
    for tk, g in b2.groupby("task"):
        g = g.reset_index(drop=True)
        cols = [c for c in cat_cols if c not in ("interrogative", "negation") and g[c].sum() >= 40] + ["mo_form", "other_interrog", "no_form", "other_negation"]
        cols = [c for c in cols if g[c].sum() >= 10]
        pt = fit_or(g, cols, fe=("dialect", "model"))
        grp = {i: x for i, x in g.groupby("id")}; idl = np.array(list(grp)); bsr = []
        for _ in range(200):
            try:
                bsr.append(fit_or(pd.concat([grp[i] for i in rng.choice(idl, len(idl))], ignore_index=True), cols, fe=("dialect", "model")))
            except Exception:
                pass
        bsr = pd.DataFrame(bsr)
        for c in ["mo_form", "other_interrog", "no_form", "other_negation"]:
            if c in cols:
                rows.append({"task": tk, "feature": c, "rewrites flagged": int(g[["id", "dialect"]][g[c] == 1].drop_duplicates().shape[0]),
                             "questions flagged": int(g[g[c] == 1].id.nunique()), "pairs flagged": int(g[c].sum()),
                             "flip% flagged": round(100 * g[g[c] == 1].flip.mean(), 1), "adj OR": round(pt[c], 2),
                             "OR 95% lo": round(bsr[c].quantile(.025), 2), "OR 95% hi": round(bsr[c].quantile(.975), 2)})
    t17 = pd.DataFrame(rows); t17.to_csv(OUT_DIR / "t17_task_table_word_specific.csv", index=False)
    print("\n== T17 per-task adjusted OR, specific forms split out ==\n", t17.to_string(index=False))
    nl = b2[(b2.task == "NLI") & (b2.flip == 1)].copy()
    nl["swap"] = ((nl.gold.str.lower().isin(["entailment", "contradiction"])) & (nl.dia_pred.str.lower().isin(["entailment", "contradiction"]))
                  & (nl.gold.str.lower() != nl.dia_pred.str.lower()))
    t17b = pd.DataFrame([{"group": nm, "NLI flips": len(x), "swap entailment<->contradiction %": round(100 * x.swap.mean(), 1) if len(x) else None}
                         for nm, x in [("no_form (không->nỏ)", nl[nl.no_form == 1]), ("other negation", nl[nl.other_negation == 1]),
                                       ("any negation", nl[nl.negation == 1]), ("no negation rewritten", nl[nl.negation == 0])]])
    t17b.to_csv(OUT_DIR / "t17b_nli_swap_by_form.csv", index=False)
    print(t17b.to_string(index=False))
    # where does không->nỏ / nào->mô occur?
    occ = []
    for nm, pr in [("không → nỏ", "không → nỏ"), ("nào → mô", "nào → mô"), ("không → hông", "không → hông")]:
        r = all_rw[all_rw.pairs.apply(lambda s: pr in s)]
        occ.append({"form": nm, **{dd: int((r.dialect == dd).sum()) for dd in DIALECT_ORDER}, "total rewrites": len(r)})
    pd.DataFrame(occ).to_csv(OUT_DIR / "t17c_form_rewrites_by_dialect.csv", index=False)
    print(pd.DataFrame(occ).to_string(index=False))
    # excess-failure share: fraction of the 1,242 excess flips (t11a) -- see t11a; here also nỏ+mô only
    # ---- T15: QA under a lenient metric (answer contains the gold answer) -----------------------------------------------------------------
    from rebuttal_qa_em_analysis import normalize_answer
    def lenient(pred, gold):
        golds = gold if isinstance(gold, list) else [gold]
        pn = " " + normalize_answer(pred) + " "
        return int(any((" " + normalize_answer(x) + " ") in pn for x in golds if normalize_answer(x)))
    qa = pairs[pairs.task == "QA"].copy()
    # recover gold/std prediction from the jsonl for lenient scoring
    qa["gold_raw"] = qa.gold
    qa["std_len"] = [lenient(sp_, g_) for sp_, g_ in zip(qa.std_pred, qa.gold_raw)]
    qa["dia_len"] = [lenient(dp_, g_) for dp_, g_ in zip(qa.dia_pred, qa.gold_raw)]
    qa["flip_len"] = ((qa.std_len == 1) & (qa.dia_len == 0)).astype(int)
    qm = qa.merge(feats, on=["id", "dialect"], how="inner")
    em_flips = int(qm.flip.sum()); em_flips_len_ok = int(((qm.flip == 1) & (qm.dia_len == 1)).sum())
    ql = qm[qm.std_len == 1].copy(); ql["flip"] = ql.flip_len
    rows = [{"metric": "exact match (paper)", "Std-correct pairs": int((qm.std_ok == 1).sum()), "flips": em_flips,
             "flip% with interrogative": round(100 * qm[(qm.std_ok == 1) & (qm.interrogative == 1)].flip.mean(), 1),
             "flip% without": round(100 * qm[(qm.std_ok == 1) & (qm.interrogative == 0)].flip.mean(), 1)}]
    cols = [c for c in cat_cols if ql[c].sum() >= 40]
    ql = ql.reset_index(drop=True)
    pt = fit_or(ql, cols, fe=("dialect", "model"))
    grp = {i: x for i, x in ql.groupby("id")}; idl = np.array(list(grp)); bsr = []
    for _ in range(200):
        try:
            bsr.append(fit_or(pd.concat([grp[i] for i in rng.choice(idl, len(idl))], ignore_index=True), cols, fe=("dialect", "model")))
        except Exception:
            pass
    bsr = pd.DataFrame(bsr)
    rows.append({"metric": "lenient (answer contains gold)", "Std-correct pairs": len(ql), "flips": int(ql.flip.sum()),
                 "flip% with interrogative": round(100 * ql[ql.interrogative == 1].flip.mean(), 1),
                 "flip% without": round(100 * ql[ql.interrogative == 0].flip.mean(), 1),
                 "interrogative adj OR": round(pt["interrogative"], 2), "OR lo": round(bsr["interrogative"].quantile(.025), 2),
                 "OR hi": round(bsr["interrogative"].quantile(.975), 2)})
    rows[0]["note"] = f"{em_flips_len_ok} of {em_flips} exact-match flips still contain the gold answer"
    t15 = pd.DataFrame(rows); t15.to_csv(OUT_DIR / "t15_qa_lenient_metric.csv", index=False)
    print("\n== T15 QA: exact match vs lenient metric ==\n", t15.to_string(index=False))
    # QA_22620 under the lenient metric
    c = qa[(qa.id == "QA_22620") & (qa.std_len == 1)]
    print("[QA_22620 lenient] Std-correct models:", c.model.nunique(), "| lenient flips by dialect:", c.groupby("dialect").flip_len.sum().to_dict())

    # ---- T6: case mining from minimal pairs -----------------------------------------------------------------
    fin = {(r["sample_id"], r["target_dialect"]): r for r in json.load(FINAL_PATH.open(encoding="utf-8"))}
    cases = []
    for (rid, dia), g in single.groupby(["id", "dialect"]):
        m = len(g)
        if m >= 5 and g.flip.sum() / m >= 0.5:
            r = fin.get((rid, dia), {})
            std_txt = r.get("hypothesis") if r.get("task") == "NLI" else r.get("original_text")
            cases.append({"id": rid, "dialect": dia, "task": g.task.iloc[0], "models_std_correct": m,
                          "models_flipped": int(g.flip.sum()), "span": g.pairs.iloc[0], "category": g.category.iloc[0],
                          "standard_text": std_txt, "dialect_text": r.get("dialect_text"), "gold": g.gold.iloc[0],
                          "flipped_preds": " ; ".join(f"{a}: {b}" for a, b in zip(g[g.flip == 1].model, g[g.flip == 1].dia_pred))})
    t6 = pd.DataFrame(cases).sort_values(["models_flipped"], ascending=False)
    t6.to_csv(OUT_DIR / "t6_minimal_pair_cases.csv", index=False)
    print(f"\n== T6 minimal-pair rewrites where >=50% of Standard-correct models flip: {len(t6)} ==")
    print(t6[["id", "dialect", "task", "models_flipped", "models_std_correct", "span", "category"]].head(25).to_string(index=False))
    print(f"\n[done] -> {OUT_DIR}")


if __name__ == "__main__":
    main()
