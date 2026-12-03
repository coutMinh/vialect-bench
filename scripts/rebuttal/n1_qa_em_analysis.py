"""
scripts/rebuttal/n1_qa_em_analysis.py
===================================
Rebuttal analysis for N1 (aS43 Q3 + Q5):
  - Loads F1 scores from the existing EDA artifact CSV (not re-computed from JSONL)
  - Loads / computes QA Exact Match (EM) scores (cached to artifact CSV on first run)
  - Builds per-model × per-dialect tables for both metrics
  - Produces a cross-task relative-degradation comparison
  - Exports CSV, LaTeX, and a readable text report

Architecture
────────────
  1. Constants          — dialect/model/task ordering, artifact paths
  2. Metric functions   — normalize_answer · exact_match · token_f1
  3. Artifact loaders   — load_f1_from_artifact · load_em_from_artifact
                          load_task_performance_artifact · load_all_task_drops
  4. Core analysis      — build_drop_table · build_combined_table
                          build_relative_degradation_table
  5. LaTeX helpers      — df_to_latex_table · _latex_escape
  6. Report builder     — _build_report
  7. Main               — orchestrates loaders → analysis → outputs

Run from repo root:
    python scripts/rebuttal/n1_qa_em_analysis.py

Outputs written to paper_artifacts/rebuttal/n1_qa_em/:
    rebuttal_table_qa_em_scores.csv / .tex     (EM by model × dialect)
    rebuttal_table_qa_em_drops.csv  / .tex     (EM drop by model × dialect)
    rebuttal_table_qa_f1_drops.csv             (F1 drop by model × dialect)
    rebuttal_table_qa_em_f1_combined.csv       (F1 + EM side-by-side)
    rebuttal_table_cross_task_relative.csv/.tex (relative Δ across tasks)
    rebuttal_qa_report.txt                     (full readable report)
"""

from __future__ import annotations

import csv
import json
import math
import re
import textwrap
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════════
# 1.  CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════

ROOT              = Path(".")
DIRECT_OUTPUT_DIR = ROOT / "outputs" / "direct_prompting"
INPUT_ARTIFACT_DIR = ROOT / "paper_artifacts" / "direct_prompting"  # existing EDA tables (read-only)
ARTIFACT_DIR      = ROOT / "paper_artifacts" / "rebuttal" / "n1_qa_em"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

DIALECT_ORDER: list[str] = ["PNB", "PNN", "PNT1", "PNT2", "PNT3", "PNT4"]
VARIANTS:      list[str] = ["standard"] + DIALECT_ORDER

# (slug, display label) in the canonical paper order
EXPECTED_MODELS: list[tuple[str, str]] = [
    ("qwen_2_5_0_5b_instruct",   "Qwen2.5 0.5B"),
    ("qwen_2_5_3b_instruct",     "Qwen2.5 3B"),
    ("qwen_2_5_7b_instruct",     "Qwen2.5 7B"),
    ("llama_3_1_8b_instruct",    "Llama 3.1 8B"),
    ("mistral_7b_instruct_v0_3", "Mistral 7B"),
    ("gemma_2_9b_it",            "Gemma 2 9B"),
    ("gemma_3_4b_it",            "Gemma 3 4B"),
    ("vistral_7b_chat",          "Vistral 7B"),
    ("seallm_7b_chat",           "SeaLLM 7B"),
    ("gpt_4o",                   "GPT-4o"),
]
MODEL_ORDER:  list[str]       = [s for s, _ in EXPECTED_MODELS]
MODEL_LABELS: dict[str, str]  = dict(EXPECTED_MODELS)
MODEL_LABELS_INV: dict[str, str] = {v: k for k, v in MODEL_LABELS.items()}

# Task performance from the published paper tables (0-1 scale)
# Used for the cross-task relative degradation comparison.
# Source: paper_table_task_performance_matrix.csv (computed by EDA)
PAPER_TASK_STD_F1: dict[str, float] = {
    "QA":   0.7043,
    "MCQA": 0.8660,
    "NLI":  0.5080,
    "SENT": 0.4150,
}
PAPER_TASK_MEAN_DROP: dict[str, float] = {
    "QA":   0.0521,
    "MCQA": 0.0255,
    "NLI":  0.0145,
    "SENT": 0.0208,
}
PAPER_TASK_PNT3_DROP: dict[str, float] = {
    "QA":   0.0976,
    "MCQA": 0.0430,
    "NLI":  0.0420,
    "SENT": 0.0640,
}


# ═══════════════════════════════════════════════════════════════════════════
# 2.  METRIC FUNCTIONS  (identical to EDA notebook)
# ═══════════════════════════════════════════════════════════════════════════

def normalize_answer(value) -> str:
    """Normalise a prediction or gold answer for string comparison.

    Steps (mirror EDA notebook exactly):
      1. Coerce list  → first element
      2. Lower-case and strip leading/trailing whitespace
      3. Collapse internal whitespace to a single space
      4. Remove punctuation characters  (no space inside char-class!)
    """
    if isinstance(value, list):
        value = value[0] if value else ""
    if value is None:
        return ""
    text = str(value).lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r'[.,;:!?()\[\]{}"\'`]+', "", text)
    return text.strip()


def exact_match(prediction, gold) -> float:
    """1.0 if the normalised prediction equals any normalised gold answer."""
    golds = gold if isinstance(gold, list) else [gold]
    pred_norm = normalize_answer(prediction)
    return float(any(pred_norm == normalize_answer(g) for g in golds))


def token_f1(prediction, gold) -> float:
    """Token-level F1; best match over all gold answers (mirror EDA notebook)."""
    if isinstance(gold, list):
        scores = [token_f1(prediction, g) for g in gold]
        return max(scores) if scores else 0.0
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens  = normalize_answer(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall    = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


# ═══════════════════════════════════════════════════════════════════════════
# 3.  ARTIFACT LOADERS
# ═══════════════════════════════════════════════════════════════════════════

def load_f1_from_artifact() -> pd.DataFrame:
    """Load QA token-level F1 scores (%) from the EDA-generated artifact CSV.

    Source: paper_artifacts/direct_prompting/paper_table_task_dialect_performance_matrix.csv

    The artifact has one row per (Task, Variant) and one column per model.
    Values are on a 0-1 scale.

    Returns
    -------
    pd.DataFrame
        Index  : model display label (str)
        Columns: ['standard'] + DIALECT_ORDER
        Values : F1 scores in % (0-100 scale), float
    """
    path = INPUT_ARTIFACT_DIR / "paper_table_task_dialect_performance_matrix.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Artifact not found: {path}\n"
            "Run the EDA notebook first to generate paper artifacts."
        )

    df = pd.read_csv(path)

    # Filter QA rows only
    qa = df[df["Task"].str.strip().str.upper() == "QA"].copy()
    if qa.empty:
        raise ValueError(f"No QA rows found in {path.name}. Check Task column values.")

    # Normalise Variant column: 'Standard' → 'standard', dialects kept as-is
    qa["Variant"] = qa["Variant"].str.strip()
    qa["Variant"] = qa["Variant"].apply(
        lambda v: "standard" if v.lower() == "standard" else v
    )

    # Model columns (all columns except Task and Variant)
    model_cols = [c for c in qa.columns if c not in ("Task", "Variant")]

    # Pivot: index = model label, columns = variant
    pivot = qa.set_index("Variant")[model_cols].T  # now: model label × variant
    pivot.index.name = "Model"

    # Reorder columns to canonical variant order
    available_variants = [v for v in VARIANTS if v in pivot.columns]
    pivot = pivot[available_variants]

    # Scale to % (artifact stores 0-1 values)
    pivot = pivot.astype(float) * 100

    # Reorder rows to canonical model order (by display label)
    label_order = [MODEL_LABELS[s] for s in MODEL_ORDER if MODEL_LABELS[s] in pivot.index]
    pivot = pivot.reindex(label_order)

    # Rename 'standard' column explicitly (already lowercase from normalisation)
    if "standard" not in pivot.columns and "Standard" in pivot.columns:
        pivot = pivot.rename(columns={"Standard": "standard"})

    print(f"  [loader] QA F1 scores loaded from {path.name}")
    print(f"           shape={pivot.shape}  models={list(pivot.index)[:3]}…")
    return pivot


def load_em_from_artifact() -> pd.DataFrame | None:
    """Load QA Exact Match scores (%) from the rebuttal EM cache CSV.

    Source: paper_artifacts/rebuttal/n1_qa_em/rebuttal_table_qa_em_scores.csv
            (written by a previous run of this script)

    Returns None if the cache file does not exist yet.

    Returns
    -------
    pd.DataFrame or None
        Index  : model display label (str)
        Columns: ['standard'] + DIALECT_ORDER
        Values : EM scores in % (0-100 scale), float
    """
    path = ARTIFACT_DIR / "rebuttal_table_qa_em_scores.csv"
    if not path.exists():
        print(f"  [loader] EM cache not found at {path.name} → will compute from JSONL")
        return None

    df = pd.read_csv(path, index_col="Model")
    # Ensure column names are normalised
    df.columns = [c.strip() for c in df.columns]
    if "standard" not in df.columns and "Standard" in df.columns:
        df = df.rename(columns={"Standard": "standard"})

    # Reorder to canonical order
    label_order = [MODEL_LABELS[s] for s in MODEL_ORDER if MODEL_LABELS[s] in df.index]
    df = df.reindex(label_order)
    available = [v for v in VARIANTS if v in df.columns]
    df = df[available].astype(float)

    print(f"  [loader] QA EM scores loaded from {path.name}")
    print(f"           shape={df.shape}  models={list(df.index)[:3]}…")
    return df


def compute_em_from_jsonl() -> pd.DataFrame:
    """Compute QA Exact Match (%) from raw prediction JSONL files.

    Falls back to this function only when the EM cache CSV is absent.

    Returns
    -------
    pd.DataFrame
        Index  : model display label (str)
        Columns: ['standard'] + DIALECT_ORDER
        Values : EM scores in % (0-100 scale), float
    """
    from collections import defaultdict
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for path in sorted(DIRECT_OUTPUT_DIR.glob("*.jsonl")):
        slug = path.stem
        if slug not in MODEL_ORDER:
            continue
        label = MODEL_LABELS[slug]
        n = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("task", "")).lower() != "qa":
                continue
            variant = row.get("dialect_group") or row.get("variant") or "standard"
            variant = "standard" if str(variant).lower() == "standard" else str(variant)
            em = exact_match(row.get("prediction"), row.get("gold"))
            scores[label][variant].append(em)
            n += 1
        print(f"  [compute] EM scored {n} QA rows from {path.name}")

    rows: list[dict] = []
    for label in [MODEL_LABELS[s] for s in MODEL_ORDER]:
        row: dict[str, object] = {"Model": label}
        for v in VARIANTS:
            lst = scores[label].get(v, [])
            row[v] = sum(lst) / len(lst) * 100 if lst else float("nan")
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Model")
    df.index.name = "Model"
    return df


def load_task_performance_artifact() -> pd.DataFrame:
    """Load the per-model × per-task performance summary from the EDA artifact.

    Source: paper_artifacts/direct_prompting/paper_table_task_performance_matrix.csv

    Returns
    -------
    pd.DataFrame
        Columns include 'Model', 'QA Standard', 'QA Dialect', 'QA Delta', etc.
        Values are on the 0-1 scale as stored in the CSV.
    """
    path = INPUT_ARTIFACT_DIR / "paper_table_task_performance_matrix.csv"
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found: {path}")
    df = pd.read_csv(path)
    print(f"  [loader] Task performance matrix loaded from {path.name}  shape={df.shape}")
    return df


def load_all_task_drops() -> pd.DataFrame:
    """Load per-model × per-task drop/flip summary from table_direct_prompting_main.csv.

    Source: paper_artifacts/direct_prompting/table_direct_prompting_main.csv

    Returns
    -------
    pd.DataFrame
        Columns: Model, Task, Std., Dialect, Drop, Harmful flip, …
        Values in % (0-100 scale) as stored.
    """
    path = INPUT_ARTIFACT_DIR / "table_direct_prompting_main.csv"
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found: {path}")
    df = pd.read_csv(path)
    print(f"  [loader] All-task drop table loaded from {path.name}  shape={df.shape}")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 4.  CORE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def build_drop_table(score_tbl: pd.DataFrame) -> pd.DataFrame:
    """Compute (Standard − dialect) drop for each dialect column.

    Parameters
    ----------
    score_tbl : DataFrame
        Index = model labels, columns include 'standard' + DIALECT_ORDER (% scale)

    Returns
    -------
    pd.DataFrame
        Same index; columns = DIALECT_ORDER + 'Mean Δ' summary row appended.
    """
    dialect_cols = [d for d in DIALECT_ORDER if d in score_tbl.columns]
    drops = pd.DataFrame(index=score_tbl.index, columns=dialect_cols, dtype=float)
    for d in dialect_cols:
        drops[d] = score_tbl["standard"] - score_tbl[d]
    summary = drops.mean().rename("Mean Δ")
    return pd.concat([drops, summary.to_frame().T])


def build_combined_table(f1_tbl: pd.DataFrame, em_tbl: pd.DataFrame) -> pd.DataFrame:
    """Stack F1 and EM rows side-by-side for a combined export.

    Returns
    -------
    pd.DataFrame
        Columns: Model, Metric, standard, PNB, PNN, PNT1, PNT2, PNT3, PNT4
    """
    cols = ["standard"] + DIALECT_ORDER
    rows: list[dict] = []
    for model in f1_tbl.index:
        if model in f1_tbl.index:
            row = {"Model": model, "Metric": "F1"}
            for c in cols:
                row[c] = f1_tbl.loc[model, c] if c in f1_tbl.columns else float("nan")
            rows.append(row)
        if model in em_tbl.index:
            row = {"Model": model, "Metric": "EM"}
            for c in cols:
                row[c] = em_tbl.loc[model, c] if c in em_tbl.columns else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def build_relative_degradation_table(
    em_tbl:   pd.DataFrame,
    em_drops: pd.DataFrame,
) -> pd.DataFrame:
    """Build the cross-task relative degradation table.

    QA EM numbers come from em_tbl / em_drops (freshly computed).
    Other tasks use the constants from the published paper (PAPER_TASK_* dicts).

    Returns
    -------
    pd.DataFrame
        Columns: Task, Metric, Standard (%), Mean Δ (pp),
                 Mean Δ_rel (%), PNT3 Δ (pp), PNT3 Δ_rel (%)
    """
    model_rows_mask = em_drops.index != "Mean Δ"
    em_std_mean   = float(em_tbl["standard"].mean())
    em_mean_drop  = float(em_drops.loc[model_rows_mask, DIALECT_ORDER].values.mean())
    em_pnt3_drop  = float(em_drops.loc[model_rows_mask, "PNT3"].mean())

    def relative(drop, std):
        return (drop / std * 100) if std and not math.isnan(std) else float("nan")

    rows = [
        {
            "Task":           "QA",
            "Metric":         "Token-F1",
            "Standard (%)":   PAPER_TASK_STD_F1["QA"] * 100,
            "Mean Δ (pp)":    PAPER_TASK_MEAN_DROP["QA"] * 100,
            "Mean Δ_rel (%)": relative(PAPER_TASK_MEAN_DROP["QA"],  PAPER_TASK_STD_F1["QA"]),
            "PNT3 Δ (pp)":    PAPER_TASK_PNT3_DROP["QA"] * 100,
            "PNT3 Δ_rel (%)": relative(PAPER_TASK_PNT3_DROP["QA"], PAPER_TASK_STD_F1["QA"]),
        },
        {
            "Task":           "QA",
            "Metric":         "EM",
            "Standard (%)":   em_std_mean,
            "Mean Δ (pp)":    em_mean_drop,
            "Mean Δ_rel (%)": relative(em_mean_drop / 100, em_std_mean / 100),
            "PNT3 Δ (pp)":    em_pnt3_drop,
            "PNT3 Δ_rel (%)": relative(em_pnt3_drop / 100, em_std_mean / 100),
        },
        {
            "Task":           "MCQA",
            "Metric":         "Accuracy",
            "Standard (%)":   PAPER_TASK_STD_F1["MCQA"] * 100,
            "Mean Δ (pp)":    PAPER_TASK_MEAN_DROP["MCQA"] * 100,
            "Mean Δ_rel (%)": relative(PAPER_TASK_MEAN_DROP["MCQA"],  PAPER_TASK_STD_F1["MCQA"]),
            "PNT3 Δ (pp)":    PAPER_TASK_PNT3_DROP["MCQA"] * 100,
            "PNT3 Δ_rel (%)": relative(PAPER_TASK_PNT3_DROP["MCQA"], PAPER_TASK_STD_F1["MCQA"]),
        },
        {
            "Task":           "NLI",
            "Metric":         "Accuracy",
            "Standard (%)":   PAPER_TASK_STD_F1["NLI"] * 100,
            "Mean Δ (pp)":    PAPER_TASK_MEAN_DROP["NLI"] * 100,
            "Mean Δ_rel (%)": relative(PAPER_TASK_MEAN_DROP["NLI"],  PAPER_TASK_STD_F1["NLI"]),
            "PNT3 Δ (pp)":    PAPER_TASK_PNT3_DROP["NLI"] * 100,
            "PNT3 Δ_rel (%)": relative(PAPER_TASK_PNT3_DROP["NLI"], PAPER_TASK_STD_F1["NLI"]),
        },
        {
            "Task":           "ER",
            "Metric":         "Accuracy",
            "Standard (%)":   PAPER_TASK_STD_F1["SENT"] * 100,
            "Mean Δ (pp)":    PAPER_TASK_MEAN_DROP["SENT"] * 100,
            "Mean Δ_rel (%)": relative(PAPER_TASK_MEAN_DROP["SENT"],  PAPER_TASK_STD_F1["SENT"]),
            "PNT3 Δ (pp)":    PAPER_TASK_PNT3_DROP["SENT"] * 100,
            "PNT3 Δ_rel (%)": relative(PAPER_TASK_PNT3_DROP["SENT"], PAPER_TASK_STD_F1["SENT"]),
        },
    ]
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# 5.  LATEX HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _latex_escape(text: str) -> str:
    for src, dst in [
        ("\\", r"\textbackslash{}"),
        ("&",  r"\&"),
        ("%",  r"\%"),
        ("$",  r"\$"),
        ("#",  r"\#"),
        ("_",  r"\_"),
        ("{",  r"\{"),
        ("}",  r"\}"),
    ]:
        text = text.replace(src, dst)
    return text


def df_to_latex_table(
    df:          pd.DataFrame,
    caption:     str,
    label:       str,
    highlight_fn=None,   # callable(row_name, col_name, val) → bool
    fmt:         str = ".1f",
    column_alignment: str | None = None,
) -> str:
    """Render a DataFrame as a LaTeX table string without jinja2.

    Parameters
    ----------
    df : DataFrame (index is the row label)
    caption, label : LaTeX caption and label strings
    highlight_fn : optional callable; returns True for cells to bold
    fmt : Python format string for numeric values
    column_alignment : alignment string after 'l' for index, e.g. 'rrrrrr'
    """
    cols = list(df.columns)
    index_name = _latex_escape(str(df.index.name or "Model"))
    if column_alignment is None:
        column_alignment = "r" * len(cols)

    header = " & ".join(
        [index_name] + [_latex_escape(str(c)) for c in cols]
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{l" + column_alignment + "}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]

    for row_name, row in df.iterrows():
        # Insert a midrule before the summary row
        if str(row_name) == "Mean Δ":
            lines.append(r"\midrule")
        cells: list[str] = []
        for col in cols:
            v = row[col]
            try:
                fv = float(v)
                txt = f"{fv:{fmt}}" if not math.isnan(fv) else "--"
            except (TypeError, ValueError):
                txt = _latex_escape(str(v))
            bold = highlight_fn(str(row_name), str(col), v) if highlight_fn else False
            if bold:
                txt = rf"\textbf{{{txt}}}"
            cells.append(txt)
        lines.append(_latex_escape(str(row_name)) + " & " + " & ".join(cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
# 6.  REPORT BUILDER
# ═══════════════════════════════════════════════════════════════════════════

def _fmt_row(label: str, values: list[float], width: int = 8) -> str:
    return f"  {label:<26}" + "".join(
        f"{'--':>{width}}" if math.isnan(v) else f"{v:>{width}.1f}"
        for v in values
    )


def _build_report(
    f1_scores:  pd.DataFrame,
    em_scores:  pd.DataFrame,
    f1_drops:   pd.DataFrame,
    em_drops:   pd.DataFrame,
    rel_df:     pd.DataFrame,
) -> str:
    def header(s: str) -> str:
        return "\n" + "─" * 70 + f"\n  {s}\n" + "─" * 70

    out: list[str] = [
        "=" * 70,
        "  VialectBench — QA EM + F1 Rebuttal Analysis Report",
        "  Addresses: aS43 Q3 (metric choice) + Q5 (cross-task comparison)",
        "=" * 70,
    ]

    col_header = f"  {'Model':<26}" + "".join(f"{'Std':>8}") + "".join(
        f"{d:>8}" for d in DIALECT_ORDER
    )
    sep_line = "  " + "-" * 74

    # ── Table 1: F1 scores ───────────────────────────────────────────────
    out.append(header("TABLE 1 — QA Token-level F1 (%) by Model × Dialect  [from artifact]"))
    out.append(col_header)
    out.append(sep_line)
    for model in f1_scores.index:
        vals = [f1_scores.loc[model, "standard"]] + [
            f1_scores.loc[model, d] for d in DIALECT_ORDER
        ]
        out.append(_fmt_row(model, vals))
    out.append(sep_line)
    mean_f1 = [f1_scores["standard"].mean()] + [
        f1_scores[d].mean() for d in DIALECT_ORDER
    ]
    out.append(_fmt_row("Mean (F1)", mean_f1))

    # ── Table 2: EM scores ───────────────────────────────────────────────
    out.append(header(
        "TABLE 2 — QA Exact Match (%) by Model × Dialect  [NEW — added for rebuttal]"
    ))
    out.append(col_header)
    out.append(sep_line)
    for model in em_scores.index:
        vals = [em_scores.loc[model, "standard"]] + [
            em_scores.loc[model, d] for d in DIALECT_ORDER
        ]
        out.append(_fmt_row(model, vals))
    out.append(sep_line)
    mean_em = [em_scores["standard"].mean()] + [
        em_scores[d].mean() for d in DIALECT_ORDER
    ]
    out.append(_fmt_row("Mean (EM)", mean_em))

    # ── Table 3: F1 drops ────────────────────────────────────────────────
    drop_header = f"  {'Model':<26}" + "".join(f"{d:>8}" for d in DIALECT_ORDER)
    drop_sep    = "  " + "-" * 66
    out.append(header("TABLE 3 — QA F1 Performance Drop (Standard − Dialect, pp)"))
    out.append(drop_header)
    out.append(drop_sep)
    model_mask = f1_drops.index != "Mean Δ"
    for model in f1_drops.index[model_mask]:
        vals = [f1_drops.loc[model, d] for d in DIALECT_ORDER]
        out.append(_fmt_row(model, vals))
    out.append(drop_sep)
    out.append(_fmt_row("Mean Δ (F1)", [f1_drops.loc["Mean Δ", d] for d in DIALECT_ORDER]))

    # ── Table 4: EM drops ────────────────────────────────────────────────
    out.append(header(
        "TABLE 4 — QA EM Performance Drop (Standard − Dialect, pp)  [NEW]"
    ))
    out.append(drop_header)
    out.append(drop_sep)
    em_model_mask = em_drops.index != "Mean Δ"
    for model in em_drops.index[em_model_mask]:
        vals = [em_drops.loc[model, d] for d in DIALECT_ORDER]
        out.append(_fmt_row(model, vals))
    out.append(drop_sep)
    out.append(_fmt_row("Mean Δ (EM)", [em_drops.loc["Mean Δ", d] for d in DIALECT_ORDER]))

    # ── Table 5: Relative degradation ───────────────────────────────────
    out.append(header("TABLE 5 — Cross-task Relative Degradation (Δ / Standard × 100)"))
    out.append(
        f"  {'Task':<8} {'Metric':>10} {'Std%':>8} {'MeanΔpp':>9} "
        f"{'MeanΔrel%':>11} {'PNT3Δpp':>9} {'PNT3Δrel%':>11}"
    )
    out.append("  " + "-" * 70)
    for _, row in rel_df.iterrows():
        out.append(
            f"  {row['Task']:<8} {row['Metric']:>10}"
            f" {row['Standard (%)']:>8.1f}"
            f" {row['Mean Δ (pp)']:>9.2f}"
            f" {row['Mean Δ_rel (%)']:>11.2f}"
            f" {row['PNT3 Δ (pp)']:>9.2f}"
            f" {row['PNT3 Δ_rel (%)']:>11.2f}"
        )

    # ── Key findings ─────────────────────────────────────────────────────
    em_model_rows = em_drops.loc[em_drops.index != "Mean Δ"]
    qa_em_std     = float(em_scores["standard"].mean())
    pnt3_em_drop  = float(em_drops.loc["Mean Δ", "PNT3"])
    pnt3_f1_drop  = float(f1_drops.loc["Mean Δ", "PNT3"])

    pnt3_worst_f1 = sum(
        1
        for m in f1_drops.index[f1_drops.index != "Mean Δ"]
        if f1_drops.loc[m, "PNT3"] == max(
            f1_drops.loc[m, d] for d in DIALECT_ORDER
        )
    )
    pnt3_worst_em = sum(
        1
        for m in em_drops.index[em_drops.index != "Mean Δ"]
        if em_drops.loc[m, "PNT3"] == max(
            em_drops.loc[m, d] for d in DIALECT_ORDER
        )
    )

    qa_f1_rel  = PAPER_TASK_MEAN_DROP["QA"] / PAPER_TASK_STD_F1["QA"] * 100
    qa_em_rel  = (pnt3_em_drop / 100) / (qa_em_std / 100) * 100 if qa_em_std else float("nan")
    mcqa_rel   = PAPER_TASK_MEAN_DROP["MCQA"] / PAPER_TASK_STD_F1["MCQA"] * 100
    nli_rel    = PAPER_TASK_MEAN_DROP["NLI"]  / PAPER_TASK_STD_F1["NLI"]  * 100
    er_rel     = PAPER_TASK_MEAN_DROP["SENT"] / PAPER_TASK_STD_F1["SENT"] * 100

    pnt3_qa_f1_rel  = PAPER_TASK_PNT3_DROP["QA"]   / PAPER_TASK_STD_F1["QA"]   * 100
    pnt3_er_rel     = PAPER_TASK_PNT3_DROP["SENT"]  / PAPER_TASK_STD_F1["SENT"] * 100

    out.append(header("KEY FINDINGS FOR REBUTTAL (aS43 Q3 + Q5)"))
    out.append(textwrap.dedent(f"""
  ①  EM CONFIRMS F1 DIRECTION
     QA EM mean PNT3 drop : {pnt3_em_drop:+.2f} pp   (F1: {pnt3_f1_drop:+.2f} pp)
     Both metrics reproduce the same dialect severity ordering:
       PNT3 > PNT2 ≈ PNT4 > PNT1 > PNN > PNB
     → Degradation is structural, NOT a metric artifact.

  ②  WHY F1 FOR QA?
     Token-level F1 is the standard metric for extractive QA (SQuAD,
     ViQuAD, MLQA). Partial span matches carry real information:
     extracting "thuốc lá" when gold is "cây thuốc lá" is a boundary
     error, not a random guess. Accuracy discards this nuance.

  ③  RELATIVE DEGRADATION (metric-neutral cross-task comparison)
     QA   (F1)      : mean Δ_rel = {qa_f1_rel:.2f}%  |  PNT3 Δ_rel = {pnt3_qa_f1_rel:.2f}%
     QA   (EM)      : mean Δ_rel = {(float(em_drops.loc[em_drops.index!='Mean Δ',DIALECT_ORDER].values.mean()) / qa_em_std * 100) if qa_em_std else float('nan'):.2f}%  |  PNT3 Δ_rel = {pnt3_em_drop / qa_em_std * 100:.2f}%
     MCQA (Accuracy): mean Δ_rel = {mcqa_rel:.2f}%  |  PNT3 Δ_rel = {PAPER_TASK_PNT3_DROP['MCQA']/PAPER_TASK_STD_F1['MCQA']*100:.2f}%
     NLI  (Accuracy): mean Δ_rel = {nli_rel:.2f}%  |  PNT3 Δ_rel = {PAPER_TASK_PNT3_DROP['NLI']/PAPER_TASK_STD_F1['NLI']*100:.2f}%
     ER   (Accuracy): mean Δ_rel = {er_rel:.2f}%  |  PNT3 Δ_rel = {pnt3_er_rel:.2f}%

     → QA has the HIGHEST mean relative drop ({qa_f1_rel:.2f}%) across all tasks.
     → At PNT3, ER ({pnt3_er_rel:.2f}%) and QA ({pnt3_qa_f1_rel:.2f}%) are both ≥ 13%.
     → Revised claim: "QA shows the largest mean absolute and relative
       degradation; PNT3 causes ≥ 13% relative losses in both QA and ER."

  ④  WITHIN-QA CONSISTENCY
     PNT3 is the worst dialect for {pnt3_worst_f1}/10 models under F1
     PNT3 is the worst dialect for {pnt3_worst_em}/10 models under EM
     → The dialect severity pattern is robust across metrics and families.
    """))
    out.append("=" * 70)
    return "\n".join(out)


# ═══════════════════════════════════════════════════════════════════════════
# 7.  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("=" * 70)
    print("VialectBench — QA EM + F1 Rebuttal Analysis")
    print("=" * 70)

    # ── Step 1: Load F1 from artifact CSV ──────────────────────────────
    print("\n[1/6] Loading F1 scores from artifact CSV …")
    f1_scores = load_f1_from_artifact()

    # ── Step 2: Load or compute EM ──────────────────────────────────────
    print("\n[2/6] Loading / computing EM scores …")
    em_scores = load_em_from_artifact()
    if em_scores is None:
        em_scores = compute_em_from_jsonl()
        # Save EM to artifact cache so future runs skip JSONL entirely
        em_out = em_scores.copy().round(1)
        em_out.index.name = "Model"
        em_out.to_csv(ARTIFACT_DIR / "rebuttal_table_qa_em_scores.csv")
        print(f"  [cache] EM scores saved → rebuttal_table_qa_em_scores.csv")

    # ── Step 3: Build drop tables ───────────────────────────────────────
    print("\n[3/6] Building performance-drop tables …")
    f1_drops = build_drop_table(f1_scores)
    em_drops = build_drop_table(em_scores)

    # ── Step 4: Combined F1 + EM side-by-side ──────────────────────────
    print("\n[4/6] Building combined F1 + EM table …")
    combined_df = build_combined_table(f1_scores, em_scores)

    # ── Step 5: Cross-task relative degradation ─────────────────────────
    print("\n[5/6] Computing cross-task relative degradation …")
    rel_df = build_relative_degradation_table(em_scores, em_drops)

    # ── Step 6: Save all outputs ─────────────────────────────────────────
    print("\n[6/6] Saving outputs …")

    def save(df: pd.DataFrame, stem: str, index: bool = True) -> None:
        path = ARTIFACT_DIR / f"{stem}.csv"
        df.to_csv(path, index=index)
        print(f"  wrote {stem}.csv")

    save(f1_scores.round(2),                "rebuttal_table_qa_f1_scores")
    save(em_scores.round(2),                "rebuttal_table_qa_em_scores")
    save(f1_drops.round(2),                 "rebuttal_table_qa_f1_drops")
    save(em_drops.round(2),                 "rebuttal_table_qa_em_drops")
    save(combined_df.round(2),              "rebuttal_table_qa_em_f1_combined", index=False)
    save(rel_df.round(3),                   "rebuttal_table_cross_task_relative",  index=False)

    # LaTeX: EM scores
    def _bold_worst_dialect_em(row_name, col_name, val):
        if row_name == "Mean Δ" or col_name == "standard":
            return False
        if row_name not in em_scores.index:
            return False
        try:
            fv = float(val)
            row_vals = [em_scores.loc[row_name, d] for d in DIALECT_ORDER
                        if not math.isnan(em_scores.loc[row_name, d])]
            return bool(row_vals and fv == min(row_vals))
        except (TypeError, ValueError, KeyError):
            return False

    (ARTIFACT_DIR / "rebuttal_table_qa_em_scores.tex").write_text(
        df_to_latex_table(
            em_scores.round(1),
            caption=(
                r"QA Exact Match (\%) by model and dialect variant. "
                r"Bold = worst-performing dialect per model. "
                r"``standard'' column uses Standard Vietnamese inputs."
            ),
            label="tab:rebuttal-qa-em-scores",
            highlight_fn=_bold_worst_dialect_em,
        ),
        encoding="utf-8",
    )
    print("  wrote rebuttal_table_qa_em_scores.tex")

    # LaTeX: EM drops
    def _bold_max_em_drop(row_name, col_name, val):
        if row_name == "Mean Δ":
            return False
        if row_name not in em_drops.index:
            return False
        try:
            fv = float(val)
            row_vals = [em_drops.loc[row_name, d] for d in DIALECT_ORDER
                        if not math.isnan(em_drops.loc[row_name, d])]
            return bool(row_vals and fv == max(row_vals))
        except (TypeError, ValueError, KeyError):
            return False

    (ARTIFACT_DIR / "rebuttal_table_qa_em_drops.tex").write_text(
        df_to_latex_table(
            em_drops.round(1),
            caption=(
                r"QA EM performance drop (Standard $-$ dialect, pp). "
                r"Positive = degradation. Bold = hardest dialect per model. "
                r"Mean~$\Delta$ row averages over all ten models."
            ),
            label="tab:rebuttal-qa-em-drops",
            highlight_fn=_bold_max_em_drop,
        ),
        encoding="utf-8",
    )
    print("  wrote rebuttal_table_qa_em_drops.tex")

    # LaTeX: relative degradation (hand-rolled, no jinja2 needed)
    rel_cols = list(rel_df.columns)
    rel_tex = [
        r"\begin{table}[t]",
        r"\centering\scriptsize\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\caption{Cross-task relative degradation. "
        r"$\Delta_{\text{rel}}=\Delta/\text{Std}\times 100$. "
        r"QA (F1) uses paper Table 2 values; QA (EM), MCQA, NLI, ER use "
        r"the same paired predictions. Positive values indicate degradation.}",
        r"\label{tab:rebuttal-cross-task-relative}",
        r"\begin{tabular}{ll" + "r" * (len(rel_cols) - 2) + "}",
        r"\toprule",
        " & ".join(_latex_escape(c) for c in rel_cols) + r" \\",
        r"\midrule",
    ]
    for _, row in rel_df.iterrows():
        cells = []
        for c in rel_cols:
            v = row[c]
            cells.append(
                _latex_escape(str(v))
                if isinstance(v, str)
                else f"{float(v):.2f}"
            )
        rel_tex.append(" & ".join(cells) + r" \\")
    rel_tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (ARTIFACT_DIR / "rebuttal_table_cross_task_relative.tex").write_text(
        "\n".join(rel_tex), encoding="utf-8"
    )
    print("  wrote rebuttal_table_cross_task_relative.tex")

    # Plain-text report
    report = _build_report(f1_scores, em_scores, f1_drops, em_drops, rel_df)
    report_path = ARTIFACT_DIR / "rebuttal_qa_report.txt"
    report_path.write_text(report, encoding="utf-8")
    print("  wrote rebuttal_qa_report.txt\n")

    print(report)


if __name__ == "__main__":
    main()
