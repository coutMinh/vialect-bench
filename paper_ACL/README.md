# VialectBench — ACL (ARR) submission

Built on 2026-12-02 from the AAAI-27 preprint (`../paper_AAAI/`) in the ACL style.
Backups of the old ACL draft and of the AAAI source: `../.local/paper_backups/`.

## Build
- Compile `main.tex` with pdfLaTeX + BibTeX (Overleaf / TeX Live full; Vietnamese needs `vntex` for T5).
- `\usepackage[review]{acl}` → anonymous build. Use `final` for camera-ready, `preprint` for arXiv.
- Before submitting, set `\showcommentsfalse` in `utils/comments.tex`. All `\TODO{...}` must be gone.

## Conventions
- Benchmark name: `\vialect` (style defined once in `utils/macros.tex`).
- Cross-refs: `\Tableref{}`, `\Figureref{}`, `\Sectionref{}`, `\Appendixref{}`, `\RQref{}`, `\Promptref{}`.
- Boxes (in `utils/custom_style.tex`): `\contribution{}`, `\keyquestion{}` + `\researchquestion{}{}`,
  `definition`, `discussion` (takeaways), `futurework`, `datasetexample` with `\tasktag`/`\dialecttag`/`\gloss`,
  `\datasetbox{color}{task}{name}{text}`, `promptbox`.
- Author notes: `\minh{}`, `\trinh{}`, `\nhan{}`, `\nam{}`, `\cuong{}`, `\luan{}`, `\duc{}`, `\TODO{}`.
- Use percentage points (`\pp`) for differences between percentage scores.
- Numbers from the AAAI rebuttal enter the paper only after the script/output that produces them is committed (Phase 1).

## Layout
| File | Content |
|---|---|
| `Section/0_Abstract.tex` … `7_Conclusion.tex` | Main paper (8 pages). Sec. 5 = RQ1, Sec. 6 = RQ2–RQ4 (skeleton) |
| `Section/Limitations.tex`, `Ethics.tex` | Unnumbered, not counted in the page limit |
| `Section/Appendix/A_…` – `O_…` | One file per appendix; each file names its data source at the top |
| `table/`, `Figures/` | Tables / figures (from the AAAI version unless noted) |
