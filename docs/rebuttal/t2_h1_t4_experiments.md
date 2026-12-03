# Rebuttal experiments — code và cách tái hiện

Ba thí nghiệm rebuttal (T2, H1, T4) được tái hiện từ cache dữ liệu đã có trong
repo; chỉ bước export review là đọc Supabase (read-only). Chạy từ repo root
(`vialect-bench/`), không cần GPU hay API key của model:

```bash
python -m pip install -r requirements-analysis.txt   # pandas/numpy nếu chưa có

# 0. Export bảng review từ Supabase (đọc .env.local của app ở thư mục cha)
python scripts/rebuttal/t2_export_reviews.py

# 1. T2 (aS43 Q2) — Table 1, agreement, subset flags
python scripts/rebuttal/t2_analyze_review_quality.py

# 2. H1 (S8qy Q3) — gaps + harmful flips trên fully-passing subset
python scripts/rebuttal/h1_analyze_strict_subset.py

# 3. T4 (78qm Q2) — thống kê rewrite (spans, tokens, chars, category × dialect)
python scripts/rebuttal/t4_analyze_rewrite_stats.py
```

## Map câu hỏi reviewer ↔ script ↔ artifact

| Câu hỏi | Script | Artifact chính (`paper_artifacts/rebuttal/`) |
| --- | --- | --- |
| aS43 Q2 — Dataset quality, Table 1, agreement | `t2_analyze_review_quality.py` | `t2_rating_distribution.csv`, `t2_agreement.csv`, `t2_hard_examples.csv`, `t2_summary.json` |
| S8qy Q3 — Fully-passing subset robustness | `h1_analyze_strict_subset.py` (dùng join của T2) | `h1_model_summary.csv`, `h1_task_summary.csv`, `h1_bootstrap_summary.json` |
| 78qm Q2 — Rewrite statistics | `t4_analyze_rewrite_stats.py` | `t4_summary_statistics.csv`, `t4_spans_distribution.csv`, `t4_by_dialect.csv`, `t4_category_by_dialect.csv` |

Intermediate (không phải bảng paper): `outputs/rebuttal/t2_review_quality/t2_final_review_join.csv`
(2.400 dòng, flag subset cho từng rewrite) và `outputs/rebuttal/t4_rewrite_stats/t4_per_sentence_changes.csv`.

## Dữ liệu đầu vào

| Nguồn | Vai trò |
| --- | --- |
| `data/rebuttal_export/*.csv` | Export read-only các bảng `annotations`, `reviews` (652 expert review), `screening_reviews` (1.877 automated checker), `adjudications` (0), `sample_assignments` (2.400) từ Supabase của platform. **Không commit** (chứa UUID annotator/reviewer và comment nội bộ); tái tạo bằng `t2_export_reviews.py` |
| `data/vialectbench_finalized_6.json` | 2.400 rewrite finalized — join review → rewrite qua `annotation_id` (fallback theo `(sample_id, annotator_id)` cho 271 dòng đã qua text-cleaning) |
| `outputs/direct_prompting/*.jsonl` | Prediction 10 model × 2.800 dòng (có sẵn, không chạy lại inference) |
| `outputs/finalized_6_complete_six_intrinsic_analysis/perplexity_pairwise_results.csv` | 2.400 cặp baseline/dialect (task-bearing field) cho T4 |
| `outputs/lexical_substitution_analysis/dialectal_substitution_records.csv` | 4.480 span đã phân loại category (cho bảng category × dialect của T4) |

## Quy ước tính

- **Metric** theo EDA: exact-match accuracy cho MCQA/NLI/SENT, token-F1 cho QA
  (correct = EM). Harmful flip = đúng trên standard, sai trên dialect của cùng
  source case. Drop = điểm standard − điểm dialect trên cùng tập case.
- **Fully-passing subset** (H1) = rewrite mà mọi review đang có (expert +
  automated checker) đều chấm dialect authenticity = YES: **948/2.400** (47.5% của 1.994 rewrite có review).
- **Agreement** (T2) tính trên 59 cặp dual expert review của annotation finalized:
  exact + Cohen's kappa + PABAK + weighted (1/0.5/0). Kappa thô ≈ 0 là hiệu ứng
  prevalence (marginal nghiêng YES), không phải hai reviewer độc lập ngẫu nhiên.
- **T4**: spans = các khối non-equal của `difflib.SequenceMatcher` trên token;
  % tokens đổi tính theo phía standard; % ký tự = Levenshtein / độ dài standard.
  Span "single-word" = 1 từ phía standard (71.5% của 4.480 span).

## Số đã kiểm chứng khớp draft (2026-12-02)

- T2: dual-expert exact 89.8/49.2/78.0%, PABAK 0.85/0.24/0.67, weighted
  94.1/72.9/85.6%; review window 2026-06-22 → 2026-07-09; hard example
  MCQA_0096_0/PNT4 nằm trong `t2_hard_examples.csv` (35 ví dụ).
- H1: mean drop 2.82 → 2.10 pts (CI 1.59–2.58), harmful flips 5.34% → 4.10%;
  9/10 model vẫn giảm (chỉ Gemma 3 4B ngang); QA vẫn chịu ảnh hưởng nhất
  (5.2 → 3.4 pts).
- T4: 19.0% verbatim; mean 3.00 spans, 4.10 từ, 14.8% tokens, 9.8% ký tự;
  22.5% single-span, 58.5% ≥ 2 spans; category top: Predicate 21.5%,
  Interrogatives 21.2%, Negation/Function 13.9%.

## Lưu ý về Table 1 trong bản nộp

Table 1 của `submission.pdf` (semantic YES 72.1%, dialect YES 58.4%, guideline
YES 76.2%) được tính từ pool rating **tại thời điểm nộp** (1.652 rating = 652
expert + 1.000 automated checker lúc đó). Pool hiện tại có thêm automated-checker
rating thu thập sau đó (2.529 rating, trong đó 2.480 trên annotation finalized → dialect YES
54.7%).
Khi viết revision cần quyết định: giữ số cũ kèm clarify phương pháp, hay cập nhật
bằng pool đầy đủ hiện nay (xem `t2_rating_distribution.csv` cho cả hai nguồn
expert/automated checker tách bạch).
