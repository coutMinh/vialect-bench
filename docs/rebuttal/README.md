# Phase-1 rebuttal experiments — chỉ mục

Mỗi thí nghiệm rebuttal AAAI-27 có một mã task (cột **Task**, theo bảng phân công trong
`VialectBench - Rebuttal Phase - AAAI 2027.md`). Mọi script, kết quả và ghi chú của task đó
dùng cùng một tiền tố, nên tìm theo mã là ra hết:

```text
scripts/rebuttal/<task>_*.py              code (chạy từ repo root)
outputs/rebuttal/<task>_<topic>/          kết quả thô / trung gian / prediction
paper_artifacts/rebuttal/<task>_<topic>/  bảng CSV/TeX/MD dùng cho paper
docs/rebuttal/<task...>.md                ghi chú gốc của người làm
notebooks/rebuttal/                       notebook đã chạy (snapshot)
```

Ngoại lệ duy nhất là **M2**. Dữ liệu của M2 đã nằm trong bundle chung (`docs/rebuttal_manifest.json`
hash các file này, `notebooks/EDA.ipynb` đọc chúng), nên dữ liệu được giữ nguyên vị trí cũ.
Chỉ script của M2 được chuyển sang `scripts/rebuttal/`.

Nhánh tích hợp: `acl/phase1-integration`. Nhánh này được tạo từ `origin/rebuttal/cleanup` và gộp thêm:
- `origin/trinh`;
- `origin/rebuttal/namth`, mang theo cả `origin/main`;
- phần H3 của `origin/NhanLe`;
- M1 và M3 của Minh.

## Bảng tổng hợp

| Task | Reviewer | Người làm | Script (`scripts/rebuttal/`) | Kết quả | Ghi chú gốc | Dùng trong paper ACL |
|---|---|---|---|---|---|---|
| **M1** model factors (base vs Instruct) | sxJf Q2 | Minh | `m1_run_base_instruct.py` (GPU, Molab), `m1_analyze_base_instruct.py` | `outputs/rebuttal/m1_base_instruct/`, `paper_artifacts/rebuttal/m1_base_instruct/` | `m1_base_instruct.md`, `notebooks/rebuttal/m1_base_instruct_molab.py` | §6 RQ3, App. L |
| **M2** normalization baseline | sxJf Q3 | Nhân | `m2_prepare_normalizer_{full,rescue}.py`, `m2_run_normalizer_full_predictions.py`, `m2_analyze_normalizer_full.py`, `m2_export_normalizer_case_studies.py`, `m2_write_normalizer_full_manifest.py` | *(giữ chỗ cũ)* `outputs/normalizer_full/`, `outputs/normalizer_rescue/`, `outputs/normalized_direct_prompting{,_full}/`, `paper_artifacts/direct_prompting/paper_table_normalizer_*` | `m2_normalization.md` | §6 RQ4, App. M |
| **M3** sampling strategy | aS43 Q4, S8qy Q1 | Minh (script do Trinh viết lại) | `m3_sampling_stats.py` (tải pool từ HF) | `paper_artifacts/rebuttal/m3_sampling/` | `docs/rebuttal.md` (Part 3) | §3.1, App. B |
| **T2** review quality / Table 1 / agreement | aS43 Q2 | Trinh | `t2_export_reviews.py` (Supabase, read-only), `t2_analyze_review_quality.py` | `outputs/rebuttal/t2_review_quality/t2_final_review_join.csv`, `paper_artifacts/rebuttal/t2_review_quality/` | `t2_h1_t4_experiments.md` | §3.2, App. D–E |
| T2 (phụ) quality từ metadata annotation | aS43 Q2 | Nam | `t2_annotation_metadata_quality.py` | `outputs/rebuttal/t2_review_quality/annotation_metadata/` | `n1_n2_t5_code_guide.md` §4 | App. D |
| **H1** strict-authenticity subset | S8qy Q3 | Trinh | `h1_analyze_strict_subset.py` | `paper_artifacts/rebuttal/h1_strict_subset/` | `t2_h1_t4_experiments.md` | App. J |
| **T4** rewrite statistics | 78qm Q2 | Trinh | `t4_analyze_rewrite_stats.py` | `outputs/rebuttal/t4_rewrite_stats/`, `paper_artifacts/rebuttal/t4_rewrite_stats/` | `t2_h1_t4_experiments.md` | §3.2, App. F |
| **N1** QA EM và so sánh chéo task | aS43 Q3+Q5 | Nam | `n1_qa_em_analysis.py` | `paper_artifacts/rebuttal/n1_qa_em/` | `n1_n2_t5_code_guide.md` | §5 RQ1, App. I |
| **N2** QA error taxonomy | S8qy Q2 | Nam | `n2_qa_error_taxonomy.py` (import từ `n1_…`) | `paper_artifacts/rebuttal/n2_qa_error_taxonomy/` | `n1_n2_t5_code_guide.md` | §6 RQ2 |
| **T5** linguistic causes | aS43 Q6 | Nam | `t5_linguistic_causes.py` (import từ `n1_…`) | `paper_artifacts/rebuttal/t5_linguistic_causes/` | `n1_n2_t5_code_guide.md` | §6 RQ2 |
| **H3** generation robustness | 78qm Q3 | Nhân | — *(runner chỉ có trên máy Nhân)* | `outputs/rebuttal/h3_generation/` | `h3_generation.md` | App. N |
| **T6** dialect granularity | sxJf Q4 | Nhân | — *(trả lời bằng lập luận, không có code)* | — | rebuttal md (sxJf Q4) | Limitations, App. A |
| **T7** metric hardening (AI review) | AI review, aS43 Q3/Q5 | Trinh | `t7_evaluation_metrics.py` | `paper_artifacts/rebuttal/t7_evaluation_metrics/` | mục này | §4, §5, App. H–I–K |

Ghi chú về phân công: theo commit, nhánh `rebuttal/namth` chứa **N1, N2, T5** và phần phụ
annotation-metadata của T2. Còn **T2, H1, T4** nằm ở nhánh `trinh`.

## Chạy lại

Chạy từ repo root, cần Python ≥ 3.10 và `pip install -r requirements-analysis.txt`. Các lệnh dưới đây
không cần GPU hay API key, trừ khi có ghi chú khác.

```bash
# T2 (cần credentials Supabase trong ../.env.local; xuất ra data/rebuttal_export/, KHÔNG commit)
python scripts/rebuttal/t2_export_reviews.py
python scripts/rebuttal/t2_analyze_review_quality.py
python scripts/rebuttal/t2_annotation_metadata_quality.py

python scripts/rebuttal/h1_analyze_strict_subset.py      # đọc join CSV đã commit của T2
python scripts/rebuttal/t4_analyze_rewrite_stats.py
python scripts/rebuttal/n1_qa_em_analysis.py              # chạy trước N2/T5
python scripts/rebuttal/n2_qa_error_taxonomy.py
python scripts/rebuttal/t5_linguistic_causes.py           # ~1 phút

python scripts/rebuttal/m2_analyze_normalizer_full.py
python scripts/rebuttal/m2_export_normalizer_case_studies.py

D=outputs/rebuttal/m1_base_instruct
python scripts/rebuttal/m1_analyze_base_instruct.py --output-dir paper_artifacts/rebuttal/m1_base_instruct \
  --pair $D/qwen_2_5_3b_base.jsonl $D/qwen_2_5_3b_instruct_fresh.jsonl \
  --pair $D/qwen_2_5_7b_base.jsonl $D/qwen_2_5_7b_instruct_fresh.jsonl \
  --candidate-pair $D/qwen_2_5_3b_base_candidate_scoring.jsonl $D/qwen_2_5_3b_instruct_candidate_scoring.jsonl \
  --candidate-pair $D/qwen_2_5_7b_base_candidate_scoring.jsonl $D/qwen_2_5_7b_instruct_candidate_scoring.jsonl

# M3 — cần mạng lần đầu (tải pool HF); KHÔNG ghi đè data/*_100.jsonl
python scripts/rebuttal/m3_sampling_stats.py

# T7 — metrics AI review yêu cầu, từ cache direct_prompting
python scripts/rebuttal/t7_evaluation_metrics.py
```

Các script cần GPU hoặc API, không chạy lại khi chỉ phân tích:
- `m1_run_base_instruct.py`
- `m2_prepare_normalizer_*.py`
- `m2_run_normalizer_full_predictions.py`

## Kiểm chứng (2026-12-03)

Sau khi sắp xếp lại, tôi chạy lại toàn bộ script phân tích ở vị trí mới: H1, T4, N1, N2, T5,
T2-metadata, M1-analyze, M2-analyze và M2-export.
- **Mọi bảng số giống hệt bản đã commit** của từng người.
- Chỉ có chuỗi đường dẫn trong metadata thay đổi. Metadata của M1 được giữ nguyên bản Molab.
- `python scripts/check_rebuttal_bundle.py` báo OK (126 file).

Đối chiếu số đã nộp trong rebuttal với file kết quả:

| Task | Số trong rebuttal | File |
|---|---|---|
| T2 | dual-expert exact agreement 89.8 / 49.2 / 78.0 (n = 59) | `t2_review_quality/t2_agreement.csv` |
| H1 | drop 2.82 → 2.10 pp, harmful flip 5.34 → 4.10 % (948 rewrite) | `h1_strict_subset/h1_bootstrap_summary.json` |
| T4 | 81.0 % rewrite có thay đổi; trung bình 3.0 span | `t4_rewrite_stats/t4_summary_statistics.csv` |
| N1 | QA EM drop 2.7 pp, relative 7.4 % | `n1_qa_em/rebuttal_table_cross_task_relative.csv` |
| N2 | 321 lỗi; 61.1 + 16.8 = 77.9 % tìm đúng vùng đáp án | `n2_qa_error_taxonomy/t1_wrong_answer_type.csv` |
| T5 | interrogative/negation ≈ 20 % số flip | `t5_linguistic_causes/t11a_variance_explained.csv` |
| M1 | bảng Base/Instruct (ER/NLI/MCQA) | `m1_base_instruct/candidate_comparison_table.md` (*candidate-scoring*, không phải bảng generation) |
| M2 | +1.85 pp trung bình 4 task, 65.5 % gap | `paper_artifacts/direct_prompting/paper_table_normalizer_full_by_task.csv` |

## Bổ sung 2026-12-05 (M3 + T7, Bước 1 của partner)

**M3** (`m3_sampling_stats.py`): funnel chọn mẫu tái lập đúng 100 % ở 4 task
(pool → candidates → eligible → selected khớp `data/selection_summary.csv`);
selected khớp `data/<task>_100.jsonl` 100/100 (nli, qa, mcqa) và 99/100
(sentiment: chạy lại chọn `_source_index` 574 thay cho 3427). Bổ sung độ dài
và trigger density mức pool cho App. B.

**T7** (`t7_evaluation_metrics.py`): parse-failure / HFR điều kiện /
beneficial flip / prediction disagreement / bootstrap CI / QA EM cạnh F1 /
bảng instability của App. K. Đối chiếu chéo với bảng EDA hiện có:
harmful flip, beneficial flip, prediction flip và gap per-model chênh ≤ 0.05 pp
(làm tròn). Bảng instability App. K tái lập đúng 18/18 ô. Kết quả chính:

- Gap trung bình (pp, CI 95 % bootstrap theo 400 source case): Qwen 0.5B
  **4.54** [2.63, 6.53] → paper dùng **4.5**, nhất quán với 3B = 4.4 và 7B = 2.7.
  9/10 model có CI loại trừ 0; riêng GPT-4o CI chứa 0 (1.00 [−0.76, 2.81]).
- Vistral 7B vi phạm schema JSON hàng loạt (90–96 % ở mcqa/nli) nhưng nguyên nhân
  là key tiếng Việt `{"trả lời": ...}`; fallback parser vẫn lấy được đáp án nên
  điểm số không ảnh hưởng. Bảng T7 tách bạch `json_schema_failure` và
  `no_json_object`.

## Lỗ hổng và lưu ý (cần xử lý ở Phase 1)

1. **T2 không tái tạo được từ bản clone mới.** Script cần bản export Supabase (`data/rebuttal_export/`).
   Bản export chứa UUID annotator và comment nội bộ nên không được commit. H1 vẫn chạy được nhờ
   `t2_final_review_join.csv` đã commit. Với supplement ACL, cần một bản export đã ẩn danh.
2. **M3 đã có script (2026-12-05).** `m3_sampling_stats.py` tái lập đúng funnel của lần chọn mẫu
   gốc: pool → candidates → eligible → selected khớp 100% `data/selection_summary.csv` ở cả 4 task;
   selected khớp `data/<task>_100.jsonl` 100/100 với nli/qa/mcqa và 99/100 với sentiment (lần chạy
   lại chọn `_source_index` 574 thay cho 3427 — ranh giới đồng điểm hoặc khác bản HF dataset).
   Script cũng tính độ dài và trigger density ở mức pool (đã hứa S8qy Q1): 82–93 % dòng pool có
   ≥1 trigger lexicon; 100 dòng được chọn đậm hơn hẳn (4.1–7.8 trigger, 3.2–5.4 category).
3. **Audit 10 % KHÔNG có dữ liệu.** Bảng `qc_audits` trên platform Supabase có **0 dòng**
   (`t2_export_reviews.py` đã thêm export bảng này, chạy 2026-12-05). Bảng `expert_checks` cũng 0 dòng.
   Không thể báo cáo "kết quả audit 10 %" như đã hứa aS43 Q2 từ DB; partner phải quyết định chạy lại
   audit hoặc phát biểu lại. Fast-path/expert-review vẫn tính được từ metadata `final_status` của
   annotation v6 (xem `outputs/rebuttal/t2_review_quality/annotation_metadata/s1_*`).
4. **H3 chưa có runner.** Bundle chỉ có prediction và review sheet. Nếu paper giữ H3 (App. N), cần
   commit runner và notebook của Nhân.
5. **Ghi chú của Nam lệch với file thật ở N2.** `n1_n2_t5_code_guide.md` liệt kê file như
   `flip_localisation.csv`, nhưng file thật là `t1_wrong_answer_type.csv` … `t6_*.csv`.
6. **Bảng TeX của N1.** Bản `.tex` đã commit in đậm cả các giá trị hoà nhau, còn script chỉ in đậm một
   giá trị. Số liệu giống nhau.
7. **File đã xoá.** `n1_qa_em/rebuttal_table_qa_em_f1.csv` là bản cũ chưa làm tròn của
   `rebuttal_table_qa_em_f1_combined.csv` và không script nào sinh ra nó. Bản cũ vẫn còn trong lịch sử git.
8. **Hình và bảng review thời điểm nộp bài.** Merge `namth` mang theo các commit tháng 7 của `main`:
   - `figure_iaa_*`, `figure_*_review_distribution.png` và `table_review_*` trong
     `paper_artifacts/dataset_analysis/`;
   - `data/dataset_metadata.json`.

   Đây là snapshot database lúc nộp AAAI (nguồn của Table 1 bản nộp) và không có script sinh lại. Bản
   `table_dataset_composition.csv` cũ của `main` bị loại vì đè lên bản EDA hiện hành.
9. **Notebook và hash của M1 ghi đường dẫn Molab** (`/marimo/...`, `rebuttal_base_instruct/...`).
   Đây là provenance, cố ý không sửa.
