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
| **M3** sampling strategy | aS43 Q4, S8qy Q1 | Minh | — *(chưa có script, xem Lỗ hổng)* | — | `docs/rebuttal.md` (Part 3) | §3.1, App. B |
| **T2** review quality / Table 1 / agreement | aS43 Q2 | Trinh | `t2_export_reviews.py` (Supabase, read-only), `t2_analyze_review_quality.py` | `outputs/rebuttal/t2_review_quality/t2_final_review_join.csv`, `paper_artifacts/rebuttal/t2_review_quality/` | `t2_h1_t4_experiments.md` | §3.2, App. D–E |
| T2 (phụ) quality từ metadata annotation | aS43 Q2 | Nam | `t2_annotation_metadata_quality.py` | `outputs/rebuttal/t2_review_quality/annotation_metadata/` | `n1_n2_t5_code_guide.md` §4 | App. D |
| **H1** strict-authenticity subset | S8qy Q3 | Trinh | `h1_analyze_strict_subset.py` | `paper_artifacts/rebuttal/h1_strict_subset/` | `t2_h1_t4_experiments.md` | App. J |
| **T4** rewrite statistics | 78qm Q2 | Trinh | `t4_analyze_rewrite_stats.py` | `outputs/rebuttal/t4_rewrite_stats/`, `paper_artifacts/rebuttal/t4_rewrite_stats/` | `t2_h1_t4_experiments.md` | §3.2, App. F |
| **N1** QA EM và so sánh chéo task | aS43 Q3+Q5 | Nam | `n1_qa_em_analysis.py` | `paper_artifacts/rebuttal/n1_qa_em/` | `n1_n2_t5_code_guide.md` | §5 RQ1, App. I |
| **N2** QA error taxonomy | S8qy Q2 | Nam | `n2_qa_error_taxonomy.py` (import từ `n1_…`) | `paper_artifacts/rebuttal/n2_qa_error_taxonomy/` | `n1_n2_t5_code_guide.md` | §6 RQ2 |
| **T5** linguistic causes | aS43 Q6 | Nam | `t5_linguistic_causes.py` (import từ `n1_…`) | `paper_artifacts/rebuttal/t5_linguistic_causes/` | `n1_n2_t5_code_guide.md` | §6 RQ2 |
| **H3** generation robustness | 78qm Q3 | Nhân | — *(runner chỉ có trên máy Nhân)* | `outputs/rebuttal/h3_generation/` | `h3_generation.md` | App. N |
| **T6** dialect granularity | sxJf Q4 | Nhân | — *(trả lời bằng lập luận, không có code)* | — | rebuttal md (sxJf Q4) | Limitations, App. A |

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

## Lỗ hổng và lưu ý (cần xử lý ở Phase 1)

1. **T2 không tái tạo được từ bản clone mới.** Script cần bản export Supabase (`data/rebuttal_export/`).
   Bản export chứa UUID annotator và comment nội bộ nên không được commit. H1 vẫn chạy được nhờ
   `t2_final_review_join.csv` đã commit. Với supplement ACL, cần một bản export đã ẩn danh.
2. **M3 chưa có script.** Bảng pool/eligible/selected trong `docs/rebuttal.md` (Part 3) chưa có code
   sinh ra. Cần viết `scripts/rebuttal/m3_sampling_stats.py`, tái dùng `src/select_samples.py` và
   `configs/datasets.yaml`. Repo không chứa source pool đầy đủ, nên script phải tải từ HF.
3. **H3 chưa có runner.** Bundle chỉ có prediction và review sheet. Nếu paper giữ H3 (App. N), cần
   commit runner và notebook của Nhân.
4. **Ghi chú của Nam lệch với file thật ở N2.** `n1_n2_t5_code_guide.md` liệt kê file như
   `flip_localisation.csv`, nhưng file thật là `t1_wrong_answer_type.csv` … `t6_*.csv`.
5. **Bảng TeX của N1.** Bản `.tex` đã commit in đậm cả các giá trị hoà nhau, còn script chỉ in đậm một
   giá trị. Số liệu giống nhau.
6. **File đã xoá.** `n1_qa_em/rebuttal_table_qa_em_f1.csv` là bản cũ chưa làm tròn của
   `rebuttal_table_qa_em_f1_combined.csv` và không script nào sinh ra nó. Bản cũ vẫn còn trong lịch sử git.
7. **Hình và bảng review thời điểm nộp bài.** Merge `namth` mang theo các commit tháng 7 của `main`:
   - `figure_iaa_*`, `figure_*_review_distribution.png` và `table_review_*` trong
     `paper_artifacts/dataset_analysis/`;
   - `data/dataset_metadata.json`.

   Đây là snapshot database lúc nộp AAAI (nguồn của Table 1 bản nộp) và không có script sinh lại. Bản
   `table_dataset_composition.csv` cũ của `main` bị loại vì đè lên bản EDA hiện hành.
8. **Notebook và hash của M1 ghi đường dẫn Molab** (`/marimo/...`, `rebuttal_base_instruct/...`).
   Đây là provenance, cố ý không sửa.
