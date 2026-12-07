# Handoff: VialectBench → ACL Rolling Review

*Cập nhật 2026-12-04. Nhánh `acl/phase1-integration`.*

Tài liệu này giao lại toàn bộ trạng thái của bản ACL cho hai người làm song song:

| Người | Phụ trách |
|---|---|
| **Partner (annotation leader)** | Đưa các nội dung đã hứa trong rebuttal AAAI vào paper ACL (mọi `\TODO` liên quan đến dataset, số liệu và appendix) và trả lời các câu hỏi về quy trình annotation. |
| **Minh** | Thí nghiệm **model behavior (RQ4)**, model mới, khung RQ, abstract, intro, conclusion. |

Nếu bắt đầu một session mới (người hoặc coding agent), đọc theo thứ tự:
1. tài liệu này;
2. [AGENT.md](../AGENT.md): dữ liệu, join key, quy ước metric;
3. [docs/rebuttal/README.md](rebuttal/README.md): script và kết quả của từng thí nghiệm rebuttal.

---

## 1. Bối cảnh

- **AAAI-27:** bị reject ngày 2026-12-01, điểm 4/5/5/6/9. AC kết luận *"weak insights, only evaluating old LLMs"*.
- **Mục tiêu ACL:** chuyển paper từ "benchmark + số liệu thô" sang "benchmark + chẩn đoán vì sao model lỗi", đồng thời thêm model mới.
- **Benchmark:** 400 câu nguồn Standard (100 mỗi task) × 6 nhóm phương ngữ = 2,400 rewrite do người viết.
  - Task và nguồn: ER (UIT-VSMEC), NLI (ViANLI), QA (UIT-ViQuAD2.0), MCQA (**ViMMRC 2.0**; không gọi là VIMQA).
  - Nhóm phương ngữ: PNB, PNN, PNT1–PNT4.
  - Mô hình đã đánh giá (10): Qwen2.5 0.5B/3B/7B, Llama-3.1-8B, Mistral-7B, Gemma-2-9B, Gemma-3-4B, Vistral-7B, SeaLLMs-v3-7B, GPT-4o.
- **Nguồn tài liệu.** Các file sau **không nằm trong repo public**; hỏi Minh nếu cần:
  - review OpenReview AAAI (PDF);
  - ghi chú rebuttal `VialectBench - Rebuttal Phase - AAAI 2027.md`: review, phân công và rebuttal đã nộp;
  - `Resubmission.md`: kế hoạch Phase 0–4 chi tiết;
  - `Model_behavior.md`: thiết kế RQ4.

## 2. Paper ACL hiện tại (`paper_ACL/`)

**Build.**
- Bản làm việc chính ở Overleaf; bản local `paper_ACL/` được đồng bộ lần cuối 2026-12-03 16:03.
- Compile bằng pdfLaTeX + BibTeX. Tiếng Việt dùng `babel` + `fontenc` T5 (vntex).
- `\usepackage[review]{acl}` cho bản ẩn danh; dùng `final` cho camera-ready, `preprint` cho arXiv.

**Quy ước** (chi tiết trong `paper_ACL/README.md`):

| Loại | Cách dùng |
|---|---|
| Tên benchmark | `\vialect` |
| Cross-ref | `\Tableref{}`, `\Figureref{}`, `\Sectionref{}`, `\Appendixref{}`, `\RQref{}`, `\Promptref{}` |
| Box (định nghĩa trong `utils/custom_style.tex`) | `\contribution`, `\keyquestion` + `\researchquestion`, `definition`, `discussion` (takeaway), `futurework`, `datasetexample`, `\datasetbox`, `promptbox` |
| Ghi chú tác giả | `\minh{}`, `\trinh{}`, `\nhan{}`, `\nam{}`, `\cuong{}`, `\luan{}`, `\duc{}`, `\TODO{}`; tắt hết bằng `\showcommentsfalse` trong `utils/comments.tex` trước khi nộp |
| Đơn vị | Chênh lệch giữa hai điểm phần trăm viết bằng `\pp` (percentage points) |

**Quy tắc số liệu.** Một con số chỉ được vào paper khi đã có script và output được commit (xem §5).

**Cấu trúc file.**

| File | Nội dung hiện tại |
|---|---|
| `Section/0_Abstract.tex` | Abstract bản AAAI, cần viết lại sau Phase 2 |
| `Section/1_Introduction.tex` | Figure 1 `fig:overview`; contribution trong box `\contribution` |
| `Section/2_Related_Work.tex` | Đã có đoạn về VALUE/Multi-VALUE, chưa nêu điểm khác biệt |
| `Section/3_Benchmark.tex` | §3.1 Data Sourcing (4 `\datasetbox`); §3.2 Annotation & QA (Table 1 `tab:review_summary_combined`, hình pipeline); §3.3 Dataset Evaluation (PPL, `tab:intrinsic`) |
| `Section/4_Experimental_Setup.tex` | Box RQ1–RQ4, mô tả model, implementation, định nghĩa HFR trong box `definition` |
| `Section/5_Results.tex` | RQ1, gồm 3 đoạn: brittleness ở mọi model / QA ảnh hưởng rộng nhất / phương ngữ Trung bộ; `tab:task-dialect-performance-matrix`, `tab:task-dialect-delta`, `fig:model_performance_flip` |
| `Section/6_Analysis.tex` | Khung RQ2, RQ3, RQ4: mới có `\TODO` mô tả nội dung |
| `Section/7_Conclusion.tex` | Conclusion bản AAAI; phần Discussion cũ để dạng comment |
| `Section/Limitations.tex`, `Ethics.tex` | Không tính vào 8 trang |
| `Section/Appendix/A_…O_*.tex` | Mỗi appendix một file; dòng đầu file ghi nguồn dữ liệu |

**Appendix.**

| Mục | Trạng thái |
|---|---|
| A Taxonomy, C Lexicon, D Annotation protocol | Lấy lại từ bản ACL cũ |
| E Rubric | Đã có định nghĩa Yes/Partial/No, nhưng do Claude viết: **cần partner kiểm tra** |
| G Dataset examples | 4 ví dụ thật từ dữ liệu (SENT_1172, NLI_6155, QA_9767, MCQA_0002_4), mỗi ví dụ đủ 6 phương ngữ |
| H Prompts | Prompt nguyên văn từ `src/prompting.py` |
| K Instability | Bảng instability từ bản AAAI |
| B, F, I, J, L, M, N, O | Mới là khung kèm `\TODO` |

## 3. Cấu trúc RQ mới (Minh đã quyết định)

| RQ | Nội dung | Người viết |
|---|---|---|
| **RQ1** Robustness | Gap, flip, instability, **cộng thêm yếu tố model** (trước đây là RQ3): quy mô Qwen 0.5B/3B/7B, **base vs Instruct**, model thích nghi vùng, model mới. Đưa vào đoạn "Dialect brittleness is present across all evaluated models". RQ1 hiện quá dài nên bảng per-model chuyển xuống App. I, thân bài giữ một hình và một bảng tóm tắt. | Partner viết phần M1; Minh viết phần model mới |
| **RQ2** Yếu tố gây lỗi | Từ kích hoạt lỗi: *nỏ* (phủ định), *mô* (từ để hỏi). Với QA, lỗi nằm ở việc hiểu câu hỏi chứ không phải ở việc dóng câu hỏi với ngữ cảnh. Nguồn: T5, N2. | Partner |
| **RQ3** Mitigation | Normalization phương ngữ → chuẩn (M2). Probe generation (H3) chuyển xuống App. N. | Partner |
| **RQ4** Model behavior: *dialect knowledge ≠ dialect understanding* | Model có biết nghĩa từ địa phương mà vẫn không dùng được khi giải task không (thiết kế trong `Model_behavior.md`) | **Minh** |

Một đề xuất còn mở: có thể gộp RQ3 vào RQ4, vì bảng can thiệp của RQ4 đã có hàng "full normalization", và tận dụng lại output M2. Nếu gộp, paper còn 3 RQ. Minh sẽ chốt sau pilot.

**Tóm tắt thiết kế RQ4** (chi tiết trong `Model_behavior.md`):
- Với mỗi cặp Standard–Dialect, đo:
  - E0: task trên câu Standard;
  - E1: model có biết nghĩa của từ phương ngữ trong ngữ cảnh không;
  - E2: model diễn đạt lại câu sang Standard có giữ đúng nghĩa không;
  - E3: task trên câu phương ngữ;
  - E4: can thiệp trong prompt.
- Các điều kiện can thiệp:
  - C0 hỏi thẳng;
  - C2 model tự giải thích nghĩa trước rồi mới giải task;
  - C3 cung cấp sẵn nghĩa từ (oracle gloss);
  - C5 thay riêng từ phương ngữ bằng từ chuẩn. **Đây chính là counterfactual đã hứa với reviewer S8qy.**
  - C7 placebo;
  - full normalization: dùng lại output M2.
- Chỉ số:
  - KUG = P(task sai trên câu phương ngữ | biết nghĩa từ, đúng trên Standard);
  - SUG: như KUG, thêm điều kiện diễn đạt lại đúng nghĩa;
  - OKR: tỉ lệ lỗi được khắc phục khi cung cấp nghĩa từ.
- **Pilot:** 100–200 biến thể chứa *nỏ*/*mô*; nhóm đối chứng là *chi*, *răng*, *ni*, *tau* (các từ không thấy tác động); 3–4 model.
- **Lưu ý về mẫu:** chỉ có 8 câu hỏi mà *nỏ* là chỗ sửa duy nhất (*mô* có 31; xem `t5_linguistic_causes/t14_single_edit_by_word.csv`). Vì vậy pilot phải dùng cả câu có nhiều chỗ sửa và cung cấp nghĩa cho mọi chỗ sửa.

**Phân chia file để tránh sửa trùng trên Overleaf:**
- Minh sửa: `4_Experimental_Setup.tex` (box RQ, đoạn Models), phần RQ4 trong `6_Analysis.tex`, appendix mới cho RQ4, `0_Abstract.tex`, contribution trong `1_Introduction.tex`, `7_Conclusion.tex`.
- Partner sửa mọi file còn lại.

## 4. Nhận xét của Minh đã chốt (áp dụng ngay)

| Vị trí | Quyết định |
|---|---|
| `D_annotation.tex:26` | `Q_norm` tính trên **3 tiêu chí**. Sửa câu ở §3.2, chỗ đang ghi 2 tiêu chí. |
| `C_lexicon.tex:11` | Lexicon dùng để **gợi ý làm giàu dữ liệu, không bắt buộc**, nhằm giữ độ tự nhiên của câu. Viết một câu thống nhất cho §3.2 và App. C. |
| `A_dialect_taxonomy.tex:16` | **Không** thêm bảng nhãn vùng của các paper khác, chỉ cite. Vẫn cần bib cho Vietnam-Celeb, ViSpeech (PACLIC 2024), IARPA Babel, và sửa dấu tiếng Việt trong `hoang2009phuongngu`. |
| `3_Benchmark.tex:52` | Table 1 trình bày kém và thiếu thông tin. Cần thiết kế lại, và giải thích kỹ ở App. E (`app:quality`). |
| `4_Experimental_Setup.tex:23`, `6_Analysis.tex:29` | Xoá RQ3, chuyển nội dung vào RQ1, thêm RQ về model behavior (§3 ở trên). |

## 5. Số liệu rebuttal: đã có gì

Toàn bộ code và kết quả rebuttal của 4 thành viên đã được gom vào nhánh này, sắp xếp theo mã task (`scripts/rebuttal/`, `outputs/rebuttal/`, `paper_artifacts/rebuttal/`). Chạy lại ngày 2026-12-03 cho ra **đúng bảng đã commit**.

Một số `\TODO` trong paper ghi "chưa có trong repo". Thông tin đó **đã cũ**: kết quả của M2, T2, H3 hiện đã có.

**Số đã nộp và khớp với file** (đường dẫn tính từ `paper_artifacts/rebuttal/`, trừ khi ghi khác):

| Mã | Reviewer | Số | File |
|---|---|---|---|
| T2 | aS43 Q2 | Agreement trên 59 rewrite được 2 expert chấm: exact 89.8/49.2/78.0, PABAK 0.85/0.24/0.67 | `t2_review_quality/t2_agreement.csv` |
| H1 | S8qy Q3 | Subset strict-authenticity 948 rewrite: drop 2.82→2.10 pp (CI 1.59–2.58), HFR 5.34→4.10 % | `h1_strict_subset/` |
| T4 | 78qm Q2 | 81.0 % rewrite có thay đổi; trung bình 3.0 span, 14.8 % token; bảng category × dialect | `t4_rewrite_stats/` |
| N1 | aS43 Q3/Q5 | QA EM drop 2.7 pp; relative drop 7.4 % | `n1_qa_em/` |
| N2 | S8qy Q2 | 321 lỗi; 77.9 % tìm đúng vùng đáp án; flip 22.5 % khi từ để hỏi bị rewrite so với 6.6 % khi không | `n2_qa_error_taxonomy/` |
| T5 | aS43 Q6 | *nỏ* +8.9 pp [4.6, 13.9], *mô* +9.8 pp [4.2, 16.8]; 70 % lỗi NLI là đảo entailment↔contradiction | `t5_linguistic_causes/` |
| M1 | sxJf Q2 | Bảng Base/Instruct theo **candidate scoring** (ER/NLI/MCQA) | `m1_base_instruct/candidate_comparison_table.*` |
| M2 | sxJf Q3 | +1.85 pp trung bình 4 task, khôi phục 65.5 % gap | `paper_artifacts/direct_prompting/paper_table_normalizer_full*` |
| H3 | 78qm Q3 | Chỉ có kết quả định tính | `outputs/rebuttal/h3_generation/` |

**Chưa tìm thấy nguồn hoặc còn mâu thuẫn.** Phải giải quyết trước khi đưa vào paper:
- N2: "content word 20.6 vs 18.3 %" — **không tìm thấy** trong artifact lẫn rebuttal docx; phải hỏi Nam hoặc đọc lại text đã nộp trên OpenReview. Còn "0 lỗi lấy từ chỗ khác trong passage" **đã xác minh** khớp taxonomy `n2_qa_error_taxonomy/t1_wrong_answer_type.csv` (4 nhóm lỗi phân hoạch 321 flip, không nhóm nào lấy span từ vùng khác của passage).
- M2: "rescue 106/175" và "Khổ 3→Khổ 2" — **đã truy được nguồn**: `docs/rebuttal/m2_normalization.md` (106/175 = rescue gộp PNT3 hard-failure, mẫu số là cohort mỗi model; "Khổ 3→Khổ 2" = option B của `MCQA_0147_4/PNT2`, raw output trong `outputs/normalizer_full/selected_case_studies.jsonl`).
- Gap của Qwen 0.5B: tính lại ra **4.54** (T7, bootstrap CI [2.63, 6.53]) → paper dùng **4.5**, nhất quán với 3B = 4.4 và 7B = 2.7.
- ~~M3 (sampling) chưa có script.~~ **Đã có** `scripts/rebuttal/m3_sampling_stats.py` (2026-12-05): funnel khớp 100 %, selected khớp 99–100/100; độ dài + trigger density mức pool nằm ở `paper_artifacts/rebuttal/m3_sampling/`.
- T2 cần export Supabase để chạy lại (không commit vì chứa UUID). Số annotator mỗi vùng và fast-path đã có trong `outputs/rebuttal/t2_review_quality/annotation_metadata/` (s1, s2). **Audit 10 %: bảng `qc_audits` trên platform có 0 dòng** — không thể báo cáo kết quả audit; phải quyết định chạy lại audit hoặc phát biểu lại với aS43 Q2 (xem `docs/rebuttal/README.md` mục Lỗ hổng).

## 6. Việc của partner (theo thứ tự)

### Bước 1 — Hoàn tất số liệu (code, chưa sửa paper)
1. ✅ Viết `scripts/rebuttal/m3_sampling_stats.py`, tái dùng `src/select_samples.py` và `configs/datasets.yaml` (2026-12-05; funnel khớp 100 %, output ở `paper_artifacts/rebuttal/m3_sampling/`).
2. ⚠️ Thống kê annotation: annotator mỗi vùng + fast-path + vòng review **đã có** (Nam, `t2_annotation_metadata_quality.py` → `annotation_metadata/s1, s2`). **Kết quả audit 10 %: bảng `qc_audits` = 0 dòng** — không có dữ liệu audit trên platform; partner phải quyết định (chạy lại audit / phát biểu lại). `t2_export_reviews.py` đã thêm export `qc_audits` + `expert_checks` (cả hai đều rỗng).
3. ✅ Truy nguồn hoặc tính lại các số ở §5 "chưa tìm thấy" (xem §5; còn mỗi "content word 20.6 vs 18.3 %" phải hỏi Nam).
4. ✅ Tính các metric AI review yêu cầu: `scripts/rebuttal/t7_evaluation_metrics.py` → `paper_artifacts/rebuttal/t7_evaluation_metrics/` (parse-failure schema/no-JSON tách bạch, HFR điều kiện, beneficial flip, prediction disagreement, bootstrap CI theo source case, QA EM cạnh F1).
5. ✅ Đối chiếu bảng instability (App. K): tái lập đúng 18/18 ô bằng T7 (nguồn số giờ có script); hình confidence erosion đã có trong `paper_artifacts/direct_prompting/` (copy sang `paper_ACL/Figures/` thuộc Bước 3).
6. ✅ Đã chạy `python scripts/check_rebuttal_bundle.py --update-manifest` (2026-12-07): OK 137 file, manifest đã gồm M3/T7.

### Bước 2 — Trả lời các câu hỏi về quy trình annotation
Đáp án tra từ code platform + artifact đã ghi trong
[acl_annotation_answers.md](acl_annotation_answers.md). Tóm tắt:
- [x] Luật AUTO_REJECT: **cả hai reviewer cùng NO trên một tiêu chí** (code `auto-decision.ts`); hình pipeline đúng, câu rebuttal sai. Kèm phát hiện: review dùng **3 tiêu chí** (label_preservation bỏ ngày 2026-06-09, trước cửa sổ review) — paper đang ghi 4, phải sửa.
- [x] Guideline: **có** cấm thay đổi cấu trúc câu ("giữ nguyên trật tự từ", chỉ được đổi đại từ/từ vựng/trợ từ, giữ nhãn) — không mâu thuẫn với T4 (multi-span ≠ đổi cấu trúc).
- [x] Table 1: **Trinh chốt B** (pool đầy đủ 2.480 rating, tách expert/checker) — 2026-12-07. Paper đã dùng B.
- [x] Ethics: Trinh cung cấp `Vialect_Bench_Volunteer_Consent_Agreement.docx` (2026-12-07): tuyển qua cộng đồng SEAS, consent **viết** (thỏa thuận song ngữ ký trước khi làm), thù lao = certificate + quà tượng trưng, **không IRB** (viết thẳng trong Ethics). Còn mỗi license VSMEC/ViQuAD2.0 phải check paper gốc.
- [x] App. E: đã viết lại theo UI thật (3 câu hỏi, định nghĩa hậu nghiệm được ghi rõ) — Bước 3. App. G: **machine-verify xong 2026-12-07** (text khớp verbatim dữ liệu finalized, bold = span đổi, gloss kiểm tra lại); đã thêm ví dụ SENT_0018 (Standard chứa "bây chừ"/"trất") + câu Limitations tương ứng.
- [x] Audit 10 %: **Trinh chốt "trình bày như đã khai"** (2026-12-07) — giữ nguyên đoạn Quality Assurance như bản AAAI (không nêu số liệu audit); cờ \trinh{} đã bỏ.
- [ ] "Content word 20.6/18.3 %" (N2): vẫn phải **hỏi Nam** — không có trong repo.
- [x] Làm rõ số annotator (2026-12-07): finalized có **35 annotator**, trong đó **34 viết rewrite main-workflow** (6/4/4/6/8/6); annotator PNT4 thứ 7 chỉ đóng góp 10 rewrite qualification. Đã sửa App. D + Ethics cho khớp.

### Bước 3 — Đưa vào paper (các `\TODO` thuộc phần partner)
**Trạng thái 2026-12-05: đã làm xong các mục không cần quyết định của Minh hay kiểm tra tay**, paper compile sạch (pdfLaTeX + BibTeX, 24 trang, không lỗi, không reference undefined). Chi tiết:

- ✅ `3_Benchmark.tex`: AUTO_REJECT thống nhất (cả hai NO cùng tiêu chí; 3 tiêu chí review); bảng schema mới (`table/benchmark_schema.tex`) + câu PNB là dialect treatment; câu đếm 100/task + cân bằng nhãn + luật >7 token/≥1 category; vai trò lexicon; Table 1 thiết kế lại theo **pool đầy đủ tách expert/checker** (khuyến nghị — ☐ partner chốt lại); Q_norm sửa thành 3 chiều.
- ✅ `4_Experimental_Setup.tex` (đoạn metric): gap có dấu + \pp; HFR công thức + 2 mẫu số; beneficial flip + prediction disagreement; bootstrap CI theo source case; QA EM cạnh F1; cách chấm parse-failure; confidence erosion trỏ App. K.
- ✅ `5_Results.tex`: bảng per-model chuyển App. I, thay bằng `table/performance_summary.tex` (Std / gap + CI / HFR / cHFR); sửa câu QA "alignment" theo N2 (77.9%, không lấy span chỗ khác) + qualify cross-task (EM, relative drops); thêm đoạn strict subset (H1) và base vs Instruct (M1); takeaway box RQ1.
- ✅ `6_Analysis.tex`: RQ2 viết đầy đủ (T5 + N2 + box MCQA_0123_6; 70% NLI polarity swap; 22.5% vs 6.6%); RQ3 mitigation (M2); để lại skeleton RQ4 cho Minh. Model factors (RQ3 cũ) dời vào RQ1 theo quyết định của Minh.
- ✅ `2_Related_Work.tex`: khác biệt VALUE/Multi-VALUE; normalization reframe thành mitigation được đo.
- ✅ App. B (M3 funnel + pool stats), F (T4 + category × dialect), I (matrix + QA EM + relative drops + parse-failure), J (H1), L (M1 cả 2 giao thức, `table/base_instruct_candidate.tex`), M (M2, `table/normalizer_full.tex`), N (H3 định tính + giới hạn), E (rubric sửa theo UI platform + agreement), D (multi-span/guideline, thống kê annotation 35 người, fast-path 1536/522/60/282, cờ audit), H (bản dịch + parser + decoding + template), K (bảng verify 18/18 + 2 hình copy vào `Figures/`), C (vai trò lexicon + size 92/106), A (cite thay bảng + bib mới Vietnam-Celeb/ViSpeech/Babel + sửa dấu `hoang2009phuongngu`), Limitations, Ethics (kèm cờ \trinh{} cần xác nhận).
- ⬜ Còn lại: Figure 1 vẽ lại (PDF, việc design); license VSMEC/ViQuAD2.0 (check paper gốc); "content word 20.6/18.3 %" (hỏi Nam); các TODO của Minh (abstract, RQ box, models mới, RQ4, conclusion, vị trí PPL).

| File | Việc |
|---|---|
| `3_Benchmark.tex` | Thống nhất AUTO_REJECT. Thêm bảng schema benchmark và giải thích vì sao PNB là phương ngữ chứ không phải nhóm đối chứng thứ hai. Thêm một câu về số câu mỗi task, cân bằng nhãn, luật >7 token và ≥1 lexicon match. Viết vai trò lexicon (§4). Thiết kế lại Table 1 (ghi rõ trước adjudication, định nghĩa nhãn, agreement, subset strict, tỉ lệ rewrite giữ nguyên câu). Vị trí mục PPL do Minh chốt. |
| `4_Experimental_Setup.tex` (chỉ đoạn metric) | Công thức và mẫu số của HFR, HFR có điều kiện, beneficial flip, QA EM, CI; kết quả confidence erosion hoặc trỏ sang App. K |
| `5_Results.tex` | Chuyển bảng per-model sang App. I; gap có dấu, đơn vị pp; **sửa câu QA "alignment"**, câu này mâu thuẫn với N2; thêm đoạn kiểm tra trên subset strict (H1); thêm phần base vs Instruct (M1) |
| `6_Analysis.tex` RQ2, RQ3 | RQ2 từ T5 + N2, kèm một ví dụ trong box (MCQA_0123_6 hoặc QA_22620). RQ3 từ M2. |
| `2_Related_Work.tex` | Nêu khác biệt với VALUE/Multi-VALUE (rewrite do người bản địa vs quy tắc; tiếng Việt; 6 vùng) |
| `1_Introduction.tex` | Vẽ lại Figure 1: rewrite nhiều span, dùng *nỏ*/*mô* (hứa với 78qm) |
| App. A, B, C, D, E, F, I, J, K, L, M, N | Viết từ số liệu ở §5–6. Với App. L, báo cáo **cả hai** giao thức (candidate scoring và generation) và nói rõ thân bài dùng giao thức nào. |
| App. H | Bản dịch tiếng Anh của prompt, cách parse JSON, tỉ lệ output không parse được, tham số generation |
| `Limitations.tex`, `Ethics.tex` | Rewrite có kiểm soát, không phải văn bản tự nhiên của người dùng; không có nhãn tỉnh; câu về normalization; thông tin Ethics |

## 7. Việc của Minh
1. **Phase 2.1:** chốt danh sách model mới, gồm model open-weight dense và MoE cùng model proprietary hiện hành, kèm checkpoint base cùng family nếu có. Model base phải chấm bằng candidate scoring vì gần như không trả lời đúng format JSON (7B base chỉ đúng format NLI ở 5.7 % số câu), nên QA sẽ không có số cho model base.
2. **RQ4 pilot**, sau đó mở rộng ra mọi model kèm CI.
3. Chốt cấu trúc RQ (3 hay 4 RQ), vị trí mục PPL, model nào làm giám khảo chấm E1/E2 và ai kiểm tra lại.
4. Viết lại abstract, contribution trong intro, conclusion.

## 8. Trước khi nộp (Phase 4)
- Tối đa 8 trang; xoá hết `\TODO`; đặt `\showcommentsfalse`.
- Ẩn danh: dùng option `[review]`, không có link tới repo này. **Repo này đang public.**
- Chuẩn bị supplement ẩn danh; điền Responsible NLP checklist; đối chiếu mọi con số trong paper với file nguồn.
