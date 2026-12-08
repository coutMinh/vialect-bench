# Bước 2 — đáp án các câu hỏi về quy trình annotation

*Tra từ code platform (`Dialect-Quiz/`, repo ngoài `vialect-bench`) và artifact đã commit.
Mỗi mục ghi: bằng chứng, đáp án, đề xuất câu viết cho paper, và các chỗ cần partner chốt
(đánh dấu ☐). Người viết: coding agent, 2026-12-05.*

## 1. Luật AUTO_REJECT — ĐÃ TRẢ LỜI TỪ CODE

**Bằng chứng:** `src/lib/actions/auto-decision.ts:40-104` (platform).

- AUTO_ACCEPT: cả hai reviewer cùng YES trên **cả 3 tiêu chí**.
- AUTO_REJECT: **cả hai reviewer cùng NO trên một tiêu chí bất kỳ** (semantic /
  dialect / guideline). Feedback gửi lại cho annotator kèm tiêu chí bị từ chối.
- Còn lại (bao gồm một NO + một YES/PARTIAL): **SEND_TO_EXPERT**.

**Đáp án:** hình pipeline (Fig. 2) đang **đúng**; câu rebuttal "any No ⇒ reject" là
**sai**. Sửa §3.2 và App. D theo hình.

**Quan trọng kèm theo — số tiêu chí review là 3, không phải 4:**

- Bảng `reviews` thực tế chỉ có `semantic_preservation`, `dialect_authenticity`,
  `guideline_preservation`. Tiêu chí `label_preservation` bị bỏ bởi migration
  `015_drop_label_preservation.sql`, commit **2026-06-09** — *trước* cửa sổ review
  22/06–09/07/2026. Toàn bộ 652 expert review trong Table 1 dùng 3 tiêu chí.
- Giữ nhãn được bảo đảm ở phía annotator (quy tắc "ĐẢM BẢO nhãn của câu không đổi"
  trong workspace) và được kiểm chứng lại trong phân tích
  (`annotation_metadata/s3_label_preservation_*`: 100 %).
- → Paper (Fig. 2, §3.2, App. D, CLAUDE.md app) đang ghi "4 criteria" phải sửa
  thành 3 tiêu chí + một câu giải thích việc kiểm tra nhãn.

## 2. Guideline có "cấm thay đổi cấu trúc câu"? — CÓ, VÀ KHÔNG MÂU THUẪN VỚI T4

**Bằng chứng:** `src/components/annotation-workspace.tsx:628-634` — hộp "LƯU Ý
QUAN TRỌNG" mà annotator nhìn thấy khi làm:

> - KHÔNG thay đổi cấu trúc câu (giữ nguyên trật tự từ).
> - CHỈ thay đổi: đại từ xưng hô, từ vựng địa phương, từ đệm / trợ từ cuối câu.
> - ĐẢM BẢO nhãn của câu không đổi.

**Đáp án:** guideline thật sự cấm thay đổi cấu trúc (trật tự từ). Kết quả T4
(trung bình 3.0 span/rewrite, 58.5 % rewrite ≥2 span) **không mâu thuẫn**: thay
từ ở nhiều vị trí vẫn giữ trật tự từ. Câu viết đề xuất cho App. D:

> Rewrites may substitute words at multiple positions (on average 3.0 spans,
> App. F), but the guideline required preserving word order and sentence
> structure; annotators were instructed to change only pronouns, regional
> vocabulary, and sentence-final particles, and to keep the label unchanged.

☐ Partner xác nhận lại guideline khi training annotator (bản `/instructions`)
không có quy tắc nào trái với 3 quy tắc trên.

## 3. Table 1 — giữ pool lúc nộp hay cập nhật? — CẦN CHỐT

Số liệu hiện có (từ `t2_rating_distribution.csv`, tính trên annotation finalized):

| Pool | n rating/criterion | Semantic YES | Dialect YES | Guideline YES |
|---|---|---|---|---|
| **A — snapshot lúc nộp** (652 expert + 1.000 automated) | 1.652 | 72.1 % | 58.4 % | 76.2 % |
| B1 — expert, pool đầy đủ | 637 | 95.3 % | 80.4 % | 85.9 % |
| B2 — automated checker, pool đầy đủ | 1.843 | 56.0 % | 45.8 % | 72.1 % |
| **B — combined, pool đầy đủ** | 2.480 | 66.1 % | 54.7 % | 75.6 % |

**Khuyến nghị (agent):** dùng **B** cho Table 1, tách bạch expert / automated
checker thành 2 hàng hoặc 2 cột nhóm, kèm ghi chú: *"58.4 % quoted during review
was the submission-time snapshot (1,652 ratings); the full pool collected through
2026-07 is reported here."* Lý do: bản ACL phải tái tạo được từ repo — snapshot A
không có script sinh lại (chỉ có `data/dataset_metadata.json` snapshot); B có
script + CSV đã commit. Chỉ số 948/2.400 của H1 không đổi (dựa trên join review,
không phụ thuộc pool Table 1).

**Trinh chốt B (2026-12-07).** Paper đã dùng B.

## 4. Ethics — MỘT PHẦN TỪ CODE, PHẦN CÒN LẠI PHẢI TỪ NHÓM

**License nguồn** (tra HF API, 2026-12-05):

| Nguồn | License HF card | Ghi chú |
|---|---|---|
| `uitnlp/ViANLI` (NLI) | MIT | permissive |
| `uitnlp/vimmrc2.0` (MCQA) | **CC-BY-SA-4.0**, gated (auto) | share-alike: rewrites phái sinh nên phát hành kèm attribution + cùng license |
| `tridm/UIT-VSMEC` (ER) | **không ghi** | phải check paper gốc / liên hệ UIT trước khi cam kết redistribute |
| `taidng/UIT-ViQuAD2.0` (QA) | **không ghi** | như trên |

- Lọc vulgar/emoji cho VSMEC: đã có trong `src/select_samples.py`
  (`SENTIMENT_VULGAR_WORDS`, `EMOJI_RE`) — ghi vào Ethics đúng như code.
- Số annotator mỗi vùng — **làm rõ 2026-12-07**: finalized có 35 annotator;
  **34 viết rewrite main-workflow** (PNB 6, PNN 4, PNT1 4, PNT2 6, PNT3 8,
  PNT4 6); annotator PNT4 thứ 7 chỉ đóng góp 10 rewrite qualification
  (`de05e608…`, final_status QUALIFICATION_PEER_REVIEWED). Đã sửa App. D + Ethics.

**Trinh cung cấp 2026-12-07** — `Vialect_Bench_Volunteer_Consent_Agreement.docx`
(bản gốc ở root repo, v1.0 tháng 6/2026, song ngữ Anh–Việt):

- **Kênh tuyển:** tình nguyện viên từ cộng đồng SEAS (Summer in Engineering and
  Applied Sciences).
- **Consent:** thỏa thuận tham gia tình nguyện **ký bằng văn bản trước khi làm**
  (bilingual); tham gia tự nguyện, có thể dừng bất cứ lúc nào; không quan hệ
  lao động.
- **Thù lao:** certificate of contribution + quà tri ân giá trị tượng trưng;
  không trả lương/tài chính khác.
- **IRB:** không có — Ethics viết thẳng "did not undergo formal IRB approval;
  participants were adult volunteers contributing to a research community".

Ethics.tex đã viết đầy đủ theo các mục này (2026-12-07); bỏ cờ \trinh{} consent.
Còn mở: license UIT-VSMEC / UIT-ViQuAD2.0 (check paper gốc hoặc liên hệ UIT).

☐ License phát hành benchmark (chọn gì cho phần không phái sinh từ ViMMRC2.0).

## 5. App. E (rubric) và App. G (gloss) — CẦN PARTNER KIỂM TRA

**App. E.** Reviewer trên platform chỉ thấy 3 câu hỏi với 3 nút
Có / Một phần / Không (`review-workspace.tsx:19-22, 203-205`):

> "Giữ nguyên ý nghĩa?" · "Phương ngữ tự nhiên?" · "Tuân thủ hướng dẫn?"

**Không có rubric chi tiết từng mức hiển thị trên UI.** Hệ quả:

- Định nghĩa Yes/Partial/No trong App. E hiện tại là **mô tả hậu nghiệm** — paper
  nên nói rõ "reviewers answered the three on-screen questions" thay vì trình
  bày như rubric chính thức, trừ khi có tài liệu training khác (☐ partner xác
  nhận).
- Định nghĩa "Guideline compliance = *natural text with no formatting damage*"
  trong App. E **không khớp** guideline thật (mục 2 ở trên: cấu trúc câu, loại
  từ được phép đổi, giữ nhãn) → phải sửa.

**App. G.** Machine-verify xong 2026-12-07: 4 ví dụ cũ khớp **verbatim** dữ liệu
finalized; chữ đậm = đúng span đổi so với Standard (kể cả option MCQA); gloss
kiểm tra lại nghĩa. Đã thêm ví dụ thứ 5 **SENT_0018** (Standard chứa "bây chừ"/
"trất") + câu Limitations tương ứng. Native-speaker đọc lại lần cuối trước khi
nộp vẫn nên làm (☐ Trinh).

## 6. Hai việc phát sinh từ Bước 1 cần quyết

1. **Audit 10 %:** bảng `qc_audits` trên platform **0 dòng** (export 2026-12-05).
   **Trinh chốt 2026-12-07: "trình bày như đã khai"** — giữ nguyên đoạn Quality
   Assurance ở App. D, nguyên văn như bản AAAI đã nộp (mô tả thủ tục, không nêu
   số liệu audit). Cờ \trinh{} đã bỏ. Lưu ý: vì bảng rỗng, paper không cite số
   liệu audit ở bất kỳ đâu.
2. **"Content word 20.6 vs 18.3 %" (N2):** ✅ **Nam đã giải đáp (2026-12-08).**
   Con số này đến từ QA error analysis — `scripts/rebuttal/n2_qa_error_taxonomy.py`,
   bảng T3 (base-rate control), so sánh **biên** của bảng 2×2.
   - **Định nghĩa "content word" trong code** (`anchors_lost`, dòng ~119): một từ
     bên phía câu hỏi Standard bị thay/xóa trong câu hỏi phương ngữ, và thỏa cả
     4 điều kiện — (i) xuất hiện trong đoạn văn (context); (ii) KHÔNG phải
     question word (set WH: gì/chi/nào/mô/đâu/sao/răng/ai/bao/nhiêu); (iii) KHÔNG
     phải stopword (và, của, là, có, không, được, …); (iv) dài ≥ 2 ký tự.
   - So sánh biên "content word bị viết lại": (47+6)/(179+78) = **53/257 = 20.6 %**
     vs (247+21)/(1128+333) = **268/1461 = 18.3 %** → chênh 2.3 pp.
   - **Hypothesis testing (T3c → `t3c_marginal_tests.csv`, đã chạy 2026-12-08):**
     chênh 2.3 pp **không có ý nghĩa thống kê** — two-proportion z: p = 0.39;
     Fisher exact: p = 0.39; cluster bootstrap theo question id (10.000 lần,
     seed 0): p = 0.55; CI 95 % của diff [−5.0, +10.8] pp chứa 0. Lưu ý p naive
     (z/Fisher) đã ở mức không significant nên càng không cần lo hiệu ứng cluster.
   - **Phản chứng (thật sự có ý nghĩa):** question word bị viết lại → 294/1307 =
     22.5 % vs 27/411 = 6.6 % (chênh 15.9 pp), RR = 3.42, CI cluster boot
     [2.34, 5.39], p (cluster boot) = 0.0002; naive z: p = 5e-13 (anti-conservative
     vì các pair cùng question id phụ thuộc nhau — 10 model × 6 phương ngữ).
   - **Cách viết vào paper (đề xuất):** đưa cặp số wh (15.9 pp, significant) làm
     kết quả chính; cặp 20.6 vs 18.3 trình bày như kết quả âm (không significant)
     để loại giả thuyết "mất lexical anchor là nguyên nhân chính".
