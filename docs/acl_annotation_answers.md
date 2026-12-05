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

☐ Partner chốt A / B / B-variant.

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
- Số annotator mỗi vùng (từ annotation v6, đã commit): 35 annotator —
  PNB 6, PNN 4, PNT1 4, PNT2 6, PNT3 8, PNT4 7.

☐ Kênh tuyển annotator, cơ chế consent, thù lao/certificate, có IRB hay không:
**không có text nào về việc này trong platform** (đã grep consent/tuyển/thù
lai/certificate) → nhóm phải tự cung cấp; nếu không có IRB thì Ethics phải nói
thẳng cơ chế voluntary + consent khi onboarding (Google OAuth + form profile).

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

**App. G.** Gloss tiếng Anh + chữ đậm cần native-speaker check (☐ partner —
chính là việc của Trinh). Các ví dụ đã được verify khớp dữ liệu finalized
(2026-12-02). Đề xuất thêm SENT_0018 (Standard đã chứa "bây chừ", "trốt") + 1 câu
Limitations.

## 6. Hai việc phát sinh từ Bước 1 cần quyết

1. **Audit 10 %:** bảng `qc_audits` trên platform **0 dòng** (export 2026-12-05).
   Không thể báo cáo "kết quả audit" đã hứa aS43 Q2. Các lựa chọn:
   ☐ (a) chạy lại audit 10 % (240 rewrite, ai chấm?); ☐ (b) phát biểu lại — nói
   rõ QC audit được thiết kế nhưng chưa thực hiện trước thời điểm nộp, hoặc mô tả
   cơ chế QC khác đã dùng (QC classification 4 mức trong `src/lib/qc.ts`?). Lưu ý
   App. D TODO đang hứa "report the outcome of the 10 % audit".
2. **"Content word 20.6 vs 18.3 %" (N2):** không tìm thấy trong artifact lẫn
   rebuttal docx → ☐ hỏi Nam hoặc đọc lại text đã nộp trên OpenReview trước khi
   đưa vào paper.
