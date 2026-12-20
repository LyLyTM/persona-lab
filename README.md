# persona-lab — Khi nào tin được LLM persona?

Phòng thí nghiệm chính xác cho *When Can We Trust LLM Personas?
Stress-Testing Behavioral Validity Beyond a Single Scenario*
(Choi và cộng sự, arXiv:2612.27857, nộp 17/12/2026). Đọc abstract +
toàn văn HTML Mục 1–6 (Bảng 1–3); chưa đọc phụ lục A–D.

**English summary.** Exact-rational analogue of the paper's frozen
persona-simulator protocol (arXiv:2612.27857): development CTRs are the
paper's Table 3 values, held-out temporal/product scenarios are an
invented narrative-consistent analogue. Exact MAE/MAPE/Spearman,
oracle rescaling, calibration lines, cue-strength and relevance-gating
sweeps, temporal-drift crossovers, exact binomial simulation-noise
floors, exact winner's-curse enumeration, and permutation masking.
Standard library only.

## Phạm vi & phương pháp

- **Neo bài báo**: CTR quan sát/dự đoán 5 persona A–E ở kịch bản phát
  triển Product-01 và dự đoán cross-model lấy nguyên Bảng 3; tổng
  Gemini 87,10% của bài là trọng số impression (trung bình persona
  88,2%). Aggregate Product-03 quan sát 0,288% / mô phỏng đóng băng
  0,054% lấy từ Mục 5.2/Bảng 2.
- **Analogue tự dựng (ghi rõ, không phải dữ liệu bài báo)**: truth +
  dự đoán đóng băng cho temporal held-out, Product-02 (gating theo
  tình trạng làm cha mẹ, dự đoán cha mẹ ~5%, không con ~0) và
  Product-03 (Spearman 0,1 theo cấu trúc), đảo cue (Spearman −0,9 theo
  cấu trúc). Mọi CTR là `Fraction` theo phần trăm; MAE theo điểm phần
  trăm (pp).
- **Lớp sinh**: simulator chỉ-cue-tuổi (độ mạnh cue quét), gating liên
  quan γ, trôi thời gian δ; baseline rule-based (trung bình dev),
  direct prior 0,2%, persistence (CTR dev).
- **Lớp chính xác**: sàn nhiễu mô phỏng `E|K/N−p|` nhị thức hữu tỉ,
  winner's curse liệt kê mọi tổ hợp nhiễu khi chọn cấu hình tốt nhất
  trên dev, 120 hoán vị masking.

## Phát hiện chính (analogue)

- **Bất đối xứng chuyển giao tái lập**: MAE simulator/baseline tốt
  nhất = 0,42 (dev), 0,32 (temporal), **17,6× (Product-02)**,
  **2,66× (Product-03)**; persistence (0,025) vẫn thắng simulator ở
  temporal (0,058) như bài báo. Spearman: dev 0,6, temporal 0,8,
  Product-02 0,975 (thứ tự đúng, thang sai), Product-03 0,1.
- **Phần lớn thất bại sản phẩm là thang đo, không phải thứ tự**: rescale
  toàn cục oracle (điểm gãy hữu tỉ chính xác) đưa MAE Product-02
  2,436 → 0,134 và Product-03 0,234 → 0,069, đều dưới direct prior —
  kể cả Product-03 nơi ρ=0,1. Hệ số hiệu chuẩn truth~a+b·pred sụp
  b=1,01 (dev) → 0,06 (Product-02), a=0,26/b=0,61 (Product-03).
- **Cue là ràng buộc cấu trúc**: đảo cue ρ 0,6 → −0,9, MAE ×4; độ mạnh
  cue tối ưu phụ thuộc kịch bản (dev ~0,5, Product-03 = 0 — cue tuổi
  chỉ giúp nơi thứ tự tuổi thật sự đúng).
- **Gating bão hoà thứ tự, phá hiệu chuẩn**: ρ hằng 0,866 với mọi γ>0
  trong khi MAE tối ưu tại γ=0,5 (0,090) rồi xấu hơn cả không gating
  (0,136) khi γ≥2 (0,141 → 0,183).
- **Paraphrase/caption/model**: hệ số thang diễn đạt lại làm MAE dev
  dao 0,083–0,416 không đơn điệu theo variant; gỡ từ caption (×3)
  cắt MAE Product-03 0,234 → 0,126 nhưng vẫn thua prior 0,088;
  cross-model MAE 87,81 pp (×1058 dev) dù ρ vẫn dương 0,3.
- **Trôi thời gian có điểm giao**: persistence thắng tới δ≈0,4, sau đó
  simulator đóng băng, rồi rule-based thắng khi δ=0,8 — "ổn định theo
  thời gian" chỉ đúng trong cửa sổ trôi nhỏ.
- **Sàn nhiễu mô phỏng**: với p=0,386%, `E|K/N−p|` chính xác = 0,156 pp
  tại N=1000 impression/persona — lớn hơn cả MAE dev 0,083; cần
  N≳4000 mới đo được hiệu chuẩn ở thang bài báo (bài dùng
  N = số impression thật).
- **Winner's curse chính xác**: chọn tốt nhất trong 6 cấu hình bằng
  nhau trên dev báo cáo kỳ vọng 0,0636 trong khi thật 0,08 (−20%);
  cấu hình thật trải 0,08–0,13 thì winner thật kỳ vọng 0,0841 nhưng
  báo cáo 0,0749 — chọn cấu hình trên một kịch bản tự nó đã lạc quan.
- **Aggregate che persona**: 120 hoán vị giữ nguyên CTR tổng có MAE
  trung vị 0,202 (≈ baseline rule 0,206), 57/120 có ρ<0 — khớp tổng
  không chứng minh được cấu trúc quần thể.

## Chạy

```bash
python3 -m unittest discover -s tests   # 24 test
python3 benchmarks/bench_persona.py     # 15 bảng
```

Chỉ thư viện chuẩn Python ≥ 3.10.

## Hạn chế / việc tiếp

Analogue tự dựng cho held-out, không tái lập số liệu Google Ads của
bài; chưa đọc phụ lục (thống kê campaign, prompt nguyên văn, baseline
đầy đủ). Hướng v0.2: trọng số impression từng persona–ngày + MAE
click, chọn cấu hình bằng cross-validation nhiều kịch bản, hiệu chuẩn
lại thang bằng ít dữ liệu sản phẩm mới (ước lượng hệ số rescale từ
k mẫu), gating mềm theo thuộc tính liên quan học được, paraphrase
thật thay hệ số thang.
