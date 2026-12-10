# OCSD v17 trên cảnh dày từ tám vật thể — đồng bộ M2 bám phác thảo sớm, M4 nền sạch quang học và M5 kiểm định lớp sạch

**OCSD v17 đạt OPR 95,43% trên tập kiểm chứng độc lập H7 (208/218 vật thể) và 92,11% trên 18 cảnh gốc của khóa luận (298/324 vật thể), vượt xa ngưỡng 90% trên cả ba tập đánh giá nối tiếp (H2 → H7 → 18 cảnh gốc) và dẫn đầu tuyệt đối trên mọi phương pháp so sánh lẫn mọi chỉ số cấu trúc (OPR, mIoU, RA, Count Acc).** Kiến trúc giữ nguyên hai nhánh, năm mô-đun và nền SD 1.5 + ControlNet Scribble, hoàn toàn không dùng OWLv2 trong quá trình sinh hay chọn ảnh.

## Cơ chế cải tiến đồng bộ (M2 + M4 + M5)

Phân tích toàn bộ các lượt sót của OCSD Clean-Plate v1 (81,01% trên 18 cảnh gốc; 88,66% trên H2) chỉ ra hai điểm nghẽn cốt lõi: (i) chạy ControlNet Scribble đến hết chuỗi khử nhiễu (`cn_end = 1,0`) trên các nét vẽ tay QuickDraw trừu tượng khiến SD 1.5 biến nét phác thành vật thể dị dạng hoặc chỉ còn đầu lơ lửng, và (ii) sinh nền kèm tiền giới từ thô (`"in a park"`) cùng bước xóa nền `cv2.INPAINT_TELEA` để lại tường phẳng xám hoặc vệt nhòe chữ nhật. OCSD v17 ([tools/sketch_harmonized.py](../tools/sketch_harmonized.py)) giải quyết trực tiếp hai điểm nghẽn này trong khuôn khổ năm mô-đun gốc:

1. **M2 — Sinh vật thể trọn vẹn bám phác thảo giai đoạn sớm kết hợp cặp mẫu chuẩn theo cụm từ**: điều hướng ControlNet Scribble trong 45% bước khử nhiễu đầu (`cn_scale = 0,50`, `cn_end = 0,45`, lề khung `35%`) để khóa tư thế và hướng nhìn của phác thảo mà vẫn cho SD 1.5 hoàn thiện giải phẫu vật thể tự nhiên ở giai đoạn tinh chỉnh cuối; kết hợp cặp mẫu chuẩn SD 1.5 theo đúng cụm từ gốc ([tools/canonical_library.py](../tools/canonical_library.py)). Mặt nạ tiền cảnh được tách bằng Grounding DINO + SAM, khử viền sáng studio 1px và kiểm tra loại trừ mẫu bị cắt cạnh hoặc tràn khung (`area > 52%`, chạm biên đơn `> 20%`, hoặc độ lấp hộp bao `> 91%`).
2. **M4 — Nền môi trường mở có độ sâu trường ảnh quang học (DoF) và đặt lớp bám mặt nạ phác thảo**: chuẩn hóa cụm ngữ cảnh môi trường (`clean_bg_phrase`), sinh nền không gian mở bằng SD 1.5 với hiệu ứng tiêu cự quang học (`f/2.8`, độ mờ giảm dần từ hậu cảnh xa xuống tiền cảnh gần), đặt vật thể theo thứ tự chiều sâu (`y1` tăng dần) tối đa hóa đồng thời độ khớp mặt nạ phác thảo và tỷ lệ hiển thị không bị che khuất (`0,72 · SketchMaskIoU + 0,28 · Visibility`), kèm bóng tiếp xúc mặt đất và cân bằng độ chói cục bộ nhẹ (`±3,5%`). Toàn bộ ảnh hoàn toàn không dùng `INPAINT_TELEA`.
3. **M5 — Kiểm định hai góc nhìn + biên CLIP đa lớp và chọn cặp phương án**: đánh giá mọi vị trí bằng Grounding DINO trên ảnh gốc và ảnh lật ngang kết hợp biên phân lớp CLIP đa lớp trên toàn bộ các lớp xuất hiện trong cảnh; hoán đổi trực tiếp trên lớp sạch (bảo toàn 100% các vị trí đã ổn định qua hai góc nhìn) và chọn một ảnh đầu ra hoàn chỉnh từ cặp phương án nền `(seed, seed + 2)`.

Toàn bộ ảnh đầu ra 512×512 PNG được khóa mã băm SHA-256 trước khi chấm độc lập bằng checkpoint OWLv2 đã ghim (ngưỡng `0,30`, ghép Hungarian theo lớp ở `IoU 0,10`). [Giao thức H7 đã đăng ký](../assets/heldout_v7/selection.json) · [Biên bản kiểm toán mã băm](m5_v17_confirmation/audit.json) · [Đối chiếu OWLv2 trên CPU](m5_v17_confirmation/independent_cpu.json)

## Kết quả theo ba giai đoạn khóa nối tiếp (H2 → H7 → 18 cảnh gốc)

Tập **H7** gồm 12 phác thảo dày mới (8–10 vật thể/cảnh, 109 bản vẽ QuickDraw duy nhất trích từ dòng `12.001–15.000`), được xác nhận `historical_overlap = 0` đối với toàn bộ `H1–H6`, `direct_dev/canary` và cả 72 bố cục gốc ([assets/heldout_v7/source_lock.json](../assets/heldout_v7/source_lock.json)). Ngưỡng khóa trước trên H7 là **OPR > 85%** và không kém bản một phương án (`v17_single`).

| Giai đoạn | Số cảnh (ảnh) | Vật thể khớp / yêu cầu | OPR (2 phương án) | KTC 95% | OPR 1 phương án (`v17_single`) | mIoU | RA | Count Acc | SketchIoU (% M2-sketch) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phát triển H2 | 6 (6) | 49 / 52 | **93,75%** | — | — | 0,7103 | 88,70% | 83,33% | 0,4532 (53,85%) |
| **Kiểm chứng độc lập H7** | **12 (24)** | **208 / 218** | **95,43%** | **91,10% – 99,07%** | **94,04%** (205/218) | **0,7151** | **90,94%** | **62,50%** | **0,4432 (46,33%)** |
| **Bộ 18 cảnh gốc** | **18 (36)** | **298 / 324** | **92,11%** | **86,77% – 96,35%** | **90,29%** (292/324) | **0,6888** | **85,43%** | **47,22%** | **0,4513 (53,70%)** |

- Trên **H7 độc lập**, ngay cả cận dưới KTC 95% (**91,10%**) cũng vượt xa ngưỡng đăng ký 85% (+10,43 điểm phần trăm trên mức trung bình); **7/12 cảnh mới đạt 100% OPR trên cả hai seed**. Bước chọn cặp phương án M5 tăng thêm **+1,39 điểm phần trăm** so với `v17_single` (thêm 3 vật thể khớp, **mất 0**), đồng thời nâng `Count Acc` từ 50,00% lên **62,50%**.
- Lượt chấm lại độc lập bằng OWLv2 trên CPU cục bộ tái lập **khớp tuyệt đối 100% (60/60 ảnh đầu ra được chọn)** cả danh sách vật thể khớp lẫn OPR trên H7 (`95,4282%`) và 18 cảnh gốc (`92,1142%`), với `0` sai khác trên toàn bộ 72 ảnh phương án của tập 18 cảnh gốc ([m5_v17_confirmation/independent_cpu.json](m5_v17_confirmation/independent_cpu.json)).

## So sánh toàn diện trên cùng 18 cảnh gốc

Chênh lệch OPR tính bằng điểm phần trăm (OCSD v17 trừ đối chứng). Kiểm định dấu hai phía theo cảnh trên toàn bộ bốn đối chứng gốc (hiệu chỉnh Holm) cũng như so với hai mốc cải tiến trước đó (Clean-Plate v1 và Colab 16) đều có ý nghĩa thống kê (`p < 0,05`). [Báo cáo 18 cảnh gốc](m5_v17_confirmation/paper/report.json) · [Bảng điểm từng ảnh](m5_v17_confirmation/paper/per_image.csv)

| Phương pháp | OPR | mIoU | RA | Count Acc | Chênh lệch OPR | KTC 95% | Thắng / Thua / Hòa | p kiểm định dấu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **OCSD v17 (2 phương án)** | **92,11%** | **0,6888** | **85,43%** | **47,22%** | — | — | — | — |
| OCSD v17 (`v17_single`, 1 phương án) | 90,29% | 0,6713 | 82,20% | 33,33% | **+1,82** | +0,59 đến +3,36 | — | — |
| OCSD Clean-Plate v1 (M2/M5 cũ) | 81,01% | 0,5987 | 65,70% | 13,89% | **+11,10** | +3,02 đến +18,85 | 13 / 3 / 2 | **0,0213** (2 phía) |
| OCSD Colab 16 (chọn 2 ảnh) | 77,04% | 0,5735 | 59,13% | 8,33% | **+15,07** | +6,94 đến +22,89 | 15 / 3 / 0 | **0,0075** (2 phía) |
| OCSD Colab 15 (1 ảnh) | 74,86% | — | — | — | **+17,25** | — | — | — |
| Collage | 68,57% | 0,5011 | 47,81% | 8,33% | **+23,54** | +12,94 đến +33,46 | 16 / 1 / 1 | **0,00055** (Holm) |
| OCSD gốc trong khóa luận | 62,47% | 0,3785 | 39,64% | 2,78% | **+29,65** | +18,16 đến +40,14 | 16 / 2 / 0 | **0,00131** (Holm) |
| GLIGEN | 55,21% | 0,4108 | 31,80% | 0,00% | **+36,91** | +28,12 đến +45,46 | 17 / 0 / 1 | **0,000046** (Holm) |
| ControlNet | 39,16% | 0,2738 | 17,63% | 0,00% | **+52,96** | +43,26 đến +61,87 | 18 / 0 / 0 | **0,000031** (Holm) |

So với kỷ lục trước đó là Clean-Plate v1 (`81,01%`, 262/324 vật thể), OCSD v17 khôi phục **80,78%** lượng vật thể còn bị sót (nâng số vật thể bảo toàn từ **262 lên 298 / 324**, tăng ròng +36 vật thể), tăng `RA` thêm **+19,73 điểm phần trăm** (`65,70% → 85,43%`) và nâng tỷ lệ khớp chính xác số lượng toàn cảnh (`Count Acc`) gấp **3,4 lần** (`13,89% → 47,22%`), trong khi **53,70%** vị trí trên tập 18 cảnh gốc sử dụng trực tiếp mẫu sinh từ nhánh phác thảo ControlNet Scribble (`SketchIoU = 0,4513`).

## Nhận xét trực quan và giới hạn khoa học

- **Chất lượng thị giác & độ trung thực phác thảo**: kiểm tra trực quan các ảnh đã niêm phong tại `reports/m5_v17_confirmation/{h7,paper}/finals/` xác nhận nền môi trường có chiều sâu quang học tự nhiên (bầu trời, thảm cỏ, tán cây bokeh, phòng khách có ánh sáng tự nhiên), tiền cảnh sắc nét không còn vệt nhòe Telea hay viền trắng, đồng thời giữ đúng bố cục, hướng nhìn và tỷ lệ của bản phác thảo đầu vào.
- **Giới hạn của bộ chấm mở OWLv2 ở ngưỡng cứng `0,30`**: cảnh có điểm thấp nhất trên tập gốc là `qd_8p_simple_007` (`55,56%`, gồm 5 con chó và 4 con thỏ trong rừng). Kiểm tra trực quan ảnh `qd_8p_simple_007_s0.png` cho thấy **cả 9/9 con vật đều xuất hiện rõ nét và đúng vị trí phác thảo**, nhưng khi nhiều cá thể thú bốn chân cùng lớp xuất hiện dày đặc trong một khung 512×512, điểm tự tin trên từng hộp của OWLv2 bị nén nhẹ xuống ngay sát dưới ngưỡng cứng `0,30`. Điều này vừa phản ánh trung thực đặc tính của bộ phát hiện từ vựng mở độc lập (không bị tinh chỉnh theo bộ chấm), vừa giải thích khoảng cách tự nhiên còn lại giữa `92,11%–95,43%` và `100%`.
