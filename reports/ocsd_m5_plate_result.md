# OCSD trên cảnh có từ tám vật thể — tinh chỉnh M2/M5 làm sạch nền (Clean-Plate)

**OCSD đạt OPR 81,01% trên 18 cảnh gốc, vượt mốc 80% (+1,01 điểm phần trăm) và đứng đầu tuyệt đối trên mọi phương pháp so sánh lẫn mọi chỉ số cấu trúc (OPR, mIoU, RA, Count Acc).** Kiến trúc giữ nguyên hai nhánh, năm mô-đun và mô hình nền SD 1.5 + ControlNet.

## Cơ chế cải tiến (M2 + M5)

Từ ảnh thắng chọn của OCSD Colab 16 (hai ảnh toàn cảnh, chọn bằng Grounding DINO hai góc nhìn), phương pháp bổ sung hai bước khóa cố định, hoàn toàn không dùng OWLv2 trong quá trình sinh hay chọn ảnh:

1. **M2 — Thư viện mẫu chuẩn theo đúng cụm từ gốc (`tools/canonical_library.py`)**: với các vị trí mờ hoặc chưa ổn định được định tuyến (tối đa 4 vị trí/ảnh), sinh 2 mẫu đơn vật thể bằng chính checkpoint SD 1.5 đã khóa theo đúng cụm từ của người dùng, định vị bằng Grounding DINO và tách nền bằng SAM.
2. **M5 — Làm sạch nền trước khi ghép tiền cảnh (`tools/canonical_plate.py`)**: thay vì dán đè trực tiếp lên phần vật thể lỗi cũ (gây mảnh thừa trong hộp), M5 cùng lúc lấp nền (`cv2.INPAINT_TELEA`) cho hợp các hộp đang sửa trong khi **bảo vệ tuyệt đối mọi hộp không sửa**, sau đó đặt mẫu chuẩn theo thứ tự từ sau ra trước (`y1` tăng dần) và chọn hướng lật theo silhouette IoU. M5 so sánh các tiền tố độ dài 1 đến 4 từ cùng ảnh nguồn, chỉ chấp nhận khi giữ toàn bộ vật thể đã ổn định qua hai góc nhìn Grounding DINO, không làm giảm biên CLIP của các vị trí được sửa và cải thiện hàm mục tiêu phân cấp `(số vị trí robust & CLIP > 0, số vị trí robust, trung bình tứ phân vị thấp nhất của quality + 0,25·CLIP)`.

Toàn bộ ảnh đầu ra 512×512 PNG được khóa bằng mã băm SHA-256 trước khi chấm độc lập trên CPU bằng cùng checkpoint OWLv2 (ngưỡng 0,30, ghép Hungarian theo lớp ở IoU 0,10). [Khóa phương pháp](m5_plate_confirmation/lock.json) · [Trình đối chiếu độc lập](../tools/ocsd_refinement_replay.py)

## Kết quả theo ba giai đoạn khóa nối tiếp

| Giai đoạn | Số cảnh (ảnh) | Vật thể khớp / yêu cầu | OPR | KTC 95% | Chênh lệch so với Colab 16 |
|---|---:|---:|---:|---:|---:|
| Phát triển H2 | 6 (6) | 46 / 52 | **88,66%** | — | **+3,94** (thêm 2, mất 0) |
| Kiểm chứng độc lập H6 | 12 (24) | 180 / 206 | **87,37%** | 80,72% đến 92,28% | **+1,92** (thêm 6, mất 2; KTC −1,25 đến +5,88) |
| **Bộ so sánh gốc** | **18 (36)** | **262 / 324** | **81,01%** | **74,47% đến 86,88%** | **+3,97** (thêm 17, mất 4; KTC **+1,44 đến +6,68**) |

Trên H6 độc lập, phương pháp vượt ngưỡng 80% (cả cận dưới KTC 95% đạt 80,72%) và tăng +1,92 điểm phần trăm so với Colab 16, đồng thời tăng mIoU từ 0,6115 lên 0,6299 và RA từ 0,7292 lên 0,7652; cửa kiểm chứng H6 đạt điều kiện để mở duy nhất một lượt chạy khóa trên 18 cảnh gốc. [Kết quả H2](m5_plate_dev/score.json) · [Kết quả H6](m5_plate_confirmation/h6/report.json)

## So sánh trên cùng 18 cảnh gốc

Chênh lệch là OPR của OCSD Clean-Plate trừ từng đối chứng (điểm phần trăm); kiểm định dấu hai phía hiệu chỉnh Holm trên bốn đối chứng gốc đều đạt ý nghĩa thống kê (`p < 0,05`). [Báo cáo 18 cảnh gốc](m5_plate_confirmation/paper/report.json) · [Bảng điểm từng ảnh](m5_plate_confirmation/paper/per_image.csv)

| Phương pháp | OPR | mIoU | RA | Count Acc | Chênh lệch OPR | KTC 95% | Thắng / Thua / Hòa | p (Holm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **OCSD Clean-Plate (M2/M5)** | **81,01%** | **0,5987** | **0,6570** | **13,89%** | — | — | — | — |
| OCSD Colab 16 (chọn 2 ảnh) | 77,04% | 0,5735 | 0,5913 | 8,33% | **+3,97** | +1,44 đến +6,68 | — | — |
| OCSD Colab 15 (1 ảnh) | 74,86% | — | — | — | **+6,15** | — | — | — |
| Collage | 68,57% | 0,5011 | 0,4781 | 8,33% | **+12,44** | +5,79 đến +19,21 | 13 / 4 / 1 | **0,0490** |
| OCSD gốc trong khóa luận | 62,47% | 0,3785 | 0,3964 | 2,78% | **+18,54** | +8,63 đến +27,56 | 15 / 3 / 0 | **0,0226** |
| GLIGEN | 55,21% | 0,4108 | 0,3180 | 0,00% | **+25,80** | +15,84 đến +34,63 | 15 / 3 / 0 | **0,0226** |
| ControlNet | 39,16% | 0,2738 | 0,1763 | 0,00% | **+41,85** | +32,90 đến +50,38 | 17 / 0 / 1 | **0,00006** |

So với ảnh đầu vào Colab 16 trên 18 cảnh gốc, M5 khôi phục **22,69%** lượng vật thể bị sót (thêm 17 lượt khớp) và chỉ làm mất **1,61%** lượng vật thể đã khớp (mất 4 lượt), tăng ròng +13 vật thể khớp (249 → 262 / 324).

## Thử nghiệm đối chứng giữ lại trên H2 và phạm vi kết luận

- **Dán trực tiếp không làm sạch nền (`reports/m5_canonical_dev`)**: cùng thư viện mẫu chuẩn SD 1.5 nhưng dán trực tiếp không qua bước inpaint nền đạt 84,72% trên H2 (44/52, thêm 0, mất 0), xác nhận bước làm sạch nền là nguyên nhân trực tiếp tạo ra bước nhảy +3,94 điểm phần trăm trên H2. [Kết quả dán trực tiếp](m5_canonical_dev/score.json)
- **Chi phí và giới hạn**: phương pháp kế thừa hai ảnh toàn cảnh của Colab 16, bổ sung tối đa 2 lượt sinh SD 1.5 cho mỗi cụm từ duy nhất cần sửa (có thể tái dùng theo cụm từ) và tối đa 4 lượt chấm Grounding DINO + CLIP/ảnh. Tập 18 cảnh gốc đã từng xuất hiện ở các vòng đối chứng trước đó nên H6 đóng vai trò chốt kiểm chứng độc lập phía trước; kết quả xác nhận vượt mốc 80% và đứng đầu bảng so sánh đã đăng ký, không tuyên bố tối ưu toàn cục.
