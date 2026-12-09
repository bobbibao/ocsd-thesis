# OCSD trên cảnh có từ tám vật thể — kết quả Colab 16

**OCSD đạt OPR 77,04% trên 18 cảnh gốc, đứng đầu theo điểm trung bình và còn cách mốc 80% là 2,96 điểm phần trăm.** Mô hình giữ hai nhánh, năm mô-đun và nền SD 1.5 + ControlNet. M5 chọn một trong hai ảnh toàn cảnh bằng Grounding DINO trên ảnh gốc và ảnh lật ngang. OWLv2 chấm điểm độc lập sau khi đã khóa lựa chọn. [Giao thức đã đăng ký](../assets/heldout_v6/selection.json)

Trên mỗi cảnh, phép thử cho hai ảnh đầu ra, lần lượt chọn từ các cặp seed (0, 2) và (1, 3). OPR là tỉ lệ vật thể khớp trong từng ảnh, lấy trung bình qua hai ảnh rồi lấy trung bình đều qua các cảnh. Khoảng tin cậy (KTC) 95% dùng bootstrap trên toàn cảnh, giữ nguyên cặp seed và các phép so sánh trong mỗi cảnh. [Mã chấm điểm và so sánh](../ocsd/dense_study.py)

| Tập đánh giá | Số cảnh | Vật thể khớp / yêu cầu | OPR | KTC 95% |
|---|---:|---:|---:|---:|
| H6 độc lập | 12 | 176 / 206 | 85,45% | 79,14% đến 90,72% |
| Bộ so sánh gốc | 18 | 249 / 324 | 77,04% | 70,61% đến 83,09% |

Trên H6, OCSD cao hơn bản một ảnh của Colab 15 là 1,09 điểm phần trăm, KTC 95% từ −0,73 đến +3,01. Điểm quan sát vượt cả hai ngưỡng đã đăng ký, nên notebook chạy tiếp bộ gốc. Lần chấm lại trên CPU bằng cùng checkpoint OWLv2 tái lập danh sách vật thể khớp của toàn bộ 120 ảnh nguồn trên hai tập. [Kết quả H6](m5_rank_confirmation/h6/report.json) · [Đối chiếu CPU](m5_rank_confirmation/independent_cpu.json)

## So sánh trên cùng 18 cảnh gốc

Chênh lệch dưới đây là OPR của OCSD Colab 16 trừ OPR của từng đối chứng, tính bằng điểm phần trăm. [Kết quả theo cảnh và so sánh ghép cặp](m5_rank_confirmation/paper/report.json) · [Điểm gốc của các phương pháp](../assets/dense_sd15_v1/reference.csv)

| Đối chứng | OPR | Chênh lệch | KTC 95% của chênh lệch |
|---|---:|---:|---:|
| OCSD Colab 15, một ảnh | 74,86% | +2,18 | −0,50 đến +4,77 |
| Collage | 68,57% | +8,47 | +1,96 đến +14,88 |
| OCSD gốc trong khóa luận | 62,47% | +14,58 | +5,22 đến +23,07 |
| GLIGEN | 55,21% | +21,84 | +12,80 đến +29,86 |
| ControlNet | 39,16% | +37,89 | +28,59 đến +46,94 |

So với Collage, OCSD thắng 11 cảnh, thua 6 và hòa 1. Kiểm định dấu hai phía sau hiệu chỉnh Holm cho bốn so sánh gốc có p = 0,332. Đối với riêng quyết định chọn ảnh của M5, chọn ngẫu nhiên đồng xác suất từ **cùng hai ảnh đã sinh** có OPR kỳ vọng 75,83%. Quy tắc của M5 tăng 1,21 điểm phần trăm, KTC 95% từ −0,69 đến +3,17. [Điểm từng ảnh](m5_rank_confirmation/paper/per_image.csv) · [So sánh cùng chi phí sinh ảnh](m5_rank_confirmation/paper/report.json)

## Hai thử nghiệm bổ sung trên tập phát triển H2

Trên sáu cảnh H2, mỗi cảnh dùng một cặp ảnh để tạo một đầu ra, phương pháp chọn ảnh của Colab 16 đạt 84,72%. Ghép các nhóm vật thể lân cận đạt 82,64%, giảm 2,08 điểm phần trăm và mất một lượt vật thể khớp. Ghép vùng vật thể theo mặt nạ SAM đạt 84,72%, với cùng danh sách vật thể khớp trên cả sáu cảnh. Cả hai biến thể đều chưa đạt điều kiện cải thiện đã đăng ký trên H2. [Thử ghép nhóm](m5_group_dev/score.json) · [Thử ghép mặt nạ](m5_pairmask_dev/score.json)
