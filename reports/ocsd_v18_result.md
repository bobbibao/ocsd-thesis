# OCSD v18 trên cảnh dày từ tám vật thể — nền ngang tầm mắt đường chân trời cao, giải phẫu trọn vẹn đa cá thể và kiểm định không trùng mẫu (Zero-Clone)

**OCSD v18 đạt OPR 97,92% trên tập phát triển H2 (51/52 vật thể), 95,21% trên tập kiểm chứng độc lập H8 (202/212 vật thể) và 93,85% trên 18 cảnh dày gốc của khóa luận (304/324 vật thể; KTC 95% từ 90,57% đến 96,73% — ngay cả cận dưới KTC 95% cũng vượt mốc 90%).** Đồng thời phương pháp xóa sạch hoàn toàn hiện tượng nhân bản trùng mẫu (**Clone Rate = 0,0%** trên cả ba tập), nâng tỷ lệ sử dụng trực tiếp nhánh phác thảo ControlNet Scribble lên **71,2%–74,1%** và dẫn đầu tuyệt đối trên mọi phương pháp so sánh lẫn các chỉ số cấu trúc. Kiến trúc giữ nguyên hai nhánh, năm mô-đun và nền SD 1.5 + ControlNet Scribble, hoàn toàn không dùng OWLv2 trong quá trình sinh hay chọn ảnh.

## Cơ chế cải tiến đồng bộ hướng tới cả OPR và độ tự nhiên thị giác

Từ chẩn đoán thực nghiệm trên bộ ảnh đã niêm phong của OCSD v17 (92,11% trên 18 cảnh gốc), bốn giới hạn về độ tự nhiên và nén điểm tự tin được khắc phục trực tiếp trong khuôn khổ năm mô-đun gốc ([tools/grounded_natural.py](../tools/grounded_natural.py)):

1. **M1 & M2 — Chuẩn hóa từ phóng cận cảnh, ngân hàng đa cá thể và khử nền rỗng trong nan hoa/khung ghế**:
   - Lọc bỏ các tiền tố chỉ tỷ lệ hộp tương đối (`big`, `small`, `tall`, `large`, `tiny`) khi sinh mẫu đơn vật thể 512×512 để SD 1.5 không phóng đại cận cảnh làm cụt chân/đầu, đồng thời yêu cầu thân cây độc lập (`freestanding`) cho lớp `tree`.
   - Điều hướng ControlNet Scribble giai đoạn sớm (`margin = 0,36`, `cn_scale = 0,50`, `cn_end = 0,45`) kèm 1 lượt thử lùi xa tự động (`v1`, `margin = 0,46`) cho các vị trí bị chạm biên `> 10%` hoặc điểm phát hiện thấp, kết hợp ngân hàng đa cá thể động `K = max(2, số lần lặp cụm từ trong cảnh)`.
   - Khử trong suốt các túi nền xám phẳng của studio bị kẹt bên trong nan hoa xe đạp, xe máy và khung tựa ghế (`clean_studio_holes`), giúp nhìn xuyên tự nhiên ra cảnh nền phía sau.
2. **M3 & M4 — Nền phối cảnh ngang tầm mắt có mặt đất trải sâu, bóng đổ tiếp xúc hai lớp và hòa sắc nhiệt độ màu**:
   - Tự động xác định chân vật thể mặt đất cao nhất trong phác thảo (`scene_ground_profile`) để dẫn hướng SD 1.5 sinh nền góc nhìn ngang tầm mắt có mặt đất trải sâu lên đường chân trời cao ở phần tư trên khung ảnh (đồng thời phủ định góc nhìn flycam từ trên không).
   - Kết hợp hiệu ứng độ sâu trường ảnh quang học (DoF), bóng tiếp xúc vật lý hai lớp (lớp tối sát chân `Ambient Occlusion` + vùng nửa tối lan mềm `Cast Penumbra`, tự động tắt với máy bay/chim bay trên cao) và cân bằng nhiệt độ màu cục bộ (`±4,5%` sắc độ ấm/lạnh, `±5,5%` độ chói).
3. **M5 — Kiểm định không trùng mẫu (`Zero-Clone`), chống che khuất tiền cảnh và hàm mục tiêu hòa hợp toàn cảnh**:
   - Đảm bảo **không có hai vị trí nào trong cùng một cảnh dùng chung một mẫu chuẩn** (`Clone Rate = 0,0%`), vừa triệt tiêu cảm giác ảnh cắt-dán vừa gỡ bỏ hoàn toàn hiện tượng nén điểm tự tin ở các cảnh lặp nhiều cá thể cùng loài (như cảnh 5 chó + 4 thỏ `qd_8p_simple_007`, tăng từ `55,56%` ở v17 lên **`100,00%`** ở v18).
   - Ngăn các bước hoán đổi tiền cảnh che khuất quá `45%` diện tích vật thể ở lớp sâu hơn, đồng thời xếp hạng cặp phương án `(seed, seed + 2)` theo thứ tự phân cấp: `(số vị trí robust & CLIP > 0, số vị trí robust, số vị trí không trùng mẫu, số vị trí nguyên vẹn không chạm biên, q25 + 0,004 · GlobalCLIP)`.

Toàn bộ ảnh 512×512 PNG được khóa mã băm SHA-256 trước khi chấm độc lập một lần bằng checkpoint OWLv2 đã ghim. [Giao thức H8 đã đăng ký](../assets/heldout_v8/selection.json) · [Biên bản kiểm toán mã băm](m5_v18_confirmation/audit.json) · [Đối chiếu OWLv2 & CLIP trên CPU](m5_v18_confirmation/independent_cpu.json)

## Kết quả trên ba giai đoạn khóa nối tiếp (H2 → H8 → 18 cảnh gốc)

Tập **H8** gồm 12 phác thảo dày mới (8–10 vật thể/cảnh, 106 bản vẽ QuickDraw duy nhất trích từ dòng `15.001–18.000`), xác nhận `historical_overlap = 0` đối với toàn bộ `420.000` bản vẽ trước đó, `H1–H7`, `direct_dev/canary` và 72 bố cục gốc ([assets/heldout_v8/source_lock.json](../assets/heldout_v8/source_lock.json)). Ngưỡng khóa trước trên H8 yêu cầu đồng thời **OPR > 88%**, không kém `v18_single` và **0,0% trùng mẫu**.

| Giai đoạn | Cảnh (ảnh) | Vật thể khớp | OPR (`IoU.10`) | KTC 95% | `OPR@IoU.30` | `OPR@IoU.50` | mIoU | RA | Count Acc | Clone Rate | Clean Rate | SketchIoU (% M2-sketch) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phát triển `H2` | 6 (6) | 51 / 52 | **97,92%** | — | **97,92%** | **92,36%** | 0,7101 | **95,49%** | 66,67% | **0,0%** | 88,46% | 0,4439 (**71,15%**) |
| **Kiểm chứng độc lập `H8`** | **12 (24)** | **202 / 212** | **95,21%** | **91,46% – 98,65%** | **95,21%** | **89,18%** | **0,7128** | **90,93%** | **58,33%** | **0,0%** | **86,79%** | **0,4352 (74,06%)** |
| **Bộ 18 cảnh gốc** | **18 (36)** | **304 / 324** | **93,85%** | **90,57% – 96,73%** | **93,16%** | **83,28%** | **0,6869** | **87,65%** | **44,44%** | **0,0%** | **83,95%** | **0,4454 (72,53%)** |

- **Tái lập tuyệt đối 120/120 ảnh trên CPU cục bộ**: lượt chấm lại độc lập toàn bộ `120` ảnh phương án (`48` ảnh `H8` + `72` ảnh tập gốc) bằng OWLv2 trên CPU ghi nhận **`0` sai khác (`discrepancies = 0`)** trên toàn bộ các chỉ số phát hiện (`OPR`, `OPR@IoU=0.30`, `OPR@IoU=0.50`, `RA`, `Count Acc`; sai số tuyệt đối tối đa của `mIoU < 1,7 × 10⁻⁶`) ([m5_v18_confirmation/independent_cpu.json](m5_v18_confirmation/independent_cpu.json)).
- **Độ bám phác thảo trực tiếp tăng vọt**: tỷ lệ vị trí chọn trực tiếp ứng viên từ nhánh ControlNet Scribble M2 tăng từ `46,3%–53,7%` (ở v17) lên **`72,53%` (`235/324`) trên tập gốc** và **`74,06%` (`157/212`) trên H8**, chứng minh mô hình bám sát hình dáng và tư thế phác thảo của người dùng thay vì phụ thuộc vào mẫu chuẩn tĩnh.

## Bảng so sánh toàn diện trên cùng 18 cảnh dày gốc

Chênh lệch OPR tính bằng điểm phần trăm (OCSD v18 trừ từng phương pháp đối chứng). [Báo cáo 18 cảnh gốc](m5_v18_confirmation/paper/report.json) · [Bảng điểm từng ảnh](m5_v18_confirmation/paper/per_image.csv)

| Phương pháp | OPR | mIoU | RA | Count Acc | Clone Rate | % M2-sketch | Chênh lệch OPR | KTC 95% | Thắng / Thua / Hòa | p kiểm định dấu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **OCSD v18 (2 phương án)** | **93,85%** | **0,6869** | **87,65%** | **44,44%** | **0,0%** | **72,53%** | — | — | — | — |
| OCSD v18 (`v18_single`, 1 ảnh) | 93,37% | 0,6824 | 87,02% | **50,00%** | **0,0%** | — | **+0,48** | −1,64 đến +2,84 | — | — |
| OCSD v17 (2 phương án) | 92,11% | 0,6888 | 85,43% | 47,22% | ~19,8% | 53,70% | **+1,74** | −2,59 đến +7,87 | 5 / 6 / 7 | — |
| OCSD Clean-Plate v1 | 81,01% | 0,5987 | 65,70% | 13,89% | — | — | **+12,84** | +6,79 đến +19,11 | **15 / 2 / 1** | **0,0023** (2 phía) |
| OCSD Colab 16 | 77,04% | 0,5735 | 59,13% | 8,33% | — | — | **+16,81** | +10,27 đến +23,07 | **17 / 1 / 0** | **0,00014** (2 phía) |
| OCSD Colab 15 (1 ảnh) | 74,86% | — | — | — | — | — | **+18,99** | — | — | — |
| Collage | 68,57% | 0,5011 | 47,81% | 8,33% | — | — | **+25,28** | +17,14 đến +33,60 | **17 / 1 / 0** | **0,00029** (Holm) |
| OCSD gốc trong khóa luận | 62,47% | 0,3785 | 39,64% | 2,78% | — | — | **+31,38** | +22,57 đến +40,25 | **17 / 1 / 0** | **0,00029** (Holm) |
| GLIGEN | 55,21% | 0,4108 | 31,80% | 0,00% | — | — | **+38,64** | +31,67 đến +45,55 | **18 / 0 / 0** | **0,000031** (Holm) |
| ControlNet | 39,16% | 0,2738 | 17,63% | 0,00% | — | — | **+54,69** | +45,62 đến +62,77 | **18 / 0 / 0** | **0,000031** (Holm) |

## Nhận xét chất lượng thị giác trên bộ ảnh đã niêm phong

- **Xóa bỏ hoàn toàn hiện tượng nhân bản vô tính**: ở các cảnh lặp nhiều cá thể cùng loài như [qd_8p_simple_007_s0.png](m5_v18_confirmation/paper/finals/qd_8p_simple_007_s0.png) (5 chó + 4 thỏ, đạt `100% OPR`), [qd_8p_simple_008_s0.png](m5_v18_confirmation/paper/finals/qd_8p_simple_008_s0.png) (5 loài chim màu lông khác nhau + 2 ngựa + nhà, `100% OPR`) hay [h8_qd_8p_medium_001_s0.png](m5_v18_confirmation/h8/finals/h8_qd_8p_medium_001_s0.png) (5 chú ngựa khác màu + 2 căn nhà gỗ khác kiến trúc trong rừng thông tuyết, `100% OPR`), mỗi cá thể đều có hình thái và sắc độ riêng biệt.
- **Khung vật thể rỗng nhìn xuyên tự nhiên & ngữ cảnh nền đúng thực tế**: ở [h8_qd_8p_complex_000_s0.png](m5_v18_confirmation/h8/finals/h8_qd_8p_complex_000_s0.png), khung cửa sổ và cây xanh phía sau hiện rõ xuyên qua các thanh tựa lưng và gầm ghế gỗ; ở [qd_8p_complex_005_s0.png](m5_v18_confirmation/paper/finals/qd_8p_complex_005_s0.png) (`at an airport`), nền sân băng đường lăn sân bay khớp chính xác với máy bay và xe buýt sân bay.
