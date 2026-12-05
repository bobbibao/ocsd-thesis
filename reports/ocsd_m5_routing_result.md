# Giữ vật thể trong cảnh dày của OCSD trên tập phát triển H2

**Trên 12 ảnh phát triển H2 có từ tám vật thể, OCSD đạt OPR cao nhất 78,82% khi thử bốn vị trí rồi vẽ lại những vùng còn thiếu.** OWLv2 ghép được 82/104 lượt vật thể, tăng sáu lượt và giữ toàn bộ 76 lượt đã ghép ở ảnh đầu vào. OPR tăng 5,56 điểm phần trăm từ mốc 73,26%, còn thiếu 1,18 điểm để đạt 80%. Thử căn chỉnh hình dạng sau đó giữ nguyên kết quả. [Điểm sau vẽ lại](m5_routing_dev/redraw/four/result.json) · [Điểm sau căn chỉnh](m5_routing_dev/refit/result.json)

## OCSD chọn vùng nào để sửa?

Thay đổi nằm trong M5, dùng lại ứng viên vật thể do M2 sinh. OCSD giữ hai nhánh, năm mô-đun và nền SD1.5 + ControlNet. Với mỗi vị trí đủ điều kiện, CLIP so sánh ảnh cắt quanh khung phác thảo với tên lớp đích và với các tên lớp cạnh tranh, kể cả nền. Vùng có chênh lệch cosine nhỏ được ưu tiên. Các vị trí từng được M5 đánh dấu thiếu ở lần kiểm tra ban đầu bị loại khỏi danh sách này. Thứ tự được cố định trước khi ghép ứng viên. [Giao thức xếp hạng](m5_routing_dev/protocol.json) · [Thứ tự trên từng ảnh](m5_routing_dev/ranks34/choices.json)

Mỗi vị trí nhận một lần thử. M5 ghép ứng viên vào vùng cho phép, bảo vệ các vùng khác đã được Grounding DINO xác nhận. M5 chấp nhận ảnh nếu có điểm ảnh thay đổi, chênh lệch CLIP tại đích tăng và Grounding DINO vẫn ghép được mọi vị trí đã xác nhận ở ảnh trước. OWLv2 chỉ chấm sau khi các quyết định và ảnh đầu ra đã được khóa. So sánh ảnh và văn bản theo từng vùng vận dụng nguyên lý của CLIP. InstanceDiffusion cung cấp cơ sở cho việc gắn điều kiện vị trí và ngữ nghĩa với từng cá thể. Các mức tăng dưới đây được đo riêng trên OCSD. [Quy tắc nhận ảnh](m5_routing_dev/clip_accept_protocol.json) · [Radford và cộng sự, ICML 2021](https://proceedings.mlr.press/v139/radford21a.html) · [Wang và cộng sự, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_InstanceDiffusion_Instance-level_Control_for_Image_Generation_CVPR_2024_paper.html)

## Kết quả ghép cặp

Mỗi phác thảo có hai seed, tổng cộng 12 ảnh và 104 lượt vật thể. OWLv2 chạy trên toàn ảnh với ngưỡng phát hiện 0,30. Phép ghép Hungarian theo lớp dùng ngưỡng IoU 0,10. OPR lấy trung bình hai seed trong từng cảnh rồi lấy trung bình sáu cảnh. Cột số lượt ghép được cho biết số đếm gộp, nên phép chia cột này cho 104 có thể khác OPR. [Giao thức đo](m5_routing_dev/repair_protocol.json)

| Phương án | Mốc đối chiếu | Số lượt ghép được | OPR | Δ OPR và KTC 95% (điểm phần trăm) |
|---|---|---:|---:|---:|
| [Ảnh đầu vào](m5_routing_dev/repair_result.json) | — | 76/104 | 73,26% | — |
| [Hai vị trí, chấp nhận theo điểm Grounding DINO](m5_routing_dev/repair_result.json) | Ảnh đầu vào | 77/104 | 74,19% | +0,93 [0,00, +2,78] |
| [Hai vị trí, luôn ghép](m5_routing_dev/repair_result.json) | Ảnh đầu vào | 78/104 | 74,88% | +1,62 [−3,24, +6,48] |
| [Hai vị trí, chấp nhận theo CLIP](m5_routing_dev/clip_accept_result.json) | Ảnh đầu vào | 80/104 | 76,97% | +3,70 [+0,93, +7,41] |
| [Bốn vị trí, chấp nhận theo CLIP](m5_routing_dev/ranks34/result.json) | Hai vị trí, CLIP | 81/104 | 77,89% | +0,93 [0,00, +2,78] |
| [Hai vị trí + vẽ lại](m5_routing_dev/redraw/result.json) | Hai vị trí, CLIP | 81/104 | 77,89% | +0,93 [0,00, +2,78] |
| [Bốn vị trí + vẽ lại](m5_routing_dev/redraw/four/result.json) | Bốn vị trí, CLIP | 82/104 | 78,82% | +0,93 [0,00, +2,78] |
| [Bốn vị trí + vẽ lại + căn chỉnh](m5_routing_dev/refit/result.json) | Bốn vị trí + vẽ lại | 82/104 | 78,82% | 0,00 [0,00, 0,00] |

Khoảng tin cậy dùng 10.000 lần bootstrap ghép cặp theo **cảnh**, giữ hai seed của cùng cảnh trong một cụm. So với ảnh đầu vào, phương án bốn vị trí tăng 4,63 điểm, KTC 95% [+0,93, +8,33]. Ở cùng ngân sách hai vị trí, quy tắc yêu cầu điểm kiểm tra Grounding DINO toàn ảnh tăng đạt 74,19%. Chấp nhận mọi ảnh đề xuất đạt 74,88%, thêm năm lượt phát hiện và mất ba lượt. [Các quy tắc đối chứng](m5_routing_dev/repair_result.json) · [Kiểm chứng OWLv2 độc lập trên CPU cho bước hai vị trí](m5_routing_dev/independent_cpu.json)

## Điểm tăng ở đâu?

M5 chấp nhận 13/24 lần thử ở hạng 1–2 và 11/24 ở hạng 3–4. Ở hạng 1–2, OWLv2 ghép thêm bốn lượt vật thể và giữ toàn bộ các lượt đã ghép. Ba lượt tăng thuộc các vị trí được M5 sửa. Lượt thứ tư nằm ngoài hai vị trí được chọn. Ở hạng 3–4, M5 thử thêm 24 lượt trên 20 vị trí vật thể khác nhau giữa các phác thảo, dùng lại bảy ảnh ứng viên. OWLv2 ghép thêm đúng một xe tải tại vị trí 1, cảnh `medium_001`, seed 0, và giữ toàn bộ các lượt trước. Năm trong sáu cảnh có cùng OPR ở ngân sách hai và bốn vị trí. [Quyết định hạng 1–2](m5_routing_dev/clip_accept_decisions.json) · [Quyết định hạng 3–4](m5_routing_dev/ranks34/decisions.json) · [Vị trí thêm hoặc mất theo seed](m5_routing_dev/ranks34/result.json)

![Hai cặp ảnh cắt trước và sau khi M5 sửa hai vị trí. Hàng trên là vùng mèo có thay đổi. Hàng dưới là vùng xe đạp có điểm ảnh giống hệt.](m5_routing_dev/h2_routed_crops.png)

Hai hàng lấy từ cùng phác thảo `simple_000`, với chỉ số vị trí bắt đầu từ 0. **Hàng trên, seed 0.** M5 sửa mèo ở vị trí 6 và ghế ở vị trí 3. Trong khung mèo có 1.615 điểm ảnh thay đổi. OWLv2 ghép được mèo sau sửa. **Hàng dưới, seed 1.** M5 sửa hai xe đạp ở vị trí 7 và 1. OWLv2 ghép thêm xe đạp ở vị trí 5 mặc dù số điểm ảnh thay đổi trong khung này bằng 0. Vì OWLv2 phát hiện trên toàn cảnh rồi ghép các vật thể cùng lớp, kết quả trên đủ để ghi nhận một thay đổi trong phép đo. Chưa xác định thay đổi xuất phát từ đầu ra bộ phát hiện hay bước ghép một-một. [Khung chuẩn và lớp vật thể](../assets/heldout_v2/quickdraw/h2_qd_8p_simple_000/scene.json) · [Ảnh nguồn và ảnh sau sửa](m5_routing_dev/clip_accept_states) · [ID ghép được](m5_routing_dev/clip_accept_result.json)

## Vẽ lại các vị trí còn thiếu

Sau bước xếp hạng, M5 dùng Grounding DINO để tìm lại các vị trí còn thiếu, rồi sinh ứng viên M2 mới cho chúng. Cả phương án hai vị trí lẫn phương án bốn vị trí đều có bảy lượt cần thử, dùng bốn lần sinh ứng viên khác nhau và chấp nhận một lượt. Trên ảnh `complex_001`, seed 1, OWLv2 ghép thêm mèo ở vị trí 1. Cả hai phương án giữ toàn bộ lượt ghép trước đó. OPR lần lượt đạt **77,89% (81/104)** và **78,82% (82/104)**. Với mỗi phương án, phần tăng riêng của bước vẽ lại là **0,93 điểm**, KTC 95% theo cảnh [0,00, +2,78]. [Vẽ lại sau hai vị trí](m5_routing_dev/redraw/result.json) · [Vẽ lại sau bốn vị trí](m5_routing_dev/redraw/four/result.json)

## Căn chỉnh hình dạng

M5 cắt sát mặt nạ SAM của hai ứng viên sẵn có, co giãn đồng tỉ lệ và đặt giữa khung vật thể yêu cầu. Trên sáu vị trí Grounding DINO vẫn còn thiếu, 12 đề xuất tạo ra ba lần ghép ảnh được chấp nhận và không phát sinh lần khử nhiễu mới. OWLv2 ghi nhận cùng danh sách vật thể ghép được trên cả 12 ảnh trước và sau căn chỉnh. Do đó chưa có bằng chứng rằng bước này cải thiện OPR trên H2. [Cách căn chỉnh](m5_routing_dev/refit/protocol.json) · [Quyết định theo từng ảnh](m5_routing_dev/refit/decisions.json) · [Kết quả và số lượt thử](m5_routing_dev/refit/result.json)

Khi chấm lại bằng OWLv2 trên CPU, danh sách ID vật thể khớp ở cả **96/96** tổ hợp ảnh và phương án. Để tái lập trên Colab, mở notebook 13 rồi chọn **Runtime → Run all**. Tệp JSON tải về chứa ID vật thể của từng ảnh và mọi sai lệch so với kết quả đã lưu. [Kết quả kiểm chứng độc lập](m5_routing_dev/verified_full_cpu.json) · [Notebook 13](../notebooks/13_verify_m5_routing_h2.ipynb)

## Phạm vi kết luận

Trên cùng sáu phác thảo H2 và hai seed, OCSD trước các lượt sửa có chọn lọc đạt 69,33% với 72/104 lượt khớp. Bản bốn vùng kèm sinh lại mẫu đạt 78,82% với 82/104, thêm 10 lượt và giữ toàn bộ các lượt khớp trước đó. OPR lấy trung bình hai seed trong từng cảnh rồi lấy trung bình sáu cảnh. Khoảng bootstrap 95% theo sáu cảnh cho OPR cuối là 68,06–90,63%. H2 đã được dùng nhiều lần để phát triển phương pháp. [Điểm ban đầu](m2_h2_replay/independent_verification.json) · [Điểm sau cải tiến](m5_routing_dev/redraw/four/result.json)

Đã khóa quy tắc bốn vùng kèm sinh lại mẫu trước khi sinh bất kỳ ảnh H4 nào. Kiểm tra triển khai riêng bước vẽ lại trên 12 ảnh H2, dùng các mẫu M2 đã lưu và Grounding DINO thật, tái tạo đúng từng pixel ảnh đầu ra và cả bảy quyết định sửa. [Cấu hình đã khóa](../assets/heldout_v4/selection.json) · [Đối chiếu từng ảnh](m5_routing_dev/redraw/four/production_replay.json)

Notebook 14 chạy H4 trên sáu phác thảo mới với seed 0 và 1. Khi OPR vượt 80% và cao hơn đối chứng sửa các vị trí thiếu trên cùng H4, notebook tự chạy tiếp 18 cảnh gốc. Bảng đối chiếu gốc ghi OCSD 62,47%, Collage 68,57%, GLIGEN 55,21% và ControlNet 39,16%. Chỉ kết quả trên 18 cảnh gốc với cùng bộ chấm mới xác định được thứ hạng của phiên bản mới. [Notebook 14](../notebooks/14_ocsd_routed_h4_paper.ipynb) · [Bảng đối chứng gốc](../assets/dense_sd15_v1/reference.csv)
