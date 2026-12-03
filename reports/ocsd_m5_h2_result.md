# Kiểm chứng M5 trên H2 cho cảnh có từ tám vật thể

**OPR đạt 69,33% trên sáu phác thảo H2, thấp hơn mục tiêu 80% là 10,67 điểm phần trăm.** H3 từng đạt 80,14% khi phát lại hai phương án trên dữ liệu dùng phát triển quy tắc chọn ảnh. H2 là lần kiểm tra quy tắc ấy sau khi đã chốt. Theo giao thức, thí nghiệm dừng trước 18 cảnh của khóa luận. Điểm OCSD 62,47% trên 18 cảnh gốc vẫn là số đo đã có cho biểu đồ. [Giao thức chạy H2](../tools/donor_holdout.py) · [Phân tích H3](ocsd_h3_donor_dev.md) · [Điểm gốc](../assets/dense_sd15_v1/reference.csv)

| Phương án | OPR trên cùng sáu cảnh H2 |
| --- | ---: |
| Luôn dùng ảnh mẫu chính khi sửa | 66,55% |
| Luôn dùng ảnh mẫu dự phòng khi sửa | 69,33% |
| M5 chọn giữa hai ảnh bằng Grounding DINO | **69,33%** |
| ControlNet trong lần đánh giá H2 lưu trước đây | 46,18% |

Mỗi phương án có hai seed cho mỗi cảnh. OPR lấy trung bình theo seed trong từng cảnh rồi trung bình sáu cảnh. M5 chọn 5 ảnh của phương án dùng mẫu chính và 7 ảnh của phương án dùng mẫu dự phòng. OWLv2 ghép được 72/104 lượt vật thể. Khoảng bootstrap 95% theo cảnh cho OPR là 56,48–82,99%. Trên cùng đầu vào, M5 cao hơn ControlNet 23,15 điểm phần trăm. Chưa có kết quả GLIGEN và Collage SD1.5 trên cùng H2 để xếp hạng cả ba đối thủ của biểu đồ. [Đối chứng H2 lưu trữ](../docs/heldout2_20261104/heldout_by_count_bin.csv) · [Danh mục ảnh H2](../docs/heldout2_20261104/sketch_fidelity.csv)

| Cảnh H2 | M5 qua hai seed | OPR |
| --- | --- | ---: |
| complex_000 | 6/9, 5/9 | 61,11% |
| complex_001 | 5/9, 5/9 | 55,56% |
| medium_000 | 7/8, 8/8 | 93,75% |
| medium_001 | 6/9, 6/9 | 66,67% |
| simple_000 | 8/9, 8/9 | 88,89% |
| simple_001 | 4/8, 4/8 | 50,00% |

## Nguyên nhân bộ chọn đã hết khả năng cải thiện trên các ảnh hiện có

Ở 9/12 cặp ảnh, hai phương án khớp cùng các vị trí. Ở ba cặp còn lại, ảnh của phương án dự phòng khớp thêm một vị trí và giữ được tất cả vị trí đã khớp ở phương án chính. M5 đều chọn đúng ảnh có nhiều vật thể khớp hơn ở ba cặp này. Cả **32 lượt hụt** của M5 đều hụt ở cả hai phương án, trong đó 26 lượt là lỗi lặp tại cùng 13 vị trí qua cả hai seed. Ngay cả khi biết trước đáp án để chọn ảnh tốt nhất, OPR tối đa từ 24 ảnh này vẫn là **69,33%**.

Trong 32 lượt hụt của OWLv2, Grounding DINO đã bỏ qua 18 lượt trong suốt các lần quyết định vùng sửa. Có 14 lượt từng được đưa vào sửa. Trong đó 13 lượt nhận được pixel của ảnh mẫu trong ít nhất một đề nghị sửa được chấp nhận. Cây hụt 10/14 lượt yêu cầu, xe tải 6/12, mèo 6/20, chó 5/8, ghế 2/2, gấu 2/2 và xe đạp 1/12. Hai seed dùng chung ảnh mẫu M2 của mỗi cảnh. Việc lỗi lặp lại gợi ý cần kiểm tra cả mẫu dùng chung và phác thảo.

## Thử nhìn gần từng vật thể trên đúng 12 ảnh

Mình chạy lại OWLv2 với đúng checkpoint và ngưỡng của Colab. Danh sách vị trí khớp trên cả 12 ảnh toàn cảnh trùng với kết quả đã khóa. Tiếp đó, với **tất cả 104 vị trí**, mình dùng cùng quy tắc lấy khung vuông có cạnh bằng 1,5 lần cạnh dài của hộp mục tiêu và cùng danh sách lớp của toàn cảnh. Các hộp OWLv2 dự đoán trên ảnh cắt được chuyển về tọa độ toàn cảnh và ghép một–một với các vật thể cùng lớp. Khung nhìn cục bộ thay đổi đồng thời tỷ lệ hiển thị và lượng bối cảnh. Thí nghiệm này chẩn đoán độ nhạy đối với khung nhìn. OPR chính thức vẫn tính trên ảnh toàn cảnh. [Mã tái lập](h2_diagnostic_probe/zoom.py) · [Kết quả từng vị trí](h2_diagnostic_probe/zoom.json)

| Kết quả khi chấm toàn cảnh | Khớp khi nhìn gần | Hụt khi nhìn gần |
| --- | ---: | ---: |
| Khớp | 67 | 5 |
| Hụt | 10 | 22 |

Trong 10 lượt chỉ khớp khi nhìn gần có 3 xe tải, 2 ghế, 2 gấu, 1 cây, 1 mèo và 1 chó. Trong 22 lượt hụt ở cả hai khung nhìn có 9 cây, 5 mèo, 4 chó, 3 xe tải và 1 xe đạp. Ở cùng cảnh `simple_001`, seed 0, có thể nhìn thấy con gấu, còn vị trí yêu cầu một cây chứa một mảng tán rừng hình chữ nhật. Hai ví dụ này nhận cùng kết quả hụt khi chấm toàn cảnh, nhưng gợi ra hai vấn đề khác nhau. [Ảnh và hai vùng phóng to](h2_diagnostic_probe/hai_vi_tri.jpg)

Mình cũng chạy Grounding DINO trên cùng các khung hình với ngưỡng 0,35 của M5. Trên ảnh toàn cảnh, kết quả khớp từng vị trí tái lập đủ 12 nhật ký. Grounding DINO đánh dấu thiếu 11 vị trí trong ảnh cuối. OWLv2 cũng hụt cả 11. Với 93 vị trí Grounding DINO đã chấp nhận, nếu buộc bộ phát hiện kiểm tra lại khi nhìn gần thì chỉ hai vị trí bị đánh dấu thêm. Một là mèo bị OWLv2 bỏ sót, một là cây OWLv2 đã khớp. Như vậy, kiểm tra hai khung nhìn chỉ phát hiện thêm **1/21** lỗi mà M5 bỏ qua trên ảnh cuối, đồng thời đưa một vật thể đang đạt vào diện có thể bị sửa. Đây là phép phát lại quyết định trên ảnh đã sinh. Chưa có ảnh nào được sửa bằng quy tắc này. [Kết quả Grounding DINO từng vị trí](h2_diagnostic_probe/internal_zoom.json)

## Tiêu chí cho cải tiến kế tiếp

Nếu giữ được cả 72 lượt đang khớp, khôi phục thêm 10 lượt ở các vị trí có trọng số cao nhất cũng chỉ đạt 79,63% trên H2. Cần thêm ít nhất 11 lượt ở các vị trí thuận lợi. Khôi phục 12 lượt bất kỳ trong số 32 lượt hụt sẽ vượt 80%. Đây là yêu cầu về quy mô cải thiện trên chính H2.

Giả thuyết ưu tiên cho **M2** là kiểm tra xem hai ảnh mẫu có thực sự chứa trọn một vật thể trước khi đưa sang M3 và M4. Phép so sánh phù hợp là ghép cặp hai cách sinh mẫu trên cùng phác thảo và cùng số lần gọi SD1.5 + ControlNet. Một phương án giữ cách sinh hiện tại. Phương án còn lại dành mẫu thứ hai cho góc nhìn bao trọn vật thể với khoảng trống quanh biên. Với cùng seed dựng cảnh, theo dõi một vật thể ở ba mốc gồm ảnh mẫu M2, ảnh ghép trước tinh chỉnh M4 và ảnh toàn cảnh cuối cùng. Ba mốc này phân biệt được lỗi sinh mẫu, lỗi mặt nạ và lỗi hòa trộn. Đo lại cả vị trí lấy lại lẫn vị trí từng đúng rồi mất. Cách thiết kế thí nghiệm theo từng vật thể có tiền lệ trong nghiên cứu InstanceDiffusion. Phần tái sử dụng hai lượt sinh M2 là giả thuyết riêng dành cho OCSD. [Bài báo InstanceDiffusion, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_InstanceDiffusion_Instance-level_Control_for_Image_Generation_CVPR_2024_paper.html)

Sau khi dùng H2 để phân tích lỗi, mọi biến thể phát triển từ các quan sát này cần được chốt trước khi đo trên những phác thảo khác. Hai nhánh, năm module, backbone và cách chấm toàn cảnh là các điều kiện của phép so sánh.

Đã kiểm tra mã băm của cả 24 ảnh, lựa chọn từ nhật ký, giao thức, bảng điểm và danh mục phác thảo. Gói nguồn `ocsd_m5_h2_results.zip` có SHA-256 `3844b809c0eb74d8bdf3f7ad2cc7ee6adca4fd3b985de56519af879cc9c4754e`.
