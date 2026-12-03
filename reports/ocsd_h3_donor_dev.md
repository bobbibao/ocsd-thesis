# Kiểm chứng OCSD trên sáu cảnh H3 có từ tám vật thể

Ứng viên dùng mẫu M2 thứ hai đạt **79,51% OPR**, tăng **11,83 điểm phần trăm** so với OCSD cũ trên cùng cảnh và seed. Ứng viên còn cách ngưỡng 80% **0,49 điểm phần trăm**. Theo quy tắc đã khóa, thí nghiệm dừng sau H3. Điểm **62,47%** trước đây của OCSD thuộc bộ 18 cảnh của khóa luận. Lượt H3 này dùng một bộ phác thảo khác.

## Kết quả theo cấu hình

| Cấu hình | OPR theo cảnh | Vật thể khớp / yêu cầu | mIoU | Đúng quan hệ | Ảnh đếm đúng theo lớp |
| --- | ---: | ---: | ---: | ---: | ---: |
| OCSD cũ | 67,69% | 70/104 | 0,4314 | 45,67% | 0/12 |
| M4 mới + M5 dùng lại mẫu M2 chính | 78,06% | 82/104 | 0,5860 | 61,45% | 0/12 |
| M4 mới + M5 dùng mẫu M2 thứ hai | **79,51%** | **83/104** | **0,5936** | **63,27%** | **0/12** |

Mỗi cấu hình có sáu cảnh × hai seed. OPR chính thức lấy trung bình theo seed trong mỗi cảnh rồi trung bình các cảnh. Vì các cảnh có 8–10 vật thể, tỷ lệ gộp 83/104 có trọng số khác với 79,51%.

So với OCSD cũ, ứng viên giúp OWLv2 nhận thêm 20 lượt vật thể và mất 7 lượt đã từng khớp. OPR trung bình tăng trên bốn cảnh và bằng nhau trên hai cảnh. Khoảng bootstrap 95% cho mức tăng, lấy mẫu lại theo cảnh, là **+3,13 đến +21,04 điểm phần trăm**. Sáu cảnh là một mẫu nhỏ.

So với cấu hình dùng lại mẫu chính, việc đổi mẫu giúp OWLv2 nhận thêm 4 lượt và mất 3 lượt. Chênh lệch trung bình là **+1,46 điểm phần trăm**, khoảng bootstrap 95% từ **−3,96 đến +7,29**. Các thay đổi chung của hai cấu hình mới đã đem lại +10,37 điểm khi dùng mẫu chính. Thiết kế này chưa tách được đóng góp riêng của M4 khỏi những thay đổi chung trong M5.

## So với ba đối thủ của biểu đồ trên chính H3

Bảng điểm lưu trong kho có đủ 12 cặp cảnh–seed cho từng đối thủ. Đã đối chiếu ID phác thảo, số vật thể, hai seed, quy tắc OWLv2 ở ngưỡng 0,30, IoU 0,10 và danh mục mã băm ảnh của lượt đo trước. Các đối thủ dùng kết quả lưu trữ. [Giao thức](../assets/xl_confirm_v1/protocol.json) · [Bảng điểm từng ảnh](../results/xl_confirm_v1/tables/per_image.csv) · [Nguồn ảnh](../results/xl_confirm_v1/imported.json)

| Đối thủ | OPR trên H3 | OCSD mới trừ đối thủ | Khoảng bootstrap 95% của chênh lệch |
| --- | ---: | ---: | ---: |
| Collage | 74,75% | +4,77 điểm | −3,33 đến +11,02 điểm |
| GLIGEN | 52,71% | +26,81 điểm | +9,58 đến +39,93 điểm |
| ControlNet | 44,17% | +35,35 điểm | +30,32 đến +40,14 điểm |

OCSD mới đứng đầu theo OPR trung bình trong nhóm so sánh này. So với Collage, OCSD mới thắng bốn cảnh, hòa một cảnh và thua một cảnh. Khoảng bootstrap ghép cặp theo sáu cảnh còn bao gồm 0. Những so sánh bổ sung này có tính thăm dò.

## OPR theo cảnh, trung bình hai seed

| Cảnh H3 | OCSD cũ | Dùng mẫu chính | Dùng mẫu thứ hai |
| --- | ---: | ---: | ---: |
| complex_000 | 81,25% | 68,75% | 81,25% |
| complex_001 | 62,50% | 62,50% | 68,75% |
| medium_000 | 77,78% | 100,00% | 100,00% |
| medium_001 | 45,00% | 85,00% | 75,00% |
| simple_000 | 83,33% | 83,33% | 83,33% |
| simple_001 | 56,25% | 68,75% | 68,75% |

## Vật thể cần đối chiếu với ảnh

Trong 21 lượt OWLv2 bỏ sót ở ứng viên, có **9 cây, 5 ghế, 3 thỏ, 2 ô tô, 1 mèo và 1 xe tải**. Có 12 lượt cây được yêu cầu trên ba phác thảo. OCSD cũ hụt 5, mỗi cấu hình mới hụt 9. Trong bảy lượt từng khớp ở OCSD cũ rồi mất ở ứng viên, năm lượt là cây. Tám lượt ghế cùng thuộc phác thảo `medium_001`. Cấu hình dùng mẫu chính hụt ba ghế, còn cấu hình dùng mẫu thứ hai hụt năm. Trong hai lớp khác, ứng viên khớp đủ 16/16 lượt chim và 14/14 lượt nhà.

Ít nhất 19/21 lượt hụt đi kèm thiếu phát hiện đúng lớp. Con số này được tính từ chênh lệch giữa số vật thể yêu cầu và số hộp OWLv2 phát hiện theo lớp. Một vật thể hiện diện trong ảnh vẫn có thể bị bỏ sót. Ảnh đầu ra, nhật ký Grounding DINO và số pixel M5 được phép thay sẽ giúp phân biệt trường hợp M5 bỏ qua vị trí, trường hợp bị che và trường hợp đã sửa nhưng OWLv2 vẫn không nhận ra.

## Phạm vi và nguồn

Đã đối chiếu 36 dòng điểm với cấu hình khóa, sáu ID phác thảo H3, hai seed và danh sách vật thể của từng cảnh. Bộ đánh giá là OWLv2 với ngưỡng phát hiện 0,30, ghép theo lớp với IoU từ 0,10. ZIP chứa giao thức, quyết định dừng và ba bảng điểm. Ảnh và nhật ký từng lượt sửa nằm trong thư mục đầu ra trên Drive. Bảng H3 này chưa xác lập thứ hạng giữa ứng viên và Collage, GLIGEN, ControlNet trên 18 cảnh của khóa luận.

- Gói điểm: `ocsd_dense_dev_scores.zip`, SHA-256 `d7cc475229c61195cd9fdfc7884bfa456bc8e96a75ac14124399e4a45eb768b2`.
- Lượt chạy: `a4b64a6a4314d1d46d1e2fc9b274f2504bd176903158ee4a2135315264d40817`.
- [Mã tính OPR và so sánh theo cảnh](../ocsd/dense_study.py) · [Quy tắc ghép vật thể](../ocsd/matching.py).

## Nhật ký sửa vật thể và phép phát lại trên ảnh H3

Đã kiểm tra mã băm của 18 ảnh cảnh và 15 ảnh/mặt nạ M2 được cung cấp. Năm tệp gồm giao thức, quyết định dừng và ba bảng điểm trùng từng byte với gói điểm H3 ban đầu. Nguồn là `ocsd_h3_diagnostic.zip`, SHA-256 `85fbea14a90da953731ffa9f04625fc97ed1f5675c8e99848e49bbda7f3fa8e9`.

Trong 21 lượt OWLv2 bỏ sót ở ảnh cuối của cấu hình dùng mẫu thứ hai, Grounding DINO chưa từng đánh dấu thiếu 11 lượt. Mười lượt còn lại đều có pixel của mẫu dự phòng trong ít nhất một đề nghị được M5 chấp nhận. Chín lượt trong nhóm đó vẫn bị cả hai bộ phát hiện bỏ sót ở ảnh cuối. M5 quyết định theo toàn bộ lần sửa nên có thể chấp nhận một ảnh trong khi một vật thể đích vẫn chưa được nhận ra.

- **Cây.** M5 đã nhắm đến 8/9 lượt cây bị OWLv2 bỏ sót. Trong cảnh `complex_001`, mẫu dự phòng của cây số 4 (đếm từ 0) là một cây chụp ngược sáng, có vùng xanh trắng khi đặt vào đồng cỏ. Ở seed 1, tối đa 834/868 pixel của mẫu đặt riêng có thể chỉnh sửa, nhưng OWLv2 vẫn bỏ sót. Với cây số 6 ở seed 0, phần chồng lên hộp phát hiện được bảo vệ chiếm 3.488 trong 4.783 pixel mẫu đặt riêng. Nhật ký ghi chỉ còn 1.293 pixel cho M5.
- **Ghế.** M5 chưa từng đánh dấu 3/5 lượt ghế OWLv2 bỏ sót. Trong cảnh `medium_001`, ghế số 9 ở seed 1 có chân và lưng ghế rất mảnh. Trong 920 pixel của mẫu đặt riêng, 647 pixel nằm trong hộp được bảo vệ, còn 273 pixel có thể chỉnh sửa. Đây là số đo trên đúng ví dụ đó.
- **Thử sửa trực tiếp bằng ảnh M2.** Trên ba phác thảo có ảnh, hai seed mỗi phác thảo, phép thử dùng các vị trí Grounding DINO còn báo thiếu và có mẫu trong ZIP. Với năm lượt đủ điều kiện, đặt lại mẫu chính hoặc mẫu thay thế cho vừa hộp đích và bảo vệ vùng phác thảo đã khớp đều cho cùng tập kết quả OWLv2 như ảnh trước sửa. Kết quả này áp dụng cho phép đặt lại pixel đã thử. [Mã thử nghiệm](h3_diagnostic_probe/refit.py) · [Kết quả theo từng ảnh](h3_diagnostic_probe/refit.json)

### Chọn giữa hai phương án bằng điểm nội bộ M5

Với mỗi cặp cảnh–seed, lấy điểm kiểm tra ảnh ban đầu hoặc điểm của lần sửa cuối cùng được M5 chấp nhận trong từng phương án. Chọn ảnh có điểm cao hơn, hòa thì dùng phương án mẫu chính. Khi phát lại, các lựa chọn được xác định từ nhật ký trước khi đọc bảng điểm OWLv2. Quy tắc này được khảo sát sau khi xem kết quả H3, do đó là kết quả phát triển hậu nghiệm. [Mã phát lại](../tools/donor_replay.py) · [Điểm và lựa chọn từng ảnh](h3_diagnostic_probe/donor_replay.json)

| Kết quả trên 12 cặp H3 | Giá trị |
| --- | ---: |
| Ảnh được chọn từ phương án mẫu chính / mẫu thứ hai | 6 / 6 |
| OPR trung bình theo cảnh | **80,14%** |
| Khoảng bootstrap theo sáu cảnh | 70,76–89,44% |
| Vật thể được ghép | 84/104 |
| Chênh lệch so với chỉ dùng mẫu thứ hai | +0,625 điểm phần trăm |
| Khoảng bootstrap 95% cho chênh lệch | −3,13 đến +5,00 điểm |
| mIoU / độ đúng quan hệ / ảnh đếm đúng theo lớp | 0,5963 / 65,15% / 0 trên 12 |

So với phương án mẫu thứ hai, quy tắc chọn ảnh giữ lại thêm ba lượt và mất hai lượt. Trên máy của lượt chạy H3, tổng thời gian dựng cả hai ảnh trung bình 48,61 giây mỗi cặp, so với 23,95 giây khi chỉ dựng phương án dùng mẫu thứ hai. Cả hai con số đều loại phần chuẩn bị M2/M3 dùng chung và phần chấm điểm OWLv2. Phép kiểm chứng tiếp theo khóa quy tắc trên sáu cảnh H2 × hai seed rồi mới xem OWLv2. Mốc 79,51% và quyết định dừng của thử nghiệm H3 ban đầu vẫn là kết quả của cấu hình đăng ký lúc đó.
