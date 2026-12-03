# Phép thử M2 sinh vật thể trong khung rộng

Biến thể giữ SD 1.5 + ControlNet Scribble, hai nhánh và năm module. M2 tiếp tục sinh hai mẫu cho mỗi vật thể. Ở cảnh có ít nhất tám vật thể, mẫu thứ hai dùng lề cắt 35% mỗi bên và lời nhắc thấy trọn một vật thể. Đối chứng dùng lề 12%. Hai mẫu giữ seed và 20 bước DDIM tương ứng. Mỗi ảnh và mặt nạ được đưa về tọa độ cảnh bằng phép biến đổi của chính mẫu đó. Hai thay đổi về khung và lời nhắc được thử cùng nhau.

## Từ ảnh mẫu đến ảnh ghép H3

Trước khi sinh, đã chốt bốn vị trí trên ba phác thảo phát triển H3, gồm hai cây từng hụt, một ghế từng hụt và một chim từng khớp. Tất cả dùng seed chuẩn bị M2 bằng 0. OWLv2 dùng ngưỡng 0,30 với danh sách lớp của cảnh và ghép đúng lớp ở IoU từ 0,10. Số đếm dưới đây là **số vị trí trong bốn vị trí đã chọn**. [Giao thức](m2_framing_preflight/protocol.json) · [Kết quả từng ảnh mẫu](m2_framing_preflight/results.json)

| Phép đo trên mẫu thứ hai | Mẫu cũ | Mẫu khung rộng |
| --- | ---: | ---: |
| OWLv2 khớp đúng lớp và vị trí trên ảnh mẫu | 4/4 | 4/4 |
| Khớp và hộp dự đoán cách cả bốn cạnh ảnh ít nhất 5% | 3/4 | 4/4 |
| Vẫn khớp sau khi áp mặt nạ Grounding DINO + SAM trên nền trắng | 4/4 | 4/4 |
| Khớp khi chấm toàn cảnh sau bước ghép thử | **4/4** | **3/4** |

Ở cây số 6, mặt nạ cũ chạm cạnh trái và cạnh dưới. Mẫu mới tách được hình cây có khoảng trống quanh biên. Tuy nhiên, một đối chứng bổ sung cũng đạt 4/4 theo tiêu chí khoảng cách biên khi chỉ đặt ảnh cũ vào khung trắng rộng hơn. Chỉ số này nhạy với lề ảnh. [Đối chứng đệm trắng](m2_framing_preflight/padding_control.json) · [Mặt nạ SAM](m2_framing_preflight/masks/masks.json) · [Bốn cặp ảnh mẫu](m2_framing_preflight/bon_cap_m2.jpg)

Với mỗi phác thảo, mình sinh một ảnh nền 512 × 512 từ caption và phác thảo toàn cảnh bằng SD 1.5 + ControlNet. Cả hai phương án dùng chung ảnh nền, cùng quy tắc tìm vị trí và thứ tự che khuất của M4. Ở cảnh có hai cây, nền ban đầu hụt cả hai vị trí. Sau khi ghép, OWLv2 khớp cả cây 4 và cây 6 với mẫu cũ, chỉ khớp cây 6 với mẫu khung rộng. Ghế và chim đã khớp ngay trên hai ảnh nền còn lại. Các vị trí ngoài bốn mục tiêu giữ nguyên tập kết quả khớp giữa hai cách ghép. Phép thử đưa các mẫu được chỉ định vào cảnh, trước tinh chỉnh M4 và sửa M5. [Giao thức ghép](m2_framing_preflight/placement/protocol.json) · [Kết quả từng cảnh](m2_framing_preflight/placement/outcomes.json) · [Ảnh đối chiếu](m2_framing_preflight/placement/so_sanh_khi_ghep.jpg)

Máy Mac chạy các checkpoint thật theo từng bước để hạn chế bộ nhớ. Lượt lấy mẫu dùng bán chính xác, chạy lần lượt hai hướng của classifier-free guidance và từng mẫu. Bộ mã hóa văn bản dùng trọng số FP16 chuyển sang FP32. Lượt tách mặt nạ dùng Grounding DINO và SAM-vit-huge FP32. Các khác biệt số học với phiên CUDA và việc chọn bốn vị trí có chủ đích giới hạn khả năng khái quát. [Cấu hình lượt chạy](m2_framing_preflight/runtime.json)

## Đối chiếu trên ảnh hoàn chỉnh của H2

Phép phát lại dùng toàn bộ 12 ảnh đã chọn trong ZIP H2. Với từng ảnh, danh sách cần sửa chỉ lấy từ nhật ký Grounding DINO ở trạng thái cuối đã khóa. Có 11 lượt cần sửa thuộc 7 vị trí phác thảo khác nhau. Mình sinh 14 ảnh mẫu tương ứng với 7 vị trí, hai cách tạo mẫu, cùng seed của vị trí đó.

Mỗi phương án tạo một đề nghị ghép các mục tiêu vào ảnh H2 hoàn chỉnh, dùng mặt nạ SAM và quy tắc đặt mẫu của M4. Các vùng và hộp đã khớp theo Grounding DINO được bảo vệ. Đề nghị chỉ được chấp nhận khi điểm kiểm tra nội bộ tăng và giữ được tất cả vị trí mà Grounding DINO đã khớp. Sau khi lưu quyết định trên toàn bộ ảnh, OWLv2 chấm ảnh ở nguyên kích thước. Đây là một can thiệp ghép cục bộ vào ảnh đã dựng, với mẫu thứ hai chọn theo thứ tự sinh. Cách thử này không huấn luyện lại M3, không xếp lại hạng mẫu và không chạy khử nhiễu M4/M5. H2 đã được dùng để phân tích lỗi. Kết quả này là chẩn đoán hồi cứu trên đúng các ảnh đã lưu. [Giao thức phát lại](m2_h2_replay/playback_protocol.json) · [Đầu vào từng vị trí](m2_h2_replay/generation_protocol.json)

| Ảnh hoàn chỉnh đem chấm | OPR theo cảnh | Vật thể khớp | Lượt mới khớp | Lượt từng khớp bị mất |
| --- | ---: | ---: | ---: | ---: |
| H2 gốc, trước khi phát lại | 69,33% | 72/104 | – | – |
| Sửa bằng mẫu cũ, qua kiểm tra M5 | 70,25% | 73/104 | 1 | 0 |
| Sửa bằng mẫu khung rộng, qua kiểm tra M5 | **73,26%** | **76/104** | **4** | **0** |

Trong sáu ảnh có vị trí cần sửa, M5 chấp nhận bốn đề nghị ở mỗi phương án. Bốn lượt mới khớp ở phương án khung rộng đều là cây, tại ba vị trí phác thảo khác nhau. Một cây mới khớp ở cả hai seed. So với ảnh H2 gốc, mức tăng là 3,94 điểm phần trăm, khoảng bootstrap theo sáu cảnh từ +0,93 tới +8,10 điểm. So với cách sửa bằng mẫu cũ, mức tăng là 3,01 điểm, khoảng từ −1,62 tới +7,87 điểm. Đây là các khoảng thăm dò trên tập đã phân tích. Một số ảnh được OWLv2 chấm cao hơn vẫn lộ mép ghép, đặc biệt ở cảnh `complex_000`. [Ảnh trước và sau](m2_h2_replay/vi_tri_khoi_phuc.jpg) · [Điểm và vị trí thực đo](m2_h2_replay/playback_result.json) · [Quyết định trước khi chấm](m2_h2_replay/internal_decisions.json)

Nếu giữ mọi đề nghị của phương án khung rộng, OPR thăm dò là 74,19%, thêm một lượt mèo. Trong giao thức đã chọn, đề nghị này bị M5 từ chối. Bảy lượt còn thiếu trong 11 lượt đã được M5 chỉ định đều phải được khôi phục và toàn bộ kết quả cũ phải được giữ để đạt 80,09% khi chỉ sửa đúng các đích đó.

Mình cũng kiểm tra khả năng chọn thêm một vị trí trong mỗi ảnh, bằng cách lấy vị trí được Grounding DINO chấp nhận với tích độ tin cậy và IoU thấp nhất. Danh sách được ghi trước khi đối chiếu với OWLv2. Trong 12 vị trí được chọn thêm, chỉ bốn vị trí thực sự còn hụt theo OWLv2. Giả sử lấy lại cả bốn mà không mất bất cứ lượt nào, OPR trên 12 ảnh sau sửa sẽ là 76,97% nếu chỉ thay đổi kết quả tại các vị trí mới chọn đó. Đây là giới hạn số học của quy tắc chọn thêm một vị trí ở phép phát lại. [Danh sách đã chọn](m2_h2_replay/weak_slot_choices.json)

## Quyết định về Colab và số liệu khóa luận

H2 cung cấp bằng chứng cho tác dụng sửa có chọn lọc trên một số vị trí cây. Mức 73,26% còn cách 80% là 6,74 điểm. Đánh giá H3 cấp vật thể cho thấy thay mẫu rộng ở mọi vị trí có thể làm mất một lượt khớp. Kết quả hiện tại ủng hộ việc giữ riêng hai giả thuyết về sửa có chọn lọc và thay đổi toàn bộ ngân hàng M2. Số OPR của biểu đồ khóa luận trên bộ 18 cảnh phải lấy từ phép đo trên đúng bộ đó.

Notebook 11 dùng 24 lượt dựng để kiểm tra **thay đổi toàn bộ ngân hàng M2** trên sáu cảnh phát triển H3, với cả hai seed. Nó sử dụng cách xếp hạng mẫu bình thường của M2, học định danh M3, dựng cảnh M4 và quy tắc sửa M5 bằng mẫu dự phòng cho cả hai phương án. Đây là phép đo khác với việc ghép vào ảnh H2 đã dựng. Đã kiểm tra liên kết Colab, tải lại từng tệp theo mã băm, khởi tạo đủ sáu phác thảo và hai cấu hình từ bản đã push. 27 kiểm thử kỹ thuật đã đạt, gồm kiểm thử luồng đầu cuối bằng mạng thu nhỏ. Chưa chạy notebook này trên GPU Colab. [Notebook H3 tại commit đã khóa](https://colab.research.google.com/github/bobbibao/ocsd-thesis/blob/bcd9822e59c641fa79268b609f0d51e874747ae9/notebooks/11_ocsd_m2_framing_h3.ipynb)

### Chấm lại riêng con số 73,26%

Notebook 12 đọc gói bằng chứng gồm 24 tệp PNG riêng biệt cho 12 cặp cảnh–seed. Nó xác định lại các quyết định từ điểm Grounding DINO rồi gọi OWLv2 trên toàn cảnh và tính lại OPR từ danh sách vật thể khớp. Mình đã chạy công cụ chấm độc lập bằng trọng số thật trên Mac và đối chiếu từng vị trí với lần phát lại trước. Notebook đã được push và có dung lượng 5,8 kB. Khi chọn **Runtime → Run all**, chọn tệp `ocsd_m2_h2_evidence.zip` trong Downloads. [Colab chấm lại H2](https://colab.research.google.com/github/bobbibao/ocsd-thesis/blob/3e6d05492f27e31b4e66b80e219fdefc89434c43/notebooks/12_verify_m2_h2.ipynb) · [Gói ảnh](m2_h2_replay/ocsd_m2_h2_evidence.zip) · [Kết quả chấm độc lập](m2_h2_replay/independent_verification.json)

Đã tải lại notebook từ commit GitHub ghi ở trên và chạy bộ chấm từ chính các tệp nó tải xuống. Trên CPU và GPU Apple, danh sách khớp từng ảnh và cả ba OPR trùng nhau. [Kết quả từ bộ chấm chạy trên CPU](m2_h2_replay/independent_cpu.json)
