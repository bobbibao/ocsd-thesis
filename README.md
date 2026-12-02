# OCSD: sinh ảnh cảnh nhất quán đối tượng từ phác thảo và văn bản

Mã nguồn khóa luận tốt nghiệp *Object-Consistent Sketch-and-Text Guided Scene Image Generation with Diffusion Models*.
Sinh viên: Lê Hoàng Bảo (21090331), Thái Bá Cường (21050681). GVHD: TS. Nguyễn Thanh Chuyên.

Mục tiêu: từ **phác thảo cảnh + câu mô tả**, sinh ảnh có **đúng đối tượng, đúng số lượng, đúng vị trí/hình dạng và đúng quan hệ**.

## Thí nghiệm SD 1.5 cho cảnh từ 8 vật thể

**[Mở notebook kiểm chứng OCSD 8+ trên Colab](https://colab.research.google.com/github/bobbibao/ocsd-thesis/blob/main/notebooks/08_ocsd_instances.ipynb)**. Chọn GPU L4 hoặc A100, giữ `STAGE = "dev"` rồi **Run all**. Cấu hình và tiêu chí được khóa trước khi sinh ảnh.

Trong 36 ảnh dùng cho biểu đồ, OWLv2 ghép được 201/324 lượt vật thể. Trong 123 lượt thiếu, 107 lượt đi kèm thiếu phát hiện đúng lớp. Nếu giữ nguyên số phát hiện mỗi lớp và chỉ sửa vị trí, OPR tốt nhất theo trung bình cảnh đạt 67,20%. Để vượt 80% từ 62,47%, cần khôi phục hơn 46,71% phần OPR đang thiếu nếu giữ được toàn bộ phần đã khớp. [Phân tích, nguồn nghiên cứu và giới hạn của phép đo](reports/Giữ%20vật%20thể%20trong%20OCSD.md)

Ở phiên bản này, M2 giữ cả hai mẫu đã sinh cho mỗi vật thể. M3 học định danh trên mẫu chính. M4 đặt mẫu chính vào cảnh. Khi Grounding DINO báo thiếu, M5 có thể đặt mẫu thứ hai vào các vị trí thiếu trong một lần sửa và bảo vệ các vị trí đã khớp. Hai nhánh, năm module và mô hình nền giữ nguyên. OPR của phiên bản này trên 18 cảnh cần được đo.

Trước Colab, một phép thử trên chín cảnh 8+ lưu dưới dạng JPEG đã dùng Grounding DINO để xác định vùng cần sửa rồi ghép nội dung từ ảnh Collage tương ứng. OWLv2 chấm **63,40% trước sửa**, **67,13% sau ghép** và **65,90%** nếu chỉ giữ những lần sửa mà Grounding DINO xác nhận tăng số vật thể mà vẫn giữ các vật thể cũ. Trong 30 lượt OWLv2 bỏ sót, Grounding DINO chỉ đánh dấu thiếu 17 lượt. Kết quả đo trên ảnh thật này cho thấy giới hạn của cả nguồn mẫu và cách chọn vùng sửa. [Kết quả từng cảnh](research_notes/Giữ%20vật%20thể%20trong%20OCSD/dense_edit_diagnostic.json)

- Notebook kiểm tra ba cấu hình trên sáu cảnh H3 với seed 0 và 1. Hai cấu hình mới chỉ khác nhau ở mẫu M2 được dùng khi M5 sửa cảnh. Bảng kết quả tách số vật thể OWLv2 tìm lại được và số đã mất, kèm khoảng bootstrap theo cảnh. Cấu hình dùng mẫu thứ hai là ứng viên cố định.
- Khi ứng viên vượt cả 80% và OCSD cũ trên H3, notebook chấm ứng viên trên sáu cảnh H2 khác. Nếu H2 cũng vượt 80%, chọn `STAGE = "paper"` để chạy 18 cảnh gốc trên Drive. Bảng điểm và file quyết định nằm trong `MyDrive/KLTN_OCSD/instance_sd15_v1/<run>/`.

### Thí nghiệm M4 trước đó

Trên 18 cảnh QuickDraw của biểu đồ, mỗi cảnh có hai seed, OPR của OCSD với M4 đã tinh chỉnh là **62,47%**, Collage **68,57%**, GLIGEN **55,21%** và ControlNet **39,16%**. OPR là tỉ lệ vật thể yêu cầu được OWLv2 ghép đúng lớp và vị trí, lấy trung bình theo cảnh. Bảng dữ liệu giữ cả mIoU, độ chính xác quan hệ và độ chính xác đếm. [Điểm từng ảnh](assets/dense_sd15_v1/reference.csv) · [Nguồn kết quả và cấu hình gốc](assets/dense_sd15_v1/provenance.json)

Biến thể `ocsd_dense` giữ hai nhánh, SD 1.5 + ControlNet và M1–M5, gồm học token và LoRA ở M3. Từ 8 vật thể, M4 sinh ảnh cảnh theo phác thảo, đặt các đối tượng M2 lên ảnh theo mặt nạ, rồi khử nhiễu ngắn với định danh M3 và điều kiện cảnh M5. M5 bảo vệ vùng đã khớp và từ chối lượt sửa làm mất một định danh mà Grounding DINO vừa tìm thấy. Dưới 8 vật thể, phương pháp dùng cấu hình M4 của lượt đo 62,47%.

[Mở trực tiếp notebook OCSD 8+ trên Google Colab](https://colab.research.google.com/github/bobbibao/ocsd-thesis/blob/main/notebooks/07_ocsd_dense.ipynb). Chọn GPU L4 hoặc A100, giữ `STAGE = "dev"` và **Run all**. Mục tiêu là vượt **80% OPR**, cao hơn kết quả OCSD hiện tại 17,53 điểm phần trăm.

- Trước tiên notebook sinh 36 ảnh trên sáu cảnh phát triển, với hai seed và ba cấu hình (OCSD cũ cùng hai cấu hình mới). Nếu ứng viên được chọn vượt 80% và vượt OCSD cũ trên cùng cảnh, notebook khóa cấu hình.
- Tiếp theo notebook chỉ sinh 12 ảnh của cấu hình đã khóa trên sáu cảnh xác nhận độc lập. Nếu OPR ở đây chưa vượt 80%, notebook dừng trước bộ cảnh của khóa luận.
- Sau khi cả hai lượt đạt, chọn `STAGE = "paper"` để đo đúng 18 cảnh của biểu đồ với seed 0 và 1. Phần này đọc bộ phác thảo gốc ở `MyDrive/KLTN_OCSD/data/benchmarks/quickdraw`. File `report.json` ghi OPR, thứ hạng, chênh lệch ghép cặp và khoảng tin cậy 95%. Kết quả được lưu ở `MyDrive/KLTN_OCSD/dense_sd15_v1/<run>/`. Notebook cũng tải xuống ZIP các bảng điểm.

## Phiên bản tối ưu và định danh thực nghiệm

**Cập nhật 03/11/2026:** đã phân tích đủ [foreground_screen](docs/FOREGROUND_20261103_RESULTS.md).
Người dùng đã xác nhận A–D đủ số lượng/hình dáng; A và B chính xác nhất, tương đương theo cảm nhận, nhưng chưa tự nhiên.
**Đã nhận review, không cần chấm lại hay chạy lại phép thử GPU này.** Có thể [xem A–D trực tiếp bằng ảnh PNG](docs/reviews/foreground_20261103_ABCD.png).
[Bộ review](docs/reviews/ocsd-foreground-review-20261103.zip) cũng đã có PNG và HTML hiển thị ảnh khi tắt JavaScript.

Hướng tiếp theo là [điều kiện hóa trực tiếp từng đối tượng bằng InstanceDiffusion](docs/DIRECT_INSTANCE_PREFLIGHT.md).
Đã có adapter sketch; **CPU preflight với trọng số thật đã [PASS](docs/DIRECT_PREFLIGHT_20261103_PASS.md)**. Không cần chạy lại CPU. Cache trùng kết quả tính lại, scribble có tác động và UNet chạy hữu hạn; **chưa có bằng chứng ảnh tốt hơn**.
`RUN_ALL.ipynb` hiện mặc định `RUN_MODE="direct_canary"`: [thử tối đa 4 ảnh trên GPU](docs/DIRECT_CANARY.md), một cảnh mới × hai seed × hai nhánh có/không có nét vẽ. Đây là thử nghiệm phát triển trước khi mở rộng, chưa phải so sánh với OCSD/ControlNet hay kết quả paper.

Xem [runbook](docs/EXPERIMENT_RUNBOOK.md), [audit](docs/OPTIMIZATION_AUDIT.md) và
[changelog](docs/EXPERIMENT_CHANGELOG.md) trước lượt chạy mới. Chế độ tái lập `RUN_MODE="experiment"` giữ tier `foreground_screen`,
lưu kết quả ảnh trong `results/runs/<run_id>/` và kiểm tra phiên bản khi resume. Con trỏ mới nhất là
`results/latest_run.json`; kết quả cũ được giữ nguyên. Bộ QuickDraw mới dùng seed theo scene và
`data/benchmarks_v2/`. Các kết quả phát triển hiện tại chưa chứng minh cải thiện chất lượng tổng thể trên tập chưa xem.

## Bước tiếp theo trên Google Colab — canary 4 ảnh

1. [Mở lại RUN_ALL.ipynb từ GitHub trên Colab](https://colab.research.google.com/github/bobbibao/ocsd-thesis/blob/main/notebooks/RUN_ALL.ipynb) để nhận ô canary mới.
2. Runtime → Change runtime type → **GPU L4 hoặc A100** (ít nhất 20 GiB VRAM).
3. Giữ `RUN_MODE="direct_canary"`, `RUN_ID=""`, rồi **Run all**. Giới hạn tiến trình thử **600 giây** gồm tải/nạp/sinh ảnh, chưa gồm cài thư viện hay thời gian nhàn rỗi. Tải mới khoảng 13,6 GB checkpoint + 1,71 GB CLIP; đổi runtime có thể mất cache CPU.
4. Gửi **`ocsd_direct_canary_….zip`** notebook tải về, kể cả khi lỗi. Nếu đủ ảnh, mở hai PNG `run/SO_SANH_seed0.png`, `run/SO_SANH_seed1.png` và điền `run/REVIEW_TEMPLATE.txt` (hoặc trả lời theo mẫu trong chat). Không cần HTML, export screen hoặc GH_TOKEN.

ZIP nằm trong `MyDrive/KLTN_OCSD/results/direct_canary/attempt_…/`; ảnh hoàn tất được tái sử dụng khi cùng contract và checksum. `complete` chỉ nghĩa là đủ ảnh để xem, chưa phải chất lượng đạt. Các stage cũ tự bỏ qua. [Protocol và hướng dẫn chấm](docs/DIRECT_CANARY.md). Tải ZIP xong thì ngắt runtime GPU khi không dùng.

Nếu chủ động tái lập thí nghiệm cũ, chọn `RUN_MODE="experiment"` và GPU L4/A100. Kết quả ở `results/runs/<run_id>/` như trước.
Trong chế độ thí nghiệm, Colab ngắt kết nối hoặc hết giờ: dùng lại RUN_ID với cùng code/cấu hình, rồi **Run all lại**;
ảnh và độ đo hợp lệ trên Drive được bỏ qua.
Không cần khóa Hugging Face: mọi mô hình dùng đều công khai.

Thiết kế cho **Google Colab Pro**. GPU và mức tiêu thụ compute units phụ thuộc phiên chạy;
đối chiếu số lần gọi mô hình và thời gian đo thực khi so sánh ngân sách các phương pháp.

| Tier | QuickDraw-Scenes | Học định danh (OCSD, Zhang) | COCO-Sketch | Seed | DDIM / K / M3 | Ước tính |
|---|---|---|---|---|---|---|
| `foreground_screen` | 1 cảnh × 4 đối chứng | không | không | 1 | 30 / 2 / 0 | user ưu tiên A/B, count/shape đạt; tự nhiên chưa đạt; dừng sweep |
| `clean_screen` | 1 cảnh × 4 đối chứng | không | không | 1 | 30 / 2 / 0 | đã chạy: chưa sửa được hình dáng |
| `count_screen` | 1 cảnh × 4 phương pháp | không | không | 1 | 30 / 2 / 0 | đã chạy: count tự động đạt, hình dáng chưa đạt |
| `instance_screen` | 12 cảnh × 4 phương pháp | không | không | 1 | 30 / 2 / 0 | đã chạy; có cải thiện cục bộ, chưa tăng joint success |
| `semantic_screen` | 12 cảnh × 4 phương pháp | không | không | 1 | 30 / 2 / 0 | chưa đo GPU; 48 ảnh cuối, nhiều ứng viên; xem protocol |
| `repair_screen` | 12 cảnh × 4 phương pháp | không | không | 1 | 30 / 2 / 0 | chưa đo GPU; giới hạn sinh ảnh 20 phút giữa các scene |
| `screen` | 12 cảnh × 7 phương pháp | không | không | 1 | 30 / 2 / 0 | chưa đo; giới hạn sinh ảnh 20 phút giữa các scene, chưa gồm tải/đánh giá |
| `pilot` | 24 cảnh | 8 | 8 (4) | 1 | 30 / 2 / 100+100 | dự trù 1,5–2 giờ A100 từ số liệu lịch sử; cần đo lại |
| `paper` | 72 cảnh (6/ô, seed thứ 2 trên tập học định danh) | 36 | 32 (16) | 2 | 30 / 2 / 100+100 | lịch sử ước tính 8,6 giờ A100 sinh ảnh; chưa gồm tuning/đánh giá |
| `full` | 300 cảnh | 180 | 200 (100) | 3 | 50 / 4 / 200+200 | cần GPU ngoài Colab Pro |

Tier `paper`/`full` chạy thêm giai đoạn **T (tinh chỉnh)**: chọn α và cường độ LoRA trên các cảnh của pilot
(`results/runs/<run_id>/tuning/tuned.json`), rồi loại các cảnh này khỏi tập đánh giá.
Kết quả pilot giữ nguyên trong RUN_ID riêng. Các đường dẫn `results/...` ở phần mô tả lịch sử bên dưới
tương ứng thư mục kết quả của từng run đối với notebook mới.

Ước tính của `paper` lấy từ thời gian đo trên A100 trong lượt pilot cũ. Sau mỗi lượt chạy, notebook ghi `results/runs/<run_id>/budget_estimate.json`
với số giờ GPU dự kiến của từng tier, tính từ thời gian đo thật trên GPU đang dùng.
Colab Pro không chạy nền: giữ tab trình duyệt mở; khi phiên hết giờ, mở lại và Run all để chạy tiếp.

Các notebook khác: `01_demo_modules.ipynb` (hình minh họa từng mô-đun cho Chương 3–4), `02_app_gradio.ipynb` (ứng dụng minh họa).

## Phương pháp (thư mục `ocsd/`)

| Mô-đun | Nội dung | Mã |
|---|---|---|
| M1 | chuẩn hóa phác thảo, tách đối tượng, mặt nạ, hộp, quan hệ, câu lệnh có nhóm token | `sketch.py` |
| M2 | K ứng viên/đối tượng bằng SD + ControlNet Scribble, Grounding DINO + SAM, chọn theo CLIP + IoU + độ tin cậy | `method.py: object_branch` |
| M3 | token định danh `<o_i>` (2 giai đoạn: nhúng → nhúng + LoRA), mất mát có mặt nạ + tách biệt chú ý L_att | `method.py: learn_identity` |
| M4 | đặt đối tượng (tìm tỉ lệ/độ dịch tối đa IoU), trộn tiềm ẩn khi t > αT, nhánh nền có câu lệnh âm theo lớp | `method.py: compose_foreground, build_scene` |
| M5 | (a) chú ý chéo giới hạn theo vùng, (b) dẫn hướng năng lượng chú ý, (c) ControlNet cấp cảnh ω, (d) kiểm tra hậu sinh + sinh lại | `attention.py`, `engine.py: energy_update`, `method.py: generate` |

Phương pháp so sánh (`methods.py`) dùng SD 1.5, riêng GLIGEN dùng pretrained grounding U-Net SD 1.4;
số bước DDIM theo tier, CFG 7,5, câu lệnh âm và seed:
ControlNet Scribble, T2I-Adapter Sketch, GLIGEN, ControlNet + chú ý vùng (kiểu DenseDiffusion),
ControlNet + năng lượng chú ý (kiểu BoxDiff/Attend-and-Excite), ControlNet chọn tốt nhất trong 3 bằng cùng bộ kiểm tra
(đối chứng công bằng cho M5(d)), Zhang et al. (2025) cài đặt lại, OCSD-lite (không huấn luyện), OCSD.
Cắt bỏ: 14 cấu hình (`abl_*`) và khảo sát α ∈ {0,4 … 1,0}.

### Final configuration (frozen code defaults, `config.py: OCSDConfig`)

| Setting | Value | Where it comes from |
|---|---|---|
| α (latent blending while t > αT) | 0.1 | tuning phase 1 (`results/tuning/tuned.json`) |
| LoRA strength at inference | 0.5 | tuning phase 1 |
| M5(b) energy guidance | on object-phrase tokens, η = 20, τ = 10 | tuning phase 2 |
| Caption in the global prompt P_g | on (only changes COCO-Sketch prompts) | plan item 2.6 |
| M5(a) region attention | λ0 = 8, γ = 1 | thesis Table 3.x |
| M5(c) scene ControlNet / M5(d) verification | ω = 0.4 / R = 2, threshold 0.35, λ0 × 1.5 | thesis Table 3.x |

Tiers `paper` and `full` still read `results/tuning/tuned.json` on top of these defaults. Tuning phase 3 (M5(a) / M5(b)
x α) may switch off one of M5(a) / M5(b) and change α; its result is in `tuned.json` (`method_m5`). Zhang et al. (2025)
keeps its own setup (α 0.5, LoRA 1.0, no M5, no caption) apart from α, which the baseline phase tunes. The tests run on
the `paper` tier's power job are fixed in advance in `docs/PREREGISTRATION.md`.

### OCSD-v2 (`methods.V2`, `blend_mode="joint"`)

At α = 0.1 the thesis sampler hands the latent to the scene prompt, the scene ControlNet and M5 only for the last
4 of 30 U-Net calls (t ≤ 100): the background is denoised alone and the objects are pasted back until then. OCSD-v2
keeps the same ingredients but changes how they are combined:

| Change | Code |
|---|---|
| One trajectory: the U-Net sees the composite at every step, with the scene prompt (+ caption) and the scene ControlNet; the M2 objects are re-imposed inside their masks while t > αT | `method._denoise`, `blend_mode="joint"` |
| Anchor masks shrink from each object's border (a fraction of its own inner radius), so the model redraws contact and edges | `method.anchor_masks`, `anchor_shrink` |
| M5(a)/(b) act from the first step; energy averaged over objects (scale independent of the object count) | `energy_reduce="mean"` |
| Small objects keep their strongest cell at coarse attention resolutions instead of being suppressed there | `region_min_cell` |
| Caption words that name a class only attend inside that class's masks | `caption_class_masks` |
| M5(d) re-denoises only the regions of missing objects and extra detections | `method.repair_scene`, `repair` |
| No per-scene training (M3 off); M2 objects drawn per seed, so seeds are independent samples | `use_identity=False`, `m2_per_seed` |

Stage T tunes α x anchor_shrink for OCSD-v2 on the tuning split (`chosen_v2`). Ablations: `v2abl_*` (E4v2).

### Baselines added for a fair comparison

- `collage`, `collage_bo3`: the M2 objects pasted onto a ControlNet image and harmonised by SDEdit (± the same
  best-of-3 check): what a plain cut-and-paste pipeline achieves with OCSD's objects.
- `controlnet_bon`, `gligen_bon`: best of up to N = 8 samples with the same Grounding DINO check.
  Inspect measured work counters and runtime before claiming an equal compute budget with OCSD.
- Stage T also tunes one knob per baseline with OCSD's rule (ControlNet scale, T2I-Adapter scale, GLIGEN β, λ0 of
  the region baseline, η of the energy baseline, collage strength, Zhang et al.'s α).

### Evaluation additions

- Robustness table (`tables/robustness_*`): OPR of the same images at IoU 0.5 as well as 0.1, under OWLv2 with every
  benchmark class as a competing query and under a COCO-trained closed-set detector (DETR; tree, house and rabbit have
  no COCO class), plus relation accuracy and IoU over detected objects only, and Kendall's τ between method rankings.
- `power_per_cell` (`config.TIERS`) enlarges the power set without changing the E3 / E4 scenes.
- Control-vs-quality sweeps (job `pareto`, figure `pareto_quickdraw.png`): OPR against KID and global CLIP along α
  (OCSD-v2, thesis sampler), ControlNet scale and GLIGEN β.
- Statistics in separate Holm families (`stats_*.csv`, column `family`); pre-registered tests in `prereg_*`.
- Realism A/B kit on randomly drawn scenes (`results/user_study_realism/`).
- `SKIP_JOBS` (notebook cell 1) leaves jobs out by name prefix, e.g. `pareto` or `pareto,E3_quickdraw_power`.

## Đánh giá (`metrics.py`, `report.py`)

- OPR, OCE, OCE theo lớp, tỉ lệ đếm đúng, mIoU bố cục, độ chính xác quan hệ RA. Phát hiện bằng **OWLv2**, khác Grounding DINO
  mà phương pháp dùng bên trong, để phương pháp không được lợi khi tối ưu theo chính bộ phát hiện dùng chấm điểm.
- CLIP score toàn ảnh và cấp đối tượng (CLIP ViT-L/14), ID-Sim (DINOv2), FID/KID (Inception), LPIPS đa dạng.
- Trung bình ± khoảng tin cậy 95% (bootstrap theo cảnh, lấy trung bình các seed trước), kiểm định Wilcoxon có ghép cặp
  với hiệu chỉnh Holm. Hàng "ảnh thật" trên COCO cho biết trần của bộ phát hiện.

## Kiểm thử không cần GPU

```bash
pip install torch torchvision  # choose compatible CPU/CUDA builds for your runtime
pip install -r requirements-dev.txt
python tests/test_reproducibility.py # content identities, resume, manifest, fair evaluation
python tests/test_training_regression.py # M3 scheduler target, seeded LoRA and rank changes
python tests/smoke_test.py          # mọi phương pháp + đánh giá + báo cáo với mô hình thu nhỏ ngẫu nhiên
python tests/test_vision_tiny.py    # lớp bao OWLv2/CLIP/SAM/DINOv2
python tests/test_coco_builder.py   # dựng COCO-Sketch trên bộ COCO giả
python tests/test_tune.py           # pilot -> paper flow: tuning phases 1-3, stale outputs, power job, report
python tests/test_prompt.py         # caption in the global prompt P_g
python tests/test_v2.py             # OCSD-v2, repair, collage / best-of-N baselines, new report functions
python tests/test_v2_ablation.py    # the 10 OCSD-v2 ablation rows end to end on a 3- and a 5-object scene
```
(`smoke_test.py` cần biến môi trường `SMOKE_BENCH` trỏ tới một QuickDraw-Scenes dựng ở 128 px và `CLIP_BPE` trỏ tới
`open_clip/bpe_simple_vocab_16e6.txt.gz`; xem đầu tệp.)

### Missing-only M2 development screen

The earlier `repair_screen` tier (48 outputs) compares: sparse M2 repair versus full repair, GLIGEN and best-of-2. Start a fresh run with blank RUN_ID; this is an unvalidated efficiency experiment. See [protocol and recovery](docs/SPARSE_REPAIR_SCREEN.md). Export the completed run's tables, images and repair diagnostics using `03_export_screen_review.ipynb` on CPU without a GitHub token.

The prior default was `repair_screen`. The semantic routing screen failed to improve the development results; see [negative result and stop decision](docs/SEMANTIC_20261029_RESULTS.md). `semantic_screen` remains available for reproduction, not recommended scaling.

2026-11-02: default updated to `instance_screen`, a controlled one-object conditioning ablation. See [research review](docs/RESEARCH_20261102.md) and [protocol](docs/INSTANCE_SCREEN.md). No state-of-the-art or quality improvement claim is established.

2026-11-03: [Completed instance screen](docs/INSTANCE_20261102_RESULTS.md): focused conditioning improves two development scenes versus matched global conditioning; all four methods still pass joint layout success on 6/12 scenes. No repeat or paper/full run is recommended from this evidence.

Review tiếp theo: [bộ chấm ảnh tiếng Việt, mở offline](docs/HUMAN_REVIEW_VI.md) và [hướng tối ưu theo lỗi đếm/hình dạng](docs/RESEARCH_NEXT_INSTANCE_REPAIR.md). Không cần chạy lại Colab để review.

Đã nhận [review người dùng và kết luận cập nhật](docs/HUMAN_REVIEW_20261102_RESULTS.md): xác nhận sửa chó, phát hiện false acceptance ở máy bay và lỗi dư xe đạp; chưa chứng minh cải thiện shape/realism.

Triển khai mới: [count-aware replacement](docs/COUNT_SCREEN.md), default `count_screen` chỉ 4 ảnh. Kiểm tra cơ chế trên CPU không chứng minh chất lượng; chưa chạy pretrained model cho biến thể này.

Kết quả `count_screen`: [detector đếm đúng nhưng hình xe còn méo/mảnh thừa](docs/COUNT_20261102_RESULTS.md). Đã có bộ review mới 1 cảnh; chưa cần chạy lại Colab.

Tiếp theo: [clean_screen](docs/CLEAN_SCREEN.md) kiểm tra nguồn gây méo bằng ablation 2×2, xuất cả mẫu M2/mask/ảnh trước ghép. Đây là biến thể mới chưa kiểm chứng pretrained; không chạy lại count_screen cũ.

Đã phân tích `clean_screen`: [ảnh trung gian cho thấy mask kéo nền gỗ vào bánh xe; cleanup chưa sửa được hình dáng](docs/CLEAN_20261103_RESULTS.md). Không cần chạy lại; bước tiếp theo là kiểm tra tách nền/ghép đối tượng trên dữ liệu đã có.

Đã kiểm tra ảnh cuối và nhận [review foreground_screen](docs/FOREGROUND_20261103_RESULTS.md): người dùng ưu tiên hai nhánh tách nền học được, chấp nhận số lượng/hình dáng, nhưng độ tự nhiên chưa đạt. Đang kiểm tra [ứng viên điều kiện hóa trực tiếp](docs/DIRECT_INSTANCE_PREFLIGHT.md) để khảo sát độ tự nhiên trong khi giữ count/shape; chưa nâng lên paper/full.
