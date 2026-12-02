# Báo cáo Day 18

Mã số: 2A202603148
Link fork GitHub: https://github.com/manhtotbung/K5-L2-DAY18-DoPhuongManh-2A202603148-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (NVIDIA T4 GPU, thiết bị `0`, `ultralytics 8.4.214`)

## 1. Dữ liệu và rà nhãn

Quá trình rà soát thủ công từng ảnh một được thực hiện trên toàn bộ 24 ảnh `test_real` và 30 ảnh `real_train` trước khi huấn luyện. Kết quả thống kê từ lệnh `python scripts/lab.py labels` so với nhãn gán sơ bộ của YOLO26x như sau:

- Tập `test_real` (`results/test_labels.xml`, ảnh soát `results/test_labels.jpg`): **103 `car`, 23 `person`** — so với gán sẵn: **giữ nguyên 104, chỉnh 14, thêm 8, xóa 25**.
- Tập `real_train` (`results/train_labels.xml`, ảnh soát `results/train_labels.jpg`): **149 `car`, 16 `person`** — so với gán sẵn: **giữ nguyên 144, chỉnh 3, thêm 18, xóa 30**.

Các lỗi phổ biến của nhãn gán sẵn phát hiện được khi rà:
1. **Gán nhầm nắp ca-pô xe gắn camera ở cạnh dưới ảnh (`y=268..300`) thành `car`**: xuất hiện tới 27 box thừa trong `real_train` (ví dụ `r045.jpg`, `r047.jpg`, `r050.jpg`, `r054.jpg`, `r061.jpg`, `r066.jpg`) và 2 box trong `test_real` (`r019.jpg`, `r030.jpg`). Nếu giữ lại khi train, mô hình sẽ học dự đoán nhầm phần phản chiếu kính lái/ca-pô thành xe.
2. **Gán nhầm người đang đi xe đạp hoặc xe máy thành `person`**: xuất hiện dày đặc trong `test_real` như hai người đi xe đạp màu vàng ở `r011.jpg`, người đi xe đạp trong `r012.jpg`, `r014.jpg`, `r018.jpg`, `r025.jpg`, `r027.jpg`, `r029.jpg`, `r031.jpg`, `r033.jpg`, `r034.jpg` và người đi xe máy ở `r028.jpg`. Toàn bộ đã bị xóa theo đúng quy tắc.
3. **Gán nhầm vật thể nền và tạo box trùng/vỡ khung**: biển báo đường màu xanh bên phải `r031.jpg` và chậu bồn đá trước mũi xe trong `r032.jpg` bị gán nhầm `car`; một số xe bị tách làm hai box chồng lấn như `r019.jpg`, `r027.jpg`, `r029.jpg`, `r032.jpg`, `r075.jpg`.
4. **Cắt cụt đầu người đi bộ do ô làm mờ che mặt và bỏ sót vật thể nhỏ/bị che**: ở `r024.jpg`, `r025.jpg`, `r026.jpg` và `r058.jpg`, ô xám che danh tính khiến model cắt ngang cổ hoặc bỏ sót hẳn người đi bộ (đã bổ sung 3 người đi bộ bị sót ở vạch qua đường `r058.jpg`, 2 người đi bộ trên vỉa hè trái `r015.jpg`, người trong bóng râm `r068.jpg` và `r069.jpg`, cùng các xe/xe tải bị sót như xe tải trắng sau bụi cây ở `r053.jpg` và xe tải trắng bên trái `r016.jpg`).

**Trường hợp khó quyết định**: Trong `r030.jpg`, ở lề đường bên phải (`x=341..351, y=150..169`) có một đối tượng nhỏ bị nhòe chuyển động mạnh mà model gán nhầm là `car`; khi phóng to kiểm tra, đó không phải ô tô mà giống người đi xe đạp/chạy bộ mặc áo trắng lẫn vào bóng cây nên đã xóa nhãn `car` này. Tương tự, ở `r021.jpg` vùng bóng tối sát cột đèn bên phải (`x=380..395`) có bóng một người đi ngang qua, ban đầu dễ nhầm là người đi bộ bị bỏ sót, nhưng khi phóng to và tăng sáng mới thấy rõ khung và bánh xe đạp màu xanh nên đã quyết định không thêm nhãn `person`.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 64.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 54.4 | 69.4 | 39.4 | 86.1 |
| synth_only | 31.4 | 41.0 | 21.9 | 95.5 |

Chênh lệch giữa `AP50 synth` (`95.5`) và `AP50 thật` (`31.4`) của `synth_only` lên tới **64.1 điểm AP50**, chứng tỏ domain gap giữa ảnh mô phỏng CARLA và ảnh đường phố thật rất lớn. Mô hình train thuần trên 448 ảnh synthetic đạt gần như hoàn hảo trên `test_synth` (`95.5`) nhưng sụt mạnh trên `test_real` (Recall chỉ còn `26.2%`, `car` đạt `41.0`, `person` chỉ còn `21.9`), thấp hơn `real_only` tới 23.0 điểm AP50 mặc dù số ảnh train nhiều gấp gần 15 lần.

Quan sát `results/synth_only_misses.jpg` cho thấy mức độ bỏ sót rất nặng ở các cảnh đường thật phức tạp:
- Trong **`r028.jpg`**, `synth_only` bỏ sót gần như toàn bộ khung hình (cả ba người đi bộ đang băng qua bãi đỗ xe lẫn loạt xe con/SUV đậu nối đuôi và xe bán tải trắng cỡ lớn ở góc phải).
- Trong **`r015.jpg`**, mô hình bỏ sót toàn bộ 5 người đi bộ mặc đồ tối trên vỉa hè trái, xe bán tải chạy phía trước và các xe đậu sát nhau bên phải (chỉ khớp đúng 1 xe tối màu).
- Trong **`r011.jpg`**, mô hình bỏ sót xe tải hộp Penske lớn và toàn bộ người đi bộ ở phần giữa đường; ở **`r020.jpg`** và **`r032.jpg`**, các xe đậu xa hoặc bị che khuất một phần đều bị bỏ qua.

Nguyên nhân chính đến từ sự khác biệt rõ rệt giữa hai miền dữ liệu: ảnh thật có dải tương phản mạnh, bóng đổ cây gắt, ánh sáng ngược nắng, mật độ xe đỗ dày đặc che khuất lẫn nhau và nhiều người đi bộ nhỏ mặc đồ tối đứng gần nền phức tạp; ngược lại, ảnh mô phỏng CARLA có bề mặt render trơn phẳng, màu sắc đồng nhất, bối cảnh đường thưa đối tượng, đặc biệt một nửa tập `synth` là cảnh đêm/mưa/sương mù hoặc có chiếc xe buýt CARLA trắng-xanh chắn kín mặt đường (nhãn nền) khiến mô hình vừa bị nhiễu miền ánh sáng vừa có xu hướng nén dự đoán đối với các xe sáng màu cỡ lớn.

## 3. Quá trình thử nghiệm

Trước khi trộn dữ liệu, toàn bộ 448 ảnh trong `data/synth.csv` và 224 ảnh ban ngày được rà soát trực quan (tương đương công cụ `offline/synth.html`). Hơn một nửa ảnh ban ngày có xe buýt CARLA chắn ngang đường (không nằm trong hai lớp phát hiện), một số bị lỗi kẹt tường (`train-s-04-0029`, `train-s-04-0048`), lỗi gán nắp ca-pô thành `car` (`mix-s-04-0023`, `train-s-03-0054`) hoặc có xe nền không gắn nhãn. Từ đó lập tệp `experiments/synth_exclude.txt` loại 130 ảnh ban ngày kém chất lượng, giữ lại **94 ảnh ban ngày đường thoáng** (`night=0`, gồm 112 `car` và 100 `person`) và **44 ảnh ban ngày trời quang** (`night=0, rain=0, fog=0`, gồm 54 `car` và 48 `person`).

### Đợt 1 — So sánh tỷ lệ trộn synthetic và tách riêng các nhóm augmentation (`exp1`–`exp6`)

1. **`exp1_mix200` (AP50: 52.8; car 73.8, person 31.7)**: Trộn 200 ảnh synthetic ngẫu nhiên (chưa lọc) với `real=1`. `car` tăng (+4.4) nhưng `person` giảm mạnh (-7.7) do tỷ lệ ảnh thật bị loãng còn 13% và có nhiều ảnh đêm/mưa/xe buýt. Quyết định: lọc ảnh ban ngày sạch và giảm số lượng synthetic.
2. **`exp2_mix90_clean` (AP50: 52.1; car 71.6, person 32.6)**: Lọc `night=0` + `experiments/synth_exclude.txt` và giảm xuống 90 ảnh sạch (`real=1`). `person` nhích lên nhưng thiếu augmentation nên mô hình vẫn phân tách hai miền thật/ảo. Quyết định: bật riêng augmentation đơn giản.
3. **`exp3_aug_simple` (AP50: 57.8; car 75.6, person 40.1)**: Giữ nguyên `30+90` của `exp2`, chỉ bật augmentation đơn giản (`fliplr=0.5`, HSV, `translate=0.1`, `scale=0.5`). AP50 thật bật tăng **+5.7 điểm** so với `exp2` và vượt `real_only` +3.4 điểm. Soi `results/exp3_aug_simple_batch.jpg` (`r051.jpg`, `r056.jpg`) thấy `scale=0.5` thu nhỏ nhiều ảnh sâu vào khung xám làm vật thể nhỏ thêm. Quyết định: thử ghép ảnh nâng cao và hạ `scale`.
4. **`exp4_aug_mosaic` (AP50: 56.4; car 73.0, person 39.7)**: Thêm `mosaic=1.0`, `mixup=0.15` ở 400 bước. Precision tăng (`66.4 → 70.6`) nhưng 400 bước chưa đủ hội tụ khi ghép ảnh mạnh. Quyết định: thử hai nhánh augmentation offline nâng cao.
5. **`exp5_paste_real` (AP50: 55.8; car 69.8, person 41.9)**: Thêm `offline` (`copies=1`, `apply_to="real"`, `paste_car=2`, `paste_person=3`). Soi `results/exp5_paste_real_augmented.jpg` thấy người dán lên nền đường thật (`r045.jpg`, `r055.jpg`) khá khớp phối cảnh và đẩy `person` cao nhất đợt 1 (`41.9`, Precision `74.2`), trong khi xe dán hơi mờ sáng kéo `car` xuống.
6. **`exp6_style_fda` (AP50: 51.5; car 70.7, person 32.3)**: Thêm bản sao `style="fda"` trên 90 ảnh synthetic. Soi `results/exp6_style_fda_augmented.jpg` chỉ rõ FDA gây quầng nhiễu màu cầu vồng nặng trên trời và mặt đường, làm tụt AP50. Quyết định: bỏ FDA, chuyển sang tăng trọng số ảnh thật, tăng `imgsz` và thử `hist`.

### Đợt 2 — Tăng trọng số ảnh thật, độ phân giải `imgsz=640`, số bước và đổi phong cách `hist` (`exp7`–`exp12`)

7. **`exp7_real_weight_paste` (AP50: 54.8; car 75.3, person 34.2)**: Tăng `real=3`, dùng 44 ảnh trời quang sạch, 2 bản sao dán `paste_person=4` lên ảnh thật, hạ `scale=0.3`. Ở `imgsz=480` và 400 bước, `car` đạt `75.3` nhưng vật thể ở xa vẫn bị sót nhiều. Quyết định: nâng `imgsz` lên 640.
8. **`exp8_imgsz640` (AP50: 63.0; car 80.0, person 46.1)**: Chỉ đổi `imgsz` từ 480 lên 640 từ `exp7`. AP50 nhảy vọt **+8.2 điểm**, `car` đạt `80.0`, `person` lên `46.1`, Recall chạm `69.0`. Soi `results/exp8_imgsz640_augmented.jpg` và `exp8_imgsz640_misses.jpg` xác nhận tăng độ phân giải giúp phát hiện tốt hơn nhiều xe và người ở xa. Quyết định: tăng số bước train lên `1200`.
9. **`exp9_iter1200` (AP50: 63.0; car 81.9, person 44.0)**: Chỉ tăng `iterations` lên 1200. `car` đạt đỉnh **81.9** và Recall đạt `71.4`, nhưng `person` hơi giảm khi giữ cứng `freeze=10`. Quyết định: thử mở `freeze=0`.
10. **`exp10_unfreeze` (AP50: 58.3; car 78.7, person 37.9)**: Mở `freeze=0` trên cùng tập nhỏ 44 ảnh synth không có `mosaic` khiến backbone quá khớp vào viền vật dán. Quyết định: kết hợp `freeze=0` với tập đa dạng hơn (90 ảnh synth), `mosaic=0.8` và chuyển màu `hist`.
11. **`exp11_mosaic_hist` (AP50: 63.6; car 78.1, person 49.1)**: Dùng `real=4`, 90 ảnh synth sạch, `style="hist"`, `mosaic=0.8`, `imgsz=640`, `iterations=1200`, `freeze=0`. Soi `results/exp11_mosaic_hist_augmented.jpg` và `exp11_mosaic_hist_batch.jpg` cho thấy `hist` đưa màu và độ tương phản ảnh CARLA gần sát ánh sáng thật mà không có quầng cầu vồng như FDA, đẩy `person` lên `49.1` và giảm bớt báo nhầm người đi xe đạp nhờ mở khóa backbone.
12. **`exp12_combo_freeze6` (AP50: 62.3; car 81.1, person 43.5)**: Mở một phần backbone (`freeze=6`) với 2 bản sao dán vật thể + biến đổi sáng/tương phản và `mosaic=0.5`. `car` cao (`81.1`), nhưng `person` vẫn kẹt ở `43.5`.

### Đợt 3 — Chẩn đoán lỗi lớp `person`, nâng cấp `scripts/augment.py` và quét `freeze` ở 1600 bước (`exp13`–`exp16`)

Phân tích lỗi của `exp8` và `exp11` cho thấy ba nút thắt lớn của lớp `person`: (a) khi khóa backbone (`freeze=10`), mô hình giữ đặc trưng COCO nên dự đoán nhầm rất nhiều người đi xe đạp với độ tự tin cao; (b) các người đi bộ cận cảnh trong ảnh thật có ô xám che mặt ẩn danh (như `r058.jpg` trong `real_train`, cũng xuất hiện trong ảnh kiểm thử) khiến mô hình chỉ đóng khung nửa dưới chân (`IoU ~ 0.3`), và `paste_person` gốc giới hạn chiều cao `24–80 px` không có mẫu cận cảnh (`80–135 px`); (c) vật thể cắt dán từ simulator chưa khớp độ sáng vùng bóng đổ của đường thật và đôi khi vật nhỏ bị dán đè lên thân xe lớn.

Do đó, tôi đã nâng cấp **`scripts/augment.py`** (giữ tương thích ngược hoàn toàn với các thử nghiệm cũ và vượt 19/19 unit test) với các bổ sung rõ ràng sau:
- Thêm phong cách **`style: "hist_synth"`** (trong `STYLES`): chỉ áp dụng `histogram_match` (mượn màu từ ảnh `real_train`, tuyệt đối không chạm `test_real`) lên ảnh synthetic khi `apply_to="all"`, giữ nguyên màu chân thực của ảnh đường thật.
- Thêm cờ tùy chọn **`smart_paste: 1`** (trong `OFFLINE`, đồng thời nâng giới hạn `paste_person` tối đa lên 6): (1) hàm `match_local_lighting()` điều chỉnh độ sáng vật thể dán theo độ sáng cục bộ vùng nền xung quanh; (2) mở rộng dải chiều cao `person` lên `18–135 px` để bao phủ cả người đi bộ cận cảnh lẫn xa; (3) xác suất 35% ghép thêm người đi bộ đứng cạnh nhau thành nhóm; (4) chặn chồng lấn hai chiều (`<= 25%` diện tích nhỏ hơn giữa hai box) để vật nhỏ không dán đè lên thân xe/người lớn; và (5) xác suất 30% phủ một mảng màu trung bình nhỏ ở 14–22% phía trên (vùng đầu) các người dán cỡ `>= 42 px` nhằm mô phỏng tình huống che khuất/ẩn danh khuôn mặt có thật trong dữ liệu dashcam.

Bốn thử nghiệm đợt 3 kiểm chứng trực tiếp tác động của nâng cấp này và độ sâu mở khóa backbone ở mức tối đa `iterations=1600`, `imgsz=640`:
13. **`exp13_hist_iter1600_f10` (AP50: 53.0; car 77.2, person 28.7)**: Giữ nguyên `exp11` (chưa dùng `smart_paste`), tăng lên `1600` bước nhưng khóa `freeze=10`. `person` tụt mạnh xuống `28.7`, khẳng định khóa toàn bộ backbone ở số bước cao không thể tự điều chỉnh đặc trưng phân biệt người đi bộ với người đi xe đạp và bóng tối.
14. **`exp15_smart_paste_f6` (AP50: 60.0; car 79.0, person 40.9)**: Dùng `smart_paste=1` (2 bản sao trên nền thật, không `hist_synth`), `real=6`, `mosaic=0.7` với `freeze=6`. Precision tăng cao (`76.6`) nhưng mở một phần backbone vẫn chưa đủ kéo `person` bứt phá.
15. **`exp16_smart_hist_f4` (AP50: 67.9; car 80.7, person 55.1)**: Kết hợp `hist_synth` + `smart_paste=1` + biến thiên sáng/tương phản nhẹ trên toàn bộ `real+synth`, `real=6`, `mosaic=0.6`, `mixup=0.1` và mở sâu hơn (`freeze=4`). AP50 nhảy lên **67.9** (+13.5 so với `real_only`), `car 80.7`, `person 55.1`.
16. **`exp14_smart_paste_f0` (AP50: 73.8; car 81.5, person 66.1)**: Kết hợp `real=5` (150 lượt), 90 ảnh synthetic sạch ban ngày, 1 bản sao offline dùng `apply_to="all"`, `style="hist_synth"`, `smart_paste=1`, `paste_person=5`, `paste_car=2` (+120 ảnh), cùng `mosaic=0.8`, `mixup=0.1`, `scale=0.4`, `imgsz=640`, `iterations=1600` và mở toàn bộ backbone **`freeze=0`**. Soi `results/exp14_smart_paste_f0_augmented.jpg` và `exp14_smart_paste_f0_batch.jpg` xác nhận ảnh thật giữ nguyên màu gốc với người dán khớp bóng tối tự nhiên, ảnh synthetic được cân bằng tương phản qua `hist_synth`, box ôm sát vật thể không bị dán đè lên xe lớn. Trên `results/exp14_smart_paste_f0_misses.jpg`, cả hai người đi bộ cận cảnh có ô che mặt ở `r024.jpg`, người đi bộ bên trái `r026.jpg`, phần lớn nhóm người vỉa hè `r015.jpg` và hầu hết xe ở `r011.jpg`, `r032.jpg` đều được phát hiện đúng, đưa AP50 thật lên đỉnh **73.8** (Recall `75.4`, Precision `74.8`).

## 4. Kết quả và kết luận

Bảng tổng hợp từ lệnh `python scripts/lab.py compare`:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 54.4 | 69.4 | 39.4 | 57.1 | 72.0 | 86.1 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.4 | 41.0 | 21.9 | 26.2 | 78.6 | 95.5 |
| exp14_smart_paste_f0 | 150+90+120 | 1600 | 640 | 0 | 73.8 | 81.5 | 66.1 | 75.4 | 74.8 | 98.8 |
| exp16_smart_hist_f4 | 180+90+120 | 1600 | 640 | 4 | 67.9 | 80.7 | 55.1 | 72.2 | 74.6 | 99.0 |
| exp11_mosaic_hist | 120+90+90 | 1200 | 640 | 0 | 63.6 | 78.1 | 49.1 | 67.5 | 69.7 | 97.8 |
| exp8_imgsz640 | 90+44+60 | 400 | 640 | 10 | 63.0 | 80.0 | 46.1 | 69.0 | 73.1 | 99.1 |
| exp9_iter1200 | 90+44+60 | 1200 | 640 | 10 | 63.0 | 81.9 | 44.0 | 71.4 | 73.2 | 95.5 |
| exp12_combo_freeze6 | 90+90+60 | 1200 | 640 | 6 | 62.3 | 81.1 | 43.5 | 69.0 | 69.6 | 99.9 |
| exp15_smart_paste_f6 | 180+90+60 | 1600 | 640 | 6 | 60.0 | 79.0 | 40.9 | 67.5 | 76.6 | 99.2 |
| exp10_unfreeze | 90+44+60 | 1200 | 640 | 0 | 58.3 | 78.7 | 37.9 | 66.7 | 76.4 | 97.3 |
| exp3_aug_simple | 30+90+0 | 400 | 480 | 10 | 57.8 | 75.6 | 40.1 | 61.1 | 66.4 | 99.2 |
| exp4_aug_mosaic | 30+90+0 | 400 | 480 | 10 | 56.4 | 73.0 | 39.7 | 61.1 | 70.6 | 97.8 |
| exp5_paste_real | 30+90+30 | 400 | 480 | 10 | 55.8 | 69.8 | 41.9 | 57.1 | 74.2 | 99.0 |
| exp7_real_weight_paste | 90+44+60 | 400 | 480 | 10 | 54.8 | 75.3 | 34.2 | 59.5 | 70.1 | 98.5 |
| exp13_hist_iter1600_f10 | 120+90+90 | 1600 | 640 | 10 | 53.0 | 77.2 | 28.7 | 68.3 | 75.4 | 98.5 |
| exp1_mix200 | 30+200+0 | 400 | 480 | 10 | 52.8 | 73.8 | 31.7 | 57.1 | 79.1 | 99.8 |
| exp2_mix90_clean | 30+90+0 | 400 | 480 | 10 | 52.1 | 71.6 | 32.6 | 56.3 | 77.2 | 99.0 |
| exp6_style_fda | 30+90+90 | 400 | 480 | 10 | 51.5 | 70.7 | 32.3 | 55.6 | 72.2 | 96.8 |

**Cấu hình được chọn**: **`exp14_smart_paste_f0`** (`experiments/exp14_smart_paste_f0.json`), đạt **AP50 thật = 73.8**, cải thiện **+19.4 điểm AP50** so với baseline `real_only` (`54.4`) và **+42.4 điểm AP50** so với `synth_only` (`31.4`). Cả hai lớp và cả hai chỉ số phát hiện đều tăng vượt trội: `car` tăng **+12.1 điểm** (`69.4 → 81.5`), `person` tăng **+26.7 điểm** (`39.4 → 66.1`), Recall tăng **+18.3 điểm** (`57.1 → 75.4`) và Precision tăng **+2.8 điểm** (`72.0 → 74.8`). Xu hướng đơn điệu theo độ mở khóa backbone ở 1600 bước (`freeze=10 → 6 → 4 → 0` cho `person` tăng lần lượt `28.7 → 40.9 → 55.1 → 66.1` và tổng AP50 tăng `53.0 → 60.0 → 67.9 → 73.8`) chứng minh rằng khi đã có đủ dữ liệu sạch đa dạng (90 ảnh synthetic ban ngày đổi màu `hist_synth`, `real=5`, `smart_paste` khớp ánh sáng/kích thước/che đầu và `mosaic=0.8` + `mixup=0.1` ở `imgsz=640`), việc mở khóa toàn bộ backbone giúp mô hình thích nghi thực sự với miền ảnh đường thật.

**Giới hạn của bằng chứng**: Toàn bộ 16 cấu hình đều được so sánh và tinh chỉnh lặp lại trên cùng một tập `test_real` công khai chỉ gồm 24 ảnh (103 `car` và 23 `person`). Với mẫu `person` rất nhỏ (chỉ 23 nhãn), việc nhận đúng hoặc trượt thêm 1–2 người đi bộ đã có thể làm dao động AP50 `person` 4–5 điểm và AP50 chung 2–3 điểm. Bên cạnh đó, mỗi cấu hình mới chỉ chạy với một giá trị `seed=0`, nên thứ hạng và biên độ cải thiện chịu một phần phương sai chọn mẫu ngẫu nhiên của synthetic, thứ tự batch và rủi ro hơi thiên về đặc thù 24 ảnh công khai. Một số tình huống khó trên tập chấm ẩn (như điều kiện ánh sáng ban đêm, mưa thật, hoặc góc camera khác) chưa xuất hiện trong 30 ảnh `real_train`, vì vậy mức cải thiện thực tế trên tập chấm riêng của Coach có thể chênh lệch vài điểm so với con số +19.4 đo trên `test_real`.
