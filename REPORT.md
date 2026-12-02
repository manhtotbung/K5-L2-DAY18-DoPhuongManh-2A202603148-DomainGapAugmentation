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

Trước khi trộn dữ liệu, toàn bộ 448 ảnh trong `data/synth.csv` và 224 ảnh ban ngày được rà soát trực quan (tương đương công cụ `offline/synth.html`). Kết quả cho thấy hơn một nửa ảnh ban ngày có chiếc xe buýt CARLA chắn ngang đường (không nằm trong hai lớp cần phát hiện), một số ảnh bị lỗi kẹt tường (`train-s-04-0029`, `train-s-04-0048`), lỗi gán nắp ca-pô thành `car` (`mix-s-04-0023`, `train-s-03-0054`) hoặc có xe nền không gắn nhãn. Từ đó lập tệp `experiments/synth_exclude.txt` loại 130 ảnh ban ngày kém chất lượng, giữ lại **94 ảnh ban ngày đường thoáng** (`night=0`, gồm 112 `car` và 100 `person`) và **44 ảnh ban ngày trời quang** (`night=0, rain=0, fog=0`, gồm 54 `car` và 48 `person`). Toàn bộ thử nghiệm dưới đây được chạy lần lượt theo nguyên tắc đổi từng yếu tố trước khi kết hợp:

1. **`exp1_mix200` (AP50 thật: 52.8; car 73.8, person 31.7)**: Giả thuyết rằng trộn 200 ảnh synthetic ngẫu nhiên (chưa lọc) với `real=1` sẽ cải thiện cả hai lớp so với `real_only` (`54.4`). Kết quả `car` tăng từ `69.4` lên `73.8`, nhưng `person` tụt mạnh từ `39.4` xuống `31.7` do tỷ lệ ảnh thật bị pha loãng còn 13% và ảnh synthetic chứa nhiều cảnh đêm/mưa/xe buýt chắn đường. Quyết định: lọc bỏ ảnh đêm và danh sách `synth_exclude.txt`, đồng thời giảm lượng synthetic.
2. **`exp2_mix90_clean` (AP50 thật: 52.1; car 71.6, person 32.6)**: Giữ nguyên `real=1` nhưng lọc `night=0` + `experiments/synth_exclude.txt` và giảm `synth.count` từ 200 xuống 90 ảnh sạch. Kết quả `person` nhích nhẹ lên `32.6` nhưng tổng AP50 vẫn thấp hơn `real_only` vì không có augmentation nên mô hình vẫn phân tách hai miền thật/ảo thay vì tổng quát hóa đặc trưng chung. Quyết định: bật riêng augmentation đơn giản để đo tác động độc lập.
3. **`exp3_aug_simple` (AP50 thật: 57.8; car 75.6, person 40.1)**: Giữ nguyên tập `30+90` của `exp2`, chỉ bật augmentation đơn giản (`fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4`, `translate=0.1`, `scale=0.5`). AP50 thật tăng vọt **+5.7 điểm** so với `exp2` và vượt `real_only` **+3.4 điểm** (cả `car` và `person` đều tăng). Tuy nhiên khi soi `results/exp3_aug_simple_batch.jpg` (ô `r051.jpg`, `r056.jpg`), mức `scale=0.5` khiến nhiều ảnh bị thu nhỏ sâu trong khung viền xám, làm vật thể vốn nhỏ bị co lại quá mức. Quyết định: thử thêm augmentation nâng cao ghép ảnh và sau đó hạ `scale`.
4. **`exp4_aug_mosaic` (AP50 thật: 56.4; car 73.0, person 39.7)**: Từ `exp3`, bật thêm `mosaic=1.0` và `mixup=0.15` ở 400 bước. Precision tăng từ `66.4` lên `70.6`, nhưng AP50 tổng giảm nhẹ xuống `56.4` vì chỉ có 400 bước (~22 epoch) là quá ngắn để mô hình hội tụ dưới mosaic + mixup mạnh. Quyết định: thử hai nhánh augmentation nâng cao offline trên cùng nền `exp4`.
5. **`exp5_paste_real` (AP50 thật: 55.8; car 69.8, person 41.9)**: Thêm `offline` (`copies=1`, `apply_to="real"`, `paste_car=2`, `paste_person=3`). Khi soi `results/exp5_paste_real_augmented.jpg`, người đi bộ dán lên nền đường thật (`r045.jpg`, `r055.jpg`) hòa hợp phối cảnh khá tự nhiên và giữ nguyên độ khớp box, đẩy `person` lên mức cao nhất đợt 1 (**41.9**, Precision `74.2`); ngược lại, các xe cắt dán trông hơi sáng mờ và kéo `car` xuống `69.8`. Quyết định: ở đợt sau chỉ dán `paste_person` (hoặc giữ `paste_car` tối thiểu).
6. **`exp6_style_fda` (AP50 thật: 51.5; car 70.7, person 32.3)**: Thêm bản sao `offline` dùng đổi phong cách `style="fda"` trên 90 ảnh synthetic. Kết quả tụt xuống thấp nhất (`51.5`). Soi trực tiếp `results/exp6_style_fda_augmented.jpg` chỉ rõ nguyên nhân: FDA thay biên độ tần số thấp tạo ra các quầng màu cầu vồng rất rõ trên bầu trời và mặt đường, đồng thời tăng tổng số ảnh synthetic lên 180 (chiếm 86% tập train) làm át tín hiệu ảnh thật. Quyết định: bỏ FDA, chuyển sang tăng trọng số ảnh thật và thử `hist`.
7. **`exp7_real_weight_paste` (AP50 thật: 54.8; car 75.3, person 34.2)**: Tăng lặp ảnh thật `real=3` (90 lượt), siết tập synthetic xuống 44 ảnh trời quang (`night=0, rain=0, fog=0, exclude`), tạo 2 bản sao dán `paste_person=4` lên nền thật (ảnh soát `results/exp7_real_weight_paste_augmented.jpg` cho thấy bố cục người đi bộ gọn và box đúng), hạ `scale=0.3` để tránh co nhỏ ảnh. `car` giữ vững `75.3`, nhưng ở `imgsz=480` và `400` bước (chỉ 16 epoch trên 194 ảnh) mô hình chưa hội tụ đủ cho lớp `person`. Quyết định: nâng độ phân giải lên `imgsz=640` để giải quyết lỗi bỏ sót vật thể nhỏ thấy trong `*_misses.jpg`.
8. **`exp8_imgsz640` (AP50 thật: 63.0; car 80.0, person 46.1)**: Giữ y hệt `exp7`, chỉ đổi `imgsz` từ `480` lên `640`. Đây là bước nhảy lớn nhất toàn chuỗi thử nghiệm: AP50 thật tăng **+8.2 điểm** (từ `54.8` lên `63.0`), `car` chạm `80.0`, `person` nhảy lên `46.1`, Recall tăng gần 10 điểm lên `69.0`. Soi `results/exp8_imgsz640_augmented.jpg` và `exp8_imgsz640_misses.jpg` cho thấy nhiều xe và người ở xa trong `r011.jpg`, `r020.jpg`, `r028.jpg` đã được phát hiện rõ ràng hơn nhờ bản đồ đặc trưng độ phân giải cao hơn. Quyết định: tăng số bước train lên `1200` để kiểm tra khả năng hội tụ sâu hơn.
9. **`exp9_iter1200` (AP50 thật: 63.0; car 81.9, person 44.0)**: Từ `exp8`, chỉ tăng `iterations` từ `400` lên `1200`. AP50 `car` đạt đỉnh toàn bảng (**81.9**) và Recall đạt cao nhất (**71.4**, Precision `73.2`), nhưng `person` giảm nhẹ xuống `44.0` do giữ cứng `freeze=10` khi lặp nhiều vòng dễ hơi quá khớp vào đặc trưng của các bản sao dán `paste_person`. Quyết định: thử mở khóa backbone (`freeze=0`).
10. **`exp10_unfreeze` (AP50 thật: 58.3; car 78.7, person 37.9)**: Từ `exp9`, chỉ đổi `freeze` từ `10` về `0` trên cùng tập 44 ảnh synthetic + 60 ảnh dán `paste_person`. Kết quả giảm xuống `58.3`, cho thấy khi mở toàn bộ trọng số trên tập ít nền đa dạng (chỉ 44 ảnh synthetic và không bật `mosaic`), backbone dễ quá khớp vào đường viền nhân tạo của vật dán. Quyết định: muốn mở `freeze=0` hiệu quả cần tăng đa dạng bối cảnh bằng 90 ảnh synthetic + `mosaic` và chuyển phong cách bằng `hist` thay cho FDA.
11. **`exp11_mosaic_hist` (AP50 thật: 63.6; car 78.1, person 49.1)**: Kết hợp `real=4` (120 lượt ảnh thật), 90 ảnh synthetic sạch ban ngày, 1 bản sao `offline` dùng `style="hist"` trên ảnh synthetic, bật `mosaic=0.8` cùng augmentation hình học/màu vừa phải (`scale=0.35`, `fliplr=0.5`, HSV), `imgsz=640`, `iterations=1200` và `freeze=0`. Soi `results/exp11_mosaic_hist_augmented.jpg` cho thấy histogram matching khác hẳn FDA: ảnh CARLA xám mờ được chuyển sang độ tương phản cao, bầu trời xanh và mặt đường sẫm gần sát ảnh thật mà không hề có quầng nhiễu màu. Trên `results/exp11_mosaic_hist_batch.jpg`, các mảnh ghép mosaic giữa ảnh thật và ảnh synthetic đổi màu giữ được vật thể sắc nét và box ôm sát. Kết quả đạt **63.6 AP50** (cao nhất toàn bảng), trong đó `person` nhảy vọt lên **49.1** (+9.7 so với `real_only`).
12. **`exp12_combo_freeze6` (AP50 thật: 62.3; car 81.1, person 43.5)**: Thử phương án trung gian `freeze=6` trên 90 ảnh synthetic sạch, `real=3`, 2 bản sao dán vật thể + biến đổi sáng/tương phản trên nền thật và `mosaic=0.5`. Ảnh batch `results/exp12_combo_freeze6_batch.jpg` cho thấy chất lượng box ổn định và `car` đạt rất cao (`81.1`), nhưng `person` (`43.5`) và tổng AP50 (`62.3`) vẫn thấp hơn `exp11_mosaic_hist`.

## 4. Kết quả và kết luận

Bảng tổng hợp từ lệnh `python scripts/lab.py compare`:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 54.4 | 69.4 | 39.4 | 57.1 | 72.0 | 86.1 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.4 | 41.0 | 21.9 | 26.2 | 78.6 | 95.5 |
| exp11_mosaic_hist | 120+90+90 | 1200 | 640 | 0 | 63.6 | 78.1 | 49.1 | 67.5 | 69.7 | 97.8 |
| exp8_imgsz640 | 90+44+60 | 400 | 640 | 10 | 63.0 | 80.0 | 46.1 | 69.0 | 73.1 | 99.1 |
| exp9_iter1200 | 90+44+60 | 1200 | 640 | 10 | 63.0 | 81.9 | 44.0 | 71.4 | 73.2 | 95.5 |
| exp12_combo_freeze6 | 90+90+60 | 1200 | 640 | 6 | 62.3 | 81.1 | 43.5 | 69.0 | 69.6 | 99.9 |
| exp10_unfreeze | 90+44+60 | 1200 | 640 | 0 | 58.3 | 78.7 | 37.9 | 66.7 | 76.4 | 97.3 |
| exp3_aug_simple | 30+90+0 | 400 | 480 | 10 | 57.8 | 75.6 | 40.1 | 61.1 | 66.4 | 99.2 |
| exp4_aug_mosaic | 30+90+0 | 400 | 480 | 10 | 56.4 | 73.0 | 39.7 | 61.1 | 70.6 | 97.8 |
| exp5_paste_real | 30+90+30 | 400 | 480 | 10 | 55.8 | 69.8 | 41.9 | 57.1 | 74.2 | 99.0 |
| exp7_real_weight_paste | 90+44+60 | 400 | 480 | 10 | 54.8 | 75.3 | 34.2 | 59.5 | 70.1 | 98.5 |
| exp1_mix200 | 30+200+0 | 400 | 480 | 10 | 52.8 | 73.8 | 31.7 | 57.1 | 79.1 | 99.8 |
| exp2_mix90_clean | 30+90+0 | 400 | 480 | 10 | 52.1 | 71.6 | 32.6 | 56.3 | 77.2 | 99.0 |
| exp6_style_fda | 30+90+90 | 400 | 480 | 10 | 51.5 | 70.7 | 32.3 | 55.6 | 72.2 | 96.8 |

**Cấu hình được chọn**: **`exp11_mosaic_hist`** (`experiments/exp11_mosaic_hist.json`), đạt **AP50 thật = 63.6**, cải thiện **+9.2 điểm AP50** so với baseline `real_only` (`54.4`) và **+32.2 điểm AP50** so với `synth_only` (`31.4`). Mức tăng đến đồng đều ở cả hai lớp: `car` tăng +8.7 điểm (`69.4 → 78.1`), `person` tăng +9.7 điểm (`39.4 → 49.1`) và Recall tăng +10.4 điểm (`57.1 → 67.5`). Chuỗi thực nghiệm chứng minh bốn yếu tố quyết định khi khai thác dữ liệu mô phỏng: (1) lọc bỏ ảnh synthetic lệch bối cảnh và nhiễu xe buýt thay vì trộn ồ ạt, (2) giữ tỷ trọng ảnh thật đủ lớn (`real=4`), (3) thu hẹp domain gap màu sắc bằng histogram matching (`hist`) kết hợp `mosaic` + augmentation hình học/màu thay cho FDA dễ tạo quầng nhiễu, và (4) tăng độ phân giải lên `imgsz=640` với số bước huấn luyện đủ lớn (`1200`) để phát hiện tốt các vật thể nhỏ ở xa.

**Giới hạn của bằng chứng**: Toàn bộ 12 cấu hình đều được so sánh và chọn lọc lặp đi lặp lại trên cùng một tập `test_real` rất nhỏ (chỉ 24 ảnh với 103 `car` và 23 `person`). Với chỉ 23 nhãn `person`, việc phát hiện đúng hoặc trượt thêm 1–2 người đi bộ đã có thể làm dao động AP50 của lớp `person` tới 4–5 điểm và làm lệch AP50 chung 2–3 điểm. Do đó, thứ hạng sát nhau giữa các cấu hình dẫn đầu (`exp11_mosaic_hist` 63.6 so với `exp8_imgsz640` 63.0 hay `exp9_iter1200` 63.0) chịu ảnh hưởng một phần của phương sai chọn mẫu, seed huấn luyện (`seed=0`) và rủi ro chọn cấu hình hơi thiên về 24 ảnh công khai. Trên tập chấm riêng độc lập của Coach, chênh lệch thực tế có thể khác vài điểm so với con số đo trên `test_real`, và việc kiểm chứng thêm qua nhiều seed khác nhau hoặc tách tập validation riêng sẽ giúp kết luận vững chắc hơn.
