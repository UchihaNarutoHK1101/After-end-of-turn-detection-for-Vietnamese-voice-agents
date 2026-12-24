# Baseline trên nhãn tự động

File này do `after_a.baseline` sinh ra, đừng sửa tay.

**Nhãn ở đây là nhãn tự động**, suy ra từ việc ai nói tiếp theo, chưa có người nghe lại.
Ngưỡng được chọn trên chính dữ liệu này nên thời gian chờ là con số lạc quan.

- Dữ liệu: DataHive, 8 cuộc, 2216 điểm quyết định
  (600 nhãn 1 "xong", 1616 nhãn 0 "chưa").
- AUC của Smart Turn v3.2: **0.586**, CI 95% [0.563, 0.617].
  0,5 là đoán mò, 1,0 là phân biệt hoàn hảo.

## Thời gian chờ ngắn nhất theo mức cắt lời cho phép

| Cắt lời tối đa | Timeout | Smart Turn v3.2 | Smart Turn nhanh hơn | Cấu hình |
| --- | --- | --- | --- | --- |
| 10% | 3.20 s [1.95, 4.20] | 3.20 s [1.94, 4.20] | +0.00 s [0.00, 0.08], chưa kết luận được | T = 3.20 s; theta = 0.989, T = 3.20 s |
| 20% | 1.85 s [1.25, 2.45] | 1.82 s [1.24, 2.39] | +0.03 s [0.00, 0.09], chưa kết luận được | T = 1.85 s; theta = 0.981, T = 1.90 s |

CI 95% trong ngoặc vuông: bootstrap theo cuộc, 2000 lần, mỗi lần chọn lại ngưỡng.
Smart Turn được phép chọn cả cấu hình "không bao giờ nói sớm", tức là timeout thuần, nên cột
"nhanh hơn" không thể âm. CI chạm 0 nghĩa là chưa thấy lợi ích rõ ràng.

![Đường đánh đổi](baseline_auto.png)

## AUC từng cuộc

| Cuộc | Số điểm | AUC |
| --- | --- | --- |
| vi_000001 | 127 | 0.598 |
| vi_000002 | 360 | 0.564 |
| vi_000003 | 225 | 0.525 |
| vi_000004 | 395 | 0.601 |
| vi_000005 | 178 | 0.562 |
| vi_000006 | 200 | 0.673 |
| vi_000007 | 524 | 0.565 |
| vi_000008 | 207 | 0.615 |
