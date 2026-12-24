# Phép thử hướng A (khoảng 8 giờ, trong 1–2 ngày)

Đừng mở `dap_an_KHONG_MO_TRUOC.csv` trước khi gán xong.

1. Tải cả thư mục về máy, mở `gan_nhan.html` bằng Chrome. Trang chạy offline.
2. Nhập tên, đeo tai nghe, gán thử 10 mẫu cho quen rồi gán đủ 200. Phím 1 = xong, 2 = chưa, 3 = không chắc.
3. Bấm "Tải CSV".
4. Gửi `gan_nhan.html` cho một người nữa gán mẫu 1–100, không trao đổi đáp án trước. Không nhờ được ai thì chờ ít nhất 3 ngày, mở trang bằng tên khác và tự gán lại mẫu 1–100; khi đó phải ghi là "một người gán hai lần".
5. Chấm:

```bash
pip install numpy scikit-learn
python cham.py nhan_ban.csv nhan_nguoi_2.csv
```

| Chỉ số | Tiếp tục | Dừng |
| --- | --- | --- |
| Kappa hai người gán | >= 0,70 | < 0,60 |
| AUC Smart Turn v3.2 | <= 0,85 | >= 0,90 |
| Số người đồng ý gọi thu âm | >= 6 | < 4: không dừng, nhưng bỏ phần thu âm |
| Mức tăng khi train lớp cuối | CI nằm hẳn trên 0 | CI nằm hẳn dưới 0,02 |

Mức tăng thường sẽ báo "chưa đủ dữ liệu" với 200 mẫu. Khi đó quyết định theo ba dòng đầu.
Điểm model trong file đáp án đã tính sẵn; `head_loco` là điểm của lớp cuối train lại bằng nhãn tự động.

Âm thanh: DataHive, "Vietnamese Conversations (Sample)", CC BY 4.0,
https://huggingface.co/datasets/datahiveai/vietnamese-conversations-sample. Đã cắt đoạn, chuyển sang mono 16 kHz và chỉnh âm lượng.
