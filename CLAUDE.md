# AfterẠ

Model audio đoán khách đã nói xong lượt hay chỉ ngập ngừng (end-of-turn), cho voice agent tiếng Việt. Đọc `PLAN.md` trước khi làm; làm từng task theo thứ tự, xong task nào thì đánh dấu trong bảng tiến độ ở cuối file đó.

Người dùng mới làm audio lần đầu. Khi xong một task, giải thích ngắn bằng tiếng Việt: đã làm gì, con số nghĩa là gì, bước sau là gì. Giữ thuật ngữ kỹ thuật bằng tiếng Anh.

## Luật không được phá

1. Dừng ở mỗi mục **NGƯỜI LÀM** và mỗi **CỔNG**. Không tự gán nhãn thay người, không tạo dữ liệu giả để đi tiếp.
2. Không mở, in hay tóm tắt `label_kit/dap_an_KHONG_MO_TRUOC.csv` theo từng mẫu trước khi người dùng gán xong.
3. Không dùng test để chọn model, ngưỡng hay hyperparameter. Test đã khóa thì chỉ chạy qua `after_a.final_eval`.
4. Mọi con số trong README phải sinh ra từ file trong `reports/`. Không gõ tay số, không đoán số.
5. Mỗi điểm quyết định chỉ được dùng âm thanh đến `t_end + 0,2` giây. Không để lọt âm thanh sau đó vào input.
6. Không commit âm thanh, trọng số, tên thật hay token.
7. Kết quả xấu vẫn ghi lại đầy đủ.

## Lệnh

- Cài: `uv sync`
- Test: `uv run pytest`
- Lint: `uv run ruff check . && uv run ruff format --check .`

Code dùng type hints. Chỉ thêm thư viện khi PLAN.md có ghi hoặc người dùng đồng ý.
