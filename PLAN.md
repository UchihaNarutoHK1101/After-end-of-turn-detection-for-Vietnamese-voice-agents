# PLAN: AfterẠ

Phát hiện khách đã nói xong lượt (end-of-turn, viết tắt EOT) cho voice agent tiếng Việt. Một người làm, 60 giờ trong 4 tuần, laptop RTX 4060 8 GB.

**Sản phẩm cuối:** một benchmark trên hội thoại tiếng Việt thật, một model audio nhỏ đã fine-tune, và demo micro trực tiếp so AfterẠ với timeout.

**Không làm:** Docker, LLM, RAG, ASR streaming, huấn luyện từ số 0, giao diện web nhiều trang.

File này thay cho phần thí nghiệm E1–E3 của plan cũ. Số giờ và ngưỡng là ước lượng, không phải chuẩn ngành.

## 1. Những gì đã biết

Các số này đã được đo, code nằm trong `reference/`. Nhãn của hội thoại thật là **nhãn tự động, chưa có người nghe**.

| Điều đã đo | Kết quả |
| --- | --- |
| Smart Turn v3.2-gpu trên test tiếng Việt chính thức (1.004 mẫu, đều là giọng tổng hợp) | Đúng 82,47%, AUC 0,907 |
| Cùng model trên hội thoại thật (DataHive, 8 cuộc, 2.216 điểm) | AUC 0,585 |
| Thêm logistic regression trên feature của Smart Turn, leave-one-conversation-out | AUC 0,646, tốt hơn ở 7/8 cuộc |
| Bộ 200 mẫu gán nhãn: chờ trung bình khi cắt lời tối đa 20% | Timeout 2,15 giây, Smart Turn 1,94 giây (ngưỡng chọn ngay trên 200 mẫu này) |
| Nén MP3 và chỉnh âm lượng | Smart Turn đổi quyết định ở 11% trong 200 mẫu |
| Chuyển trọng số ONNX fp32 sang PyTorch bằng `port_smart_turn.py` | Lệch tối đa 7e-6 trên 200 mẫu thật |
| Train thử 25 bước trên 32 mẫu, ở cả ba mức mở encoder | Loss giảm từ 1,06 xuống 0,13 / 0,007 / 0,007; xuất ONNX lại khớp |

Hệ quả: train được **bắt đầu từ chính Smart Turn**, không phải làm lại từ Whisper.

## 2. Hệ thống

```
micro 16 kHz -> VAD (Silero) -> im 200 ms? -> model nghe tối đa 8 s cuối -> P(xong)
                                                 P >= theta     -> trả lời ngay
                                                 P <  theta     -> chờ; nói tiếp thì quay lại đầu,
                                                                  im quá T giây thì trả lời
```

- **Điểm quyết định:** thời điểm `t_end` một đoạn nói kết thúc, sau đó im ít nhất 200 ms.
- **Input:** mono 16 kHz, từ đầu lượt nói đến `t_end + 0,2 s`, tối đa 8 giây cuối, **đệm số 0 ở đầu** cho đủ 128.000 mẫu (giống code gốc của Smart Turn), rồi qua `WhisperFeatureExtractor(chunk_length=8)` với `do_normalize=True`. Kết quả có shape `(80, 800)`.
- **Nhãn:** 1 = xong, trợ lý nên nói; 0 = chưa, nên chờ.
- **Model:** encoder Whisper Tiny + attention pooling + MLP, khoảng 8 triệu tham số (`src/after_a/model.py`).

## 3. Tech stack

| Việc | Dùng | Ghi chú |
| --- | --- | --- |
| Môi trường | Python 3.13, `uv` | Khóa phiên bản bằng `uv.lock` |
| Train | `torch` 2.16, `transformers` 5.27 | Training loop PyTorch thường, không dùng `Trainer` |
| Âm thanh | `soundfile`, `ffmpeg` (chương trình ngoài) | Không cần `torchaudio`, `torchcodec` |
| VAD | Silero VAD bản ONNX | Gọi qua `onnxruntime`, xem `reference/vad.py` |
| Chạy model | `onnx` 1.24, `onnxscript` 0.7, `onnxruntime` 1.32 | CPU |
| Dữ liệu, đo | `numpy`, `pyarrow`, `scikit-learn` 1.10, `matplotlib`, `huggingface_hub` | Manifest là JSONL |
| Demo | `sounddevice`, `rich` | Hiện trong terminal |
| Chất lượng code | `pytest`, `ruff` | |
| Theo dõi thí nghiệm | File JSON trong `runs/` | Không cần W&B |

Bộ `torch` 2.16.0, `transformers` 5.27.1, `onnx` 1.24.0, `onnxruntime` 1.32.0, `onnxscript` 0.7.2, `numpy` 2.5.5, `scikit-learn` 1.10.0 trên Python 3.13 đã chạy thử được trên Linux, **chỉ bằng CPU**. Chưa thử trên Windows hay RTX 4060. Khi cài, làm theo trang cài đặt chính thức của PyTorch cho đúng hệ điều hành và kiểm tra `torch.cuda.is_available()`.

## 4. Folder structure

`[có]` là đã nằm trong bộ khởi đầu, phần còn lại do Claude Code tạo.

```
after-a/
├── CLAUDE.md                     [có] luật làm việc
├── PLAN.md                       [có]
├── THIRD_PARTY.md                [có] giấy phép
├── README.md                     viết ở T10
├── pyproject.toml
├── configs/
│   ├── e1_head.json
│   ├── e2_last2.json
│   ├── e3_full.json
│   ├── e4_whisper_tiny.json
│   └── e4_phowhisper_tiny.json
├── src/after_a/
│   ├── model.py                  [có] EotModel, set_trainable()
│   ├── port_smart_turn.py        [có] ONNX -> PyTorch
│   ├── audio.py                  đọc file, resample, cắt cửa sổ 8 s, mel
│   ├── vad.py                    Silero -> danh sách đoạn nói
│   ├── points.py                 đoạn nói hai kênh -> điểm quyết định + nhãn tự động
│   ├── manifest.py               đọc, ghi, kiểm tra manifest
│   ├── splits.py                 chia dữ liệu, khóa test bằng SHA-256
│   ├── augment.py                đổi âm lượng, nhiễu, nén
│   ├── policy.py                 (P, theta, T) -> cắt lời hay không, chờ bao lâu
│   ├── metrics.py                AUC, đường đánh đổi, bootstrap
│   ├── predict.py                chạy một model ONNX trên manifest
│   ├── fetch.py                  tải model và DataHive, khóa phiên bản
│   ├── baseline.py               sinh reports/baseline_auto.*
│   ├── train.py
│   ├── export.py                 PyTorch -> ONNX, kiểm tra khớp
│   ├── final_eval.py             nơi duy nhất được đọc nhãn test
│   └── make_label_page.py        tạo trang gán nhãn như label_kit/gan_nhan.html
├── demo/live.py
├── tests/
├── reference/                    [có] script nghiên cứu cũ, chỉ để tham khảo
├── label_kit/                    [có] trang gán 200 mẫu + cham.py
├── docs/
│   ├── recording.md              cách thu, kịch bản, mẫu xin phép
│   └── labeling.md               quy tắc gán nhãn
├── reports/                      bảng, hình, lỗi; được commit
├── data/                         không commit
│   ├── raw/{datahive,recorded,synthetic}/
│   ├── manifests/
│   └── labels/
├── models/                       không commit
└── runs/                         không commit
```

### Manifest

Mỗi dòng JSONL là một điểm quyết định:

```json
{"id": "rec03-0-00412", "source": "recorded", "conversation": "rec03", "speaker": "p03",
 "audio": "data/raw/recorded/rec03_partner.wav", "channel": 0,
 "start_s": 34.02, "t_end_s": 41.20, "gap_s": 0.84,
 "auto_label": 0, "human_label": null, "split": "test"}
```

- `source`: `datahive`, `recorded` hoặc `synthetic`. Với `synthetic`, `gap_s` là `null` và nhãn lấy từ cột `endpoint_bool`.
- `gap_s`: từ `t_end_s` đến lúc chính người đó nói tiếp (nhãn 0) hoặc đến lúc bên kia bắt đầu nói (nhãn 1).
- `speaker`: mã, không ghi tên thật. DataHive không cho biết ai nói trong cuộc nào, nên để `unknown`.

## 5. Dữ liệu và cách chia

| Nguồn | Dùng cho | Giới hạn |
| --- | --- | --- |
| DataHive, 8 cuộc, khoảng 3 giờ 27 phút | Train và validation, chia theo cuộc | 8 người nói lặp lại giữa các cuộc, nên validation lạc quan |
| 7.991 mẫu tiếng Việt trong Smart Turn train v3.2 | Train cho E4 | 100% giọng tổng hợp. Bộ gốc khoảng 41 GB: xử lý từng file parquet, giữ `language == "vie"`, xóa file gốc rồi mới tải tiếp |
| Tự thu, 6–8 người | **Test** | Chỉ chấm giọng của người được gọi |
| Giọng của chính bạn trong các cuộc tự thu | Train, tùy chọn | Không bao giờ vào test |

**Cách thu khi làm một mình.** Bạn gọi từng người khoảng 12 phút và đeo tai nghe. OBS ghi micro của bạn và âm thanh cuộc gọi thành hai track riêng, nên người kia không phải cài hay thu gì. Cách này chưa được thử: phải làm một cuộc 5 phút trước và kiểm tra track của người kia không lẫn giọng bạn.

- Ước lượng khoảng 30 phút mỗi người, kể cả hẹn và kiểm tra file. Tám người là khoảng 4 giờ.
- Tám cuộc 12 phút có thể cho khoảng 500 điểm, tính theo mật độ của DataHive. Con số thật có thể khác.
- Xin phép **trước khi bấm ghi**: thu để làm gì, giữ ở đâu, có được công bố âm thanh không, có thể rút lại lúc nào.
- Chỉ đưa tình huống (đặt bàn, đổi lịch khám, hỏi đơn hàng), không đưa lời thoại. Dặn không nói thông tin thật như số thẻ hay địa chỉ.

## 6. Cách đo

**Policy:** nếu `P >= theta` thì trả lời ở 200 ms sau `t_end`; nếu không thì trả lời khi im đủ `T` giây.

| Số đo | Cách tính |
| --- | --- |
| Tỉ lệ cắt lời | Trong các điểm nhãn 0: tỉ lệ có `P >= theta` hoặc `gap_s > T` |
| Thời gian chờ | Trong các điểm nhãn 1: trung bình của 0,2 s nếu `P >= theta`, ngược lại `T`. Đây là độ trễ do quyết định, chưa tính ASR hay TTS |
| **Số chính** | Thời gian chờ khi tỉ lệ cắt lời không quá 10% và 20% |
| AUC | Phụ, để so model không phụ thuộc ngưỡng |
| CPU | p50 và p95 của mel + model, 1 thread, 200 lần chạy sau 20 lần khởi động |

- `theta` và `T` chọn trên validation rồi **giữ nguyên** khi chạy test. Trên test vẫn báo tỉ lệ cắt lời thực tế, dù vượt mức nhắm tới.
- Khoảng tin cậy 95%: bootstrap theo **người nói** (test) hoặc theo **cuộc** (validation), 2.000 lần. So hai model thì bootstrap hiệu số trên cùng mẫu.
- Với 6–8 người, khoảng tin cậy sẽ rộng. Nếu khoảng của hiệu số chứa 0 thì viết "chưa kết luận được", không viết "tốt hơn".

**Baseline:** timeout thuần (quét `T` từ 0,2 đến 9 giây) và Smart Turn v3.2-gpu nguyên bản.

## 7. Thí nghiệm

| Tên | Khởi tạo | Phần được train | Dữ liệu train | Trả lời câu hỏi |
| --- | --- | --- | --- | --- |
| E1 | Smart Turn | Head | DataHive | Chỉ sửa phần cuối có đủ không? |
| E2 | Smart Turn | Head + 2 layer cuối của encoder | DataHive | Mở thêm có lợi không? |
| E3 | Smart Turn | Toàn bộ | DataHive | Mở hết có bị overfit không? |
| E4a | Whisper Tiny, head mới | Toàn bộ | Tổng hợp + DataHive | Mốc so sánh cho E4b |
| E4b | PhoWhisper Tiny, head mới | Toàn bộ | Tổng hợp + DataHive | Encoder tiếng Việt có hơn encoder đa ngữ không? |

E4a và E4b phải giống hệt nhau, trừ encoder. PhoWhisper Tiny yêu cầu đăng nhập Hugging Face và nhận quyền truy cập trước khi tải.

**Validation:** 4 fold, mỗi fold giữ lại 2 cuộc: (1, 2), (3, 4), (5, 6), (7, 8). Gộp dự đoán ngoài fold để tính số đo. Sau khi chọn cấu hình, train lại trên cả 8 cuộc với số epoch bằng trung vị epoch tốt nhất của 4 fold.

**Cấu hình khởi đầu:** AdamW, weight decay 0,01, batch 32, mixed precision, tối đa 10 epoch, early stopping sau 3 epoch theo loss validation. Learning rate 1e-3 cho head; 5e-5 cho encoder. Loss `BCEWithLogitsLoss` có `pos_weight` tính một lần từ tập train. Seed 0; cấu hình thắng chạy thêm seed 1 và 2. Mỗi thí nghiệm thử tối đa 3 bộ hyperparameter và ghi lại tất cả.

**Augmentation**, chỉ trên train và thực hiện trước khi tính mel: âm lượng ±12 dB, nhiễu nền SNR 10–30 dB, nén MP3 hoặc Opus với xác suất 0,3 (tạo sẵn để khỏi nén lúc train). Không cắt, không kéo dài khoảng im cuối.

## 8. Các task

Mỗi task là một nhánh và một commit gọn. "Xong khi" phải kiểm tra bằng lệnh.

### T0. Dựng repo (Claude Code, 1 giờ)

- `git init`, `pyproject.toml` cho package `after_a` theo src layout, cài thư viện, `ruff`, `pytest`.
- Kiểm tra `ffmpeg` và GPU. Không có GPU thì báo người dùng, vẫn làm tiếp T1–T4 bằng CPU.

**Xong khi:** `uv run pytest` chạy được và in ra tên GPU.

### T1. Nạp Smart Turn (Claude Code, 1 giờ)

- Tải `smart-turn-v3.2-gpu.onnx` từ `pipecat-ai/smart-turn-v3`, chạy `port_smart_turn.py`.
- Viết test cho `set_trainable(0)`, `(2)`, `(-1)`: số tham số được train lần lượt là 214.402, 3.763.330 và 7.846.786.

**Xong khi:** script in `missing [] unexpected []` và sai số dưới 1e-3.

### T2. Điểm quyết định (Claude Code, 2 giờ)

- Viết `audio.py`, `vad.py`, `points.py`, `manifest.py` từ `reference/vad.py` và `reference/pilot.py`. Giữ nguyên quy tắc và tham số; tách thành hàm nhỏ có test.
- Test bằng đoạn nói tự đặt: ngập ngừng, chuyển lượt, chồng tiếng, tiếng "ừ" ngắn của bên kia, đoạn nói quá ngắn. Thêm test rằng thay đổi âm thanh sau `t_end + 0,2 s` không làm đổi input.

**Xong khi:** DataHive cho đúng 2.216 điểm, gồm 600 nhãn 1 và 1.616 nhãn 0.

### T3. Đo baseline (Claude Code, 2 giờ)

- Viết `policy.py`, `metrics.py`, `predict.py`. Test policy bằng ví dụ tính tay.

**Xong khi:** `reports/baseline_auto.md` ra lại AUC 0,585 ± 0,005 cho Smart Turn trên nhãn tự động, kèm hình đường đánh đổi.

### T4. NGƯỜI LÀM: gán 200 mẫu (khoảng 5 giờ, làm song song với T0–T3)

1. Mở `label_kit/gan_nhan.html`, gán đủ 200 mẫu (2 giờ).
2. Nhờ người thứ hai gán mẫu 1–100. Không có ai thì đợi ít nhất 3 ngày rồi tự gán lại bằng tên khác; khi đó ghi rõ là một người gán hai lần, không gọi là đồng thuận giữa hai người.
3. Thu thử một cuộc 5 phút bằng OBS và hỏi xem ai chịu gọi (2 giờ).
4. Chạy `uv run python label_kit/cham.py nhan_ban.csv nhan_nguoi_2.csv`, nghe lại các mẫu bất đồng (1 giờ).

### CỔNG 1. Có làm tiếp không?

| Chỉ số | Làm tiếp | Ở giữa | Dừng |
| --- | --- | --- | --- |
| Kappa | ≥ 0,70 | 0,60–0,70: viết lại `docs/labeling.md`, gán lại 50 mẫu | < 0,60 |
| AUC Smart Turn trên nhãn người | ≤ 0,85 | 0,85–0,90: chỉ làm benchmark và E1 | ≥ 0,90 |
| Người chịu gọi thu âm | ≥ 6 | 4–5: vẫn làm, ghi kết luận yếu hơn | < 4: không dừng, bỏ T5, xem mục 9 |

Nếu `cham.py` báo mức tăng "chưa đủ dữ liệu" thì bỏ qua dòng đó. Claude Code trình bày kết quả, **người dùng quyết định**.

Nếu nhãn tự động khớp nhãn người dưới 85% ở một trong hai lớp, sửa quy tắc trong `points.py` trước khi train.

### T5. NGƯỜI LÀM: thu và gán test (khoảng 9 giờ)

- Claude Code viết trước `docs/recording.md`, `docs/labeling.md` và `make_label_page.py`.
- Thu 6–8 người. Chạy pipeline, lấy điểm của người được gọi, trộn thứ tự, gán hết bằng trang mới. Trang không được hiện nhãn tự động hay điểm của model.
- Gán lại 100 mẫu để báo độ nhất quán. Bỏ mẫu "không chắc" khỏi test nhưng ghi số lượng.

### T6. Khóa test (Claude Code, 1 giờ)

- Ghi manifest test và file SHA-256 vào `data/manifests/`, commit riêng file SHA-256.
- `final_eval.py` từ chối chạy nếu mã không khớp, và ghi nhật ký mỗi lần chạy vào `reports/test_runs.jsonl`.
- Test tự động: không có `conversation` hay `speaker` nào của test nằm trong train.

**CỔNG 2:** người dùng xác nhận bộ test trước khi train.

### T7. Train E1–E3 (Claude Code viết, chạy trên máy người dùng, 7 giờ)

- Làm thứ tự: overfit 32 mẫu, 1 fold, rồi mới đủ 4 fold. Overfit 32 mẫu không được thì dừng và tìm lỗi.
- Hết VRAM thì giảm batch xuống 16.
- Mỗi run ghi config, seed, git commit, loss từng epoch và dự đoán ngoài fold.

**Xong khi:** `reports/validation.md` có timeout, Smart Turn, E1, E2, E3 cùng khoảng tin cậy.

### T8. E4 và phân tích lỗi (6 giờ)

- Chạy E4a, E4b.
- **NGƯỜI LÀM:** nghe 100 lỗi trên validation và xếp loại: từ đệm ("ờ", "ừm"), kéo dài âm cuối, câu có vẻ đủ nghĩa nhưng còn tiếp, trả lời rất ngắn, tiểu từ cuối câu ("ạ", "nhé"), nhiễu, nhãn sai. Claude Code tạo trang nghe và bảng tổng hợp.
- Chọn một cấu hình theo **thời gian chờ ở mức cắt lời 20% trên validation**. Hòa nhau thì chọn cấu hình ít tham số được train hơn.

**CỔNG 3:** ghi cấu hình, `theta` và `T` đã chọn vào `reports/decision.md` trước khi mở test.

### T9. Chạy test một lần và xuất model (Claude Code, 3 giờ)

- Train lại trên cả 8 cuộc, xuất ONNX fp32, kiểm tra lệch dưới 1e-4 so với PyTorch.
- Chạy `final_eval.py` với timeout, Smart Turn và model đã chọn. **Không quay lại sửa model sau bước này.**
- Đo CPU. Chỉ thử int8 nếu p95 trên 150 ms.

### T10. Demo và viết lại (9 giờ)

- `demo/live.py`: micro, VAD, hai dòng song song trong terminal (timeout và AfterẠ), hiện P(xong), thời gian chờ và ai đã cắt lời. AfterẠ quyết định xong thì phát một câu "Dạ" thu sẵn. Phải đeo tai nghe để micro không nghe lại tiếng demo. Audio callback chỉ đẩy dữ liệu vào queue, model chạy ở thread khác.
- Thêm `--file input.wav` để demo lại được khi micro hỏng.
- README: vấn đề, một GIF, bảng kết quả, cách chạy lại, giới hạn. Model card ghi dữ liệu, cách gán nhãn, trường hợp không nên dùng.
- **NGƯỜI LÀM:** quay video 2 phút và tự trả lời được năm câu ở mục 10.

**Xong khi:** clone vào thư mục mới, làm theo README thì ra lại bảng số từ file dự đoán đã commit, và demo chạy được.

## 9. Lịch và cách cắt bớt

| Tuần | Task | Giờ |
| --- | --- | --- |
| 1 | T0–T4, Cổng 1, viết hướng dẫn thu và hẹn người (4 giờ) | 15 |
| 2 | T5, T6, Cổng 2 (10 giờ); viết code train và overfit 32 mẫu (3); dự phòng (2) | 15 |
| 3 | Phần còn lại của T7 (4 giờ), T8, Cổng 3 (6); dự phòng (5) | 15 |
| 4 | T9 (3 giờ), T10 (9); dự phòng (3) | 15 |

| Nếu | Thì |
| --- | --- |
| Có dưới 4 người chịu gọi | Bỏ T5. Chỉ báo kết quả leave-conversation-out trên phần DataHive được gán tay, ghi rõ không có test với người nói mới |
| Tuần 2 bị chậm | Giảm còn 4–6 người |
| Tuần 3 bị chậm | Bỏ E4, sau đó bỏ E3 |
| Không model nào hơn Smart Turn | Vẫn công bố benchmark và phân tích lỗi, demo dùng model tốt nhất |

Không cắt: gán nhãn bằng tay, tách test, phân tích lỗi.

## 10. Phải tự trả lời được khi phỏng vấn

1. Vì sao không chỉ dùng timeout?
2. Vì sao AUC cao trên test tổng hợp lại không nói lên kết quả trên hội thoại thật?
3. Dữ liệu có thể bị lộ từ train sang test ở những chỗ nào, và bạn chặn ra sao?
4. Vì sao bootstrap theo người nói mà không theo từng mẫu?
5. Vì sao mở thêm layer có thể làm kết quả tệ đi?

## 11. Tiến độ

- [ ] T0 Dựng repo (laptop đã nhận RTX 4060; còn chờ chạy lại 8 test bị lỗi thư mục tạm trên Windows)
- [x] T1 Nạp Smart Turn
- [x] T2 Điểm quyết định
- [x] T3 Baseline
- [ ] T4 Gán 200 mẫu (người)
- [ ] Cổng 1
- [ ] T5 Thu và gán test (người)
- [ ] T6 Khóa test, Cổng 2
- [ ] T7 E1–E3
- [ ] T8 E4, phân tích lỗi, Cổng 3
- [ ] T9 Test một lần, xuất model
- [ ] T10 Demo, README, video

## 12. Nguồn

- Code train gốc: https://github.com/pipecat-ai/smart-turn
- Model: https://huggingface.co/pipecat-ai/smart-turn-v3
- Dữ liệu tổng hợp: https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train
- Hội thoại thật: https://huggingface.co/datasets/datahiveai/vietnamese-conversations-sample
- PhoWhisper: https://huggingface.co/vinai/PhoWhisper-tiny
- Silero VAD: https://github.com/snakers4/silero-vad
- Báo cáo đánh giá đề tài: https://claude.ai/artifact/H5SFtYLYRwRCwXJBeqEYtT
