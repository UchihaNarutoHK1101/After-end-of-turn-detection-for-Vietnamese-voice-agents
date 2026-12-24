# Tự chạy lại benchmark (dưới 1 giờ, CPU là đủ)

Cần Python 3.12+ và ffmpeg. Tạo thư mục trống, chép các file .py vào `scripts/`, rồi:

```bash
python -m venv venv && . venv/bin/activate
pip install numpy pyarrow soundfile onnx onnxruntime transformers scikit-learn huggingface_hub
mkdir -p data models dh
hf download pipecat-ai/smart-turn-v3 smart-turn-v3.0.onnx smart-turn-v3.2-cpu.onnx smart-turn-v3.2-gpu.onnx --local-dir models
hf download pipecat-ai/smart-turn-data-v3.2-test --repo-type dataset --local-dir data/test   # khoảng 4,8 GB
python scripts/extract.py data/vie_test.parquet data/test/data/*.parquet                      # 1.004 mẫu
python scripts/bench.py data/vie_test.parquet data/full.json models/smart-turn-v3.0.onnx models/smart-turn-v3.2-cpu.onnx models/smart-turn-v3.2-gpu.onnx
python scripts/score.py data/full.json
```

Kết quả tôi chạy được: v3.0 78,98%; v3.2-cpu 79,18%; v3.2-gpu 82,47%.

## Phép thử trên hội thoại thật

```bash
curl -L -o models/silero.onnx https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx
hf download datahiveai/vietnamese-conversations-sample --repo-type dataset --local-dir dh_raw
cp dh_raw/preview/*.mp3 dh/
for f in dh/*.mp3; do python scripts/vad.py $f $f.npz; done
python scripts/pilot.py dh data/pilot.json && python scripts/pilot_score.py data/pilot.json
python scripts/head.py data/pilot.json 'dh/*.mp3.npz'
```

Nhãn ở phép thử này suy ra tự động từ hai kênh và chưa có ai nghe lại.
