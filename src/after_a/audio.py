"""Đọc âm thanh và dựng input cho model."""

import subprocess
from functools import cache
from pathlib import Path

import numpy as np
from transformers import WhisperFeatureExtractor

SAMPLE_RATE = 16_000
WINDOW_S = 8
WINDOW_SAMPLES = WINDOW_S * SAMPLE_RATE
SILENCE_S = 0.2  # im bao lâu thì hỏi model; cũng là phần duy nhất được nghe sau t_end


def read_audio(path: str | Path, channels: int = 2) -> np.ndarray:
    """Giải mã bằng ffmpeg thành float32 16 kHz, shape (n_mẫu, channels)."""
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-ar", str(SAMPLE_RATE)]
    command += ["-ac", str(channels), "-f", "f32le", "-"]
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, channels)


def decision_window(channel: np.ndarray, start_s: float, t_end_s: float) -> np.ndarray:
    """Âm thanh từ đầu lượt đến t_end + 0,2 s, tối đa 8 giây cuối, đệm số 0 ở đầu.

    Đệm ở đầu là cách Smart Turn được train: điểm quyết định luôn nằm ở cuối cửa sổ.
    """
    start = max(int(start_s * SAMPLE_RATE), 0)
    end = int((t_end_s + SILENCE_S) * SAMPLE_RATE)
    audio = channel[start:end][-WINDOW_SAMPLES:]
    return np.pad(audio, (WINDOW_SAMPLES - len(audio), 0))


@cache
def _extractor() -> WhisperFeatureExtractor:
    return WhisperFeatureExtractor(chunk_length=WINDOW_S)


def log_mel(window: np.ndarray) -> np.ndarray:
    """Cửa sổ 8 giây -> log-mel float32, shape (80, 800)."""
    features = _extractor()(
        window,
        sampling_rate=SAMPLE_RATE,
        return_tensors="np",
        padding="max_length",
        max_length=WINDOW_SAMPLES,
        truncation=True,
        do_normalize=True,
    )
    return features.input_features[0].astype(np.float32)
