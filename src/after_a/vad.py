"""Silero VAD: âm thanh -> xác suất có tiếng nói -> danh sách đoạn nói."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort

from after_a.audio import SAMPLE_RATE

FRAME_SAMPLES = 512
FRAME_S = FRAME_SAMPLES / SAMPLE_RATE
CONTEXT_SAMPLES = 64

ON_THRESHOLD = 0.5
OFF_THRESHOLD = 0.35
MIN_SPEECH_S = 0.1
MIN_GAP_S = 0.2

Segment = tuple[float, float]  # (bắt đầu, kết thúc), tính bằng giây


def speech_probabilities(audio: np.ndarray, model_path: str | Path) -> np.ndarray:
    """float32 (n_mẫu, n_kênh) -> xác suất (n_khung, n_kênh), mỗi khung 32 ms."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), options)
    channels = audio.shape[1]
    n_frames = len(audio) // FRAME_SAMPLES
    state = np.zeros((2, channels, 128), np.float32)
    context = np.zeros((channels, CONTEXT_SAMPLES), np.float32)
    rate = np.array(SAMPLE_RATE, np.int64)
    probabilities = np.zeros((n_frames, channels), np.float32)
    for i in range(n_frames):
        frame = audio[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES].T
        model_input = np.concatenate([context, frame], axis=1)
        output, state = session.run(None, {"input": model_input, "state": state, "sr": rate})
        probabilities[i] = output[:, 0]
        context = frame[:, -CONTEXT_SAMPLES:]
    return probabilities


def speech_segments(probabilities: Sequence[float] | np.ndarray) -> list[Segment]:
    """Bật khi p > 0,5, tắt khi p < 0,35; nối khoảng im dưới 0,2 s, bỏ đoạn dưới 0,1 s."""
    raw: list[Segment] = []
    start: float | None = None
    for i, p in enumerate(probabilities):
        if start is None and p > ON_THRESHOLD:
            start = i * FRAME_S
        elif start is not None and p < OFF_THRESHOLD:
            raw.append((start, i * FRAME_S))
            start = None
    if start is not None:
        raw.append((start, len(probabilities) * FRAME_S))

    merged: list[Segment] = []
    for begin, end in raw:
        if merged and begin - merged[-1][1] < MIN_GAP_S:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((begin, end))
    return [s for s in merged if s[1] - s[0] >= MIN_SPEECH_S]
