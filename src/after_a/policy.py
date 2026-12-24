"""Quy tắc trả lời: P >= theta thì nói ngay, không thì chờ im đủ T giây."""

import numpy as np

from after_a.audio import SILENCE_S

NEVER = np.inf  # theta này biến policy thành timeout thuần


def interrupts(p: np.ndarray, gap_s: np.ndarray, theta: float, timeout_s: float) -> np.ndarray:
    """Với điểm nhãn 0: trợ lý có nói chen vào trước khi người đó nói tiếp không."""
    return (p >= theta) | (gap_s > timeout_s)


def waits(p: np.ndarray, theta: float, timeout_s: float) -> np.ndarray:
    """Với điểm nhãn 1: khách phải chờ bao nhiêu giây."""
    return np.where(p >= theta, SILENCE_S, timeout_s)
