"""AUC, đường đánh đổi giữa cắt lời và thời gian chờ, bootstrap theo cụm."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

from after_a.audio import SILENCE_S
from after_a.policy import NEVER

TIMEOUTS_S = np.round(np.arange(0.2, 9.0001, 0.05), 2)
BOOTSTRAP_ROUNDS = 2000


@dataclass(frozen=True)
class Operating:
    wait_s: float
    cut_rate: float
    theta: float
    timeout_s: float


class Tradeoff:
    """Tỉ lệ cắt lời và thời gian chờ của mọi cặp (theta, T), đếm riêng cho từng cụm.

    Cụm là cuộc hội thoại hoặc người nói. Đếm sẵn theo cụm để bootstrap chỉ còn là cộng lại.
    """

    def __init__(self, y: np.ndarray, p: np.ndarray, gap_s: np.ndarray, groups: np.ndarray):
        self.thetas = np.append(np.unique(p), NEVER)
        names = np.unique(groups)
        shape = (len(names), len(self.thetas), len(TIMEOUTS_S))
        self.cuts = np.zeros(shape, np.float32)
        self.fast = np.zeros(shape[:2], np.float32)
        self.holds = np.zeros(len(names), np.float32)
        self.ends = np.zeros(len(names), np.float32)
        for g, name in enumerate(names):
            hold = (groups == name) & (y == 0)
            end = (groups == name) & (y == 1)
            says_done = p[hold][:, None] >= self.thetas
            too_slow = gap_s[hold][:, None] > TIMEOUTS_S
            # cắt lời = hết giờ chờ, hoặc chưa hết giờ nhưng model nói "xong"
            self.cuts[g] = too_slow.sum(0) + says_done.T.astype(np.float32) @ ~too_slow
            self.fast[g] = (p[end][:, None] >= self.thetas).sum(0)
            self.holds[g], self.ends[g] = hold.sum(), end.sum()

    def surfaces(self, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(tỉ lệ cắt lời, thời gian chờ), shape (n_theta, n_T)."""
        w = np.ones(len(self.holds), np.float32) if weights is None else weights.astype(np.float32)
        cut = np.tensordot(w, self.cuts, 1) / (w @ self.holds)
        fast = (w @ self.fast / (w @ self.ends))[:, None]
        return cut, SILENCE_S * fast + TIMEOUTS_S * (1 - fast)

    def best(self, max_cut: float, weights: np.ndarray | None = None) -> Operating:
        """Điểm chờ ngắn nhất mà tỉ lệ cắt lời không quá max_cut."""
        cut, wait = self.surfaces(weights)
        allowed = np.where(cut <= max_cut, wait, np.inf)
        i, j = np.unravel_index(allowed.argmin(), allowed.shape)
        if not np.isfinite(allowed[i, j]):
            return Operating(np.nan, np.nan, np.nan, np.nan)
        return Operating(
            float(wait[i, j]), float(cut[i, j]), float(self.thetas[i]), float(TIMEOUTS_S[j])
        )

    def curve(self, max_cuts: np.ndarray) -> np.ndarray:
        """Thời gian chờ ngắn nhất ứng với từng mức cắt lời; NaN nếu không đạt được."""
        cut, wait = self.surfaces()
        order = np.argsort(cut, axis=None)
        shortest = np.minimum.accumulate(wait.ravel()[order])
        index = np.searchsorted(cut.ravel()[order], max_cuts, side="right") - 1
        return np.where(index >= 0, shortest[index], np.nan)


def group_weights(n_groups: int, seed: int = 0) -> np.ndarray:
    """Mỗi dòng là một lần rút có hoàn lại: cụm nào được rút bao nhiêu lần."""
    draws = np.random.default_rng(seed).integers(0, n_groups, (BOOTSTRAP_ROUNDS, n_groups))
    return np.stack([np.bincount(d, minlength=n_groups) for d in draws])


def auc(y: np.ndarray, p: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    return float(roc_auc_score(y, p, sample_weight=sample_weight))


def interval(values: list[float] | np.ndarray) -> tuple[float, float]:
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)
