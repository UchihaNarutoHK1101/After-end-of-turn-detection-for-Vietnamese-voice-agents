import numpy as np
import pytest

from after_a.metrics import TIMEOUTS_S, Tradeoff
from after_a.policy import NEVER, interrupts, waits

# Ví dụ tính tay: 4 điểm "chưa" rồi 2 điểm "xong".
Y = np.array([0, 0, 0, 0, 1, 1])
P = np.array([0.9, 0.2, 0.3, 0.1, 0.8, 0.4])
GAP = np.array([0.5, 0.6, 2.0, 0.3, 0.4, 0.7])
GROUPS = np.array(["a", "a", "b", "b", "a", "b"])


def test_policy_by_hand() -> None:
    hold, end = Y == 0, Y == 1
    # theta 0,5 và T = 1: điểm 1 bị model cắt, điểm 3 im 2 giây nên bị timeout cắt
    assert interrupts(P[hold], GAP[hold], 0.5, 1.0).tolist() == [True, False, True, False]
    # điểm 0,8 được trả lời ngay, điểm 0,4 phải chờ hết 1 giây
    assert waits(P[end], 0.5, 1.0).tolist() == [0.2, 1.0]
    assert interrupts(P[hold], GAP[hold], NEVER, 1.0).tolist() == [False, False, True, False]


def test_best_by_hand() -> None:
    best = Tradeoff(Y, P, GAP, GROUPS).best(0.25)
    # theta 0,4 trả lời ngay cả hai điểm "xong", chỉ cắt lời điểm 0,9 khi T đủ dài
    assert best.wait_s == pytest.approx(0.2)
    assert best.cut_rate == pytest.approx(0.25)
    assert best.theta == pytest.approx(0.4)


def test_surfaces_match_policy_everywhere() -> None:
    rng = np.random.default_rng(1)
    y, p = rng.integers(0, 2, 60), rng.random(60).round(2)
    gap, groups = rng.exponential(1, 60) + 0.2, rng.integers(0, 4, 60)
    tradeoff = Tradeoff(y, p, gap, groups)
    cut, wait = tradeoff.surfaces()
    for i, theta in enumerate(tradeoff.thetas):
        for j, timeout in enumerate(TIMEOUTS_S):
            expected = interrupts(p[y == 0], gap[y == 0], theta, timeout).mean()
            assert cut[i, j] == pytest.approx(expected, abs=1e-6)
            assert wait[i, j] == pytest.approx(waits(p[y == 1], theta, timeout).mean(), abs=1e-5)


def test_weights_equal_repeating_the_group() -> None:
    twice = np.concatenate([np.flatnonzero(GROUPS == "a")] * 2 + [np.flatnonzero(GROUPS == "b")])
    weighted, _ = Tradeoff(Y, P, GAP, GROUPS).surfaces(np.array([2, 1]))
    repeated, _ = Tradeoff(Y[twice], P[twice], GAP[twice], GROUPS[twice]).surfaces()
    np.testing.assert_allclose(weighted, repeated, atol=1e-6)


def test_curve_agrees_with_best() -> None:
    tradeoff = Tradeoff(Y, P, GAP, GROUPS)
    assert tradeoff.curve(np.array([0.25]))[0] == pytest.approx(tradeoff.best(0.25).wait_s)
