import pytest

from after_a.points import decide, decision_points, turn_start_index
from after_a.vad import FRAME_S, speech_segments


def frames(*parts: tuple[float, int]) -> list[float]:
    return [p for p, n in parts for _ in range(n)]


def test_segments_merge_short_gap_and_drop_short_speech() -> None:
    probabilities = frames((0.9, 20), (0.1, 5), (0.9, 20), (0.1, 30), (0.9, 2), (0.1, 10))
    assert speech_segments(probabilities) == [(0.0, pytest.approx(45 * FRAME_S))]


def test_segment_stays_open_between_thresholds() -> None:
    assert speech_segments(frames((0.9, 10), (0.4, 10), (0.1, 10))) == [
        (0.0, pytest.approx(20 * FRAME_S))
    ]


def test_hesitation_is_label_0() -> None:
    own = [(0.5, 2.0), (3.0, 4.5)]
    point = decide(own, [], 0, 60.0)
    assert (point.label, point.gap_s, point.t_end_s) == (0, 1.0, 2.0)
    assert point.start_s == pytest.approx(0.3)


def test_turn_change_is_label_1() -> None:
    point = decide([(0.5, 2.0)], [(2.6, 5.0)], 0, 60.0)
    assert (point.label, point.gap_s) == (1, pytest.approx(0.6))


def test_overlapping_speech_is_skipped() -> None:
    assert decide([(0.5, 2.0)], [(1.5, 4.0)], 0, 60.0) == "overlap"


def test_short_backchannel_is_skipped() -> None:
    assert decide([(0.5, 2.0), (4.0, 6.0)], [(2.3, 2.7)], 0, 60.0) == "backchannel_or_contested"


def test_reply_in_short_pieces_counts_as_one_turn() -> None:
    assert decide([(0.5, 2.0)], [(2.3, 2.7), (3.0, 3.8)], 0, 60.0).label == 1


def test_too_little_speech_is_skipped() -> None:
    assert decide([(0.5, 1.2)], [(2.0, 5.0)], 0, 60.0) == "short_turn"


def test_long_silence_is_skipped() -> None:
    assert decide([(0.5, 2.0), (12.5, 14.0)], [], 0, 60.0) == "gap_too_long"


def test_turn_starts_after_the_other_side_really_spoke() -> None:
    own = [(0.0, 2.0), (5.0, 6.0), (6.5, 8.0)]
    assert turn_start_index(own, [(2.5, 4.5)], 2) == 1  # bên kia nói 2 giây: lượt mới
    assert turn_start_index(own, [(2.5, 2.9)], 2) == 0  # chỉ "ừ": vẫn là lượt cũ


def test_every_segment_is_a_point_or_skipped() -> None:
    own = [(0.5, 2.0), (3.0, 4.5), (10.0, 10.3)]
    points, skipped = decision_points(own, [(5.0, 8.0)], 20.0)
    assert [p.label for p in points] == [0, 1]
    assert skipped == {"short_turn": 1}
