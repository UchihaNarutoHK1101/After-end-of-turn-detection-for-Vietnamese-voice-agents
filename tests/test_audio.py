import numpy as np

from after_a.audio import SAMPLE_RATE, WINDOW_SAMPLES, decision_window, log_mel


def noise(seconds: float) -> np.ndarray:
    samples = int(seconds * SAMPLE_RATE)
    return np.random.default_rng(0).normal(0, 0.1, samples).astype(np.float32)


def test_audio_after_decision_does_not_change_input() -> None:
    audio = noise(20)
    changed = audio.copy()
    changed[int((12.0 + 0.2) * SAMPLE_RATE) :] = 0.9
    before, after = (log_mel(decision_window(a, 6.0, 12.0)) for a in (audio, changed))
    np.testing.assert_array_equal(before, after)


def test_short_turn_is_padded_at_the_start() -> None:
    audio = noise(20)
    window = decision_window(audio, 10.0, 12.0)
    used = int(2.2 * SAMPLE_RATE)
    assert len(window) == WINDOW_SAMPLES
    assert not window[:-used].any()
    np.testing.assert_array_equal(window[-used:], audio[160_000 : 160_000 + used])


def test_long_turn_keeps_last_eight_seconds() -> None:
    audio = noise(20)
    window = decision_window(audio, 1.0, 15.0)
    end = int(15.2 * SAMPLE_RATE)
    np.testing.assert_array_equal(window, audio[end - WINDOW_SAMPLES : end])


def test_log_mel_shape() -> None:
    assert log_mel(noise(8)).shape == (80, 800)
