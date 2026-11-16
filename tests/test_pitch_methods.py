"""Kiểm tra hai phương pháp bằng tín hiệu có tần số biết trước."""

import numpy as np
import pytest

from src.pitch_detection import estimate_pitch
from src.tuning import OPEN_STRING_MIDI, tuning_advice


@pytest.mark.parametrize("method", ["yin", "fft"])
@pytest.mark.parametrize("sample_rate", [8000, 22050, 44100, 48000])
def test_detuned_strings_with_stronger_second_harmonic(method, sample_rate):
    rng = np.random.default_rng(7)
    time = np.arange(sample_rate) / sample_rate
    for string_number, midi in OPEN_STRING_MIDI.items():
        reference = 440 * 2 ** ((midi - 69) / 12)
        for cents, status in [(-105, "flat"), (-12, "flat"), (0, "in_tune"), (13, "sharp")]:
            frequency = reference * 2 ** (cents / 1200)
            phase = 2 * np.pi * frequency * time
            signal = np.exp(-2 * time) * (
                0.14 * np.sin(phase)
                + 0.4 * np.sin(2 * phase)
                + 0.22 * np.sin(3 * phase)
            ) + 0.05 + 0.004 * rng.normal(size=sample_rate)

            pitch = estimate_pitch(signal, sample_rate, method=method)
            assert pitch is not None
            error = 1200 * np.log2(pitch.frequency_hz / frequency)
            assert abs(error) < 1.0, (string_number, cents, error)
            advice = tuning_advice(pitch.frequency_hz, string_number=string_number)
            assert advice.status == status
            assert advice.target_hz == pytest.approx(reference)


@pytest.mark.parametrize("method", ["yin", "fft"])
@pytest.mark.parametrize("frequency", [82.41, 110, 196, 440])
@pytest.mark.parametrize("missing_fundamental", [False, True])
def test_sine_and_missing_fundamental(method, frequency, missing_fundamental):
    sample_rate = 44100
    time = np.arange(sample_rate) / sample_rate
    phase = 2 * np.pi * frequency * time
    signal = 0.5 * np.sin(phase)
    if missing_fundamental:
        signal = 0.4 * np.sin(2 * phase) + 0.3 * np.sin(3 * phase)
    pitch = estimate_pitch(signal, sample_rate, method=method)
    assert pitch is not None
    assert abs(1200 * np.log2(pitch.frequency_hz / frequency)) < 1.0


@pytest.mark.parametrize("method", ["yin", "fft"])
def test_rejects_noise_and_out_of_range_tones(method):
    sample_rate = 44100
    time = np.arange(sample_rate) / sample_rate
    signals = [
        np.zeros(sample_rate),
        np.full(sample_rate, 0.1),
        0.07 * np.random.default_rng(7).normal(size=sample_rate),
        np.zeros(10),
        0.5 * np.sin(2 * np.pi * 1000 * time),
        0.5 * np.sin(2 * np.pi * 45 * time),
        0.5 * np.sin(2 * np.pi * np.where(time < 0.5, 220, 330) * time),
    ]
    for signal in signals:
        assert estimate_pitch(signal, sample_rate, method=method) is None


def test_default_method_and_invalid_method():
    sample_rate = 8000
    signal = 0.5 * np.sin(2 * np.pi * 110 * np.arange(sample_rate) / sample_rate)
    assert estimate_pitch(signal, sample_rate) == estimate_pitch(
        signal, sample_rate, method="yin"
    )
    with pytest.raises(ValueError, match="Phương pháp"):
        estimate_pitch(signal, sample_rate, method="unknown")


def test_fft_supports_a_search_range_narrower_than_one_bin():
    sample_rate = 44100
    time = np.arange(sample_rate) / sample_rate
    signal = 0.5 * np.sin(2 * np.pi * 110 * time)
    pitch = estimate_pitch(
        signal, sample_rate, method="fft", min_hz=109.9, max_hz=110.1
    )
    assert pitch is not None
    assert abs(1200 * np.log2(pitch.frequency_hz / 110)) < 1.0
