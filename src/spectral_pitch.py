"""Ước lượng cao độ trong miền tần số bằng tổng phổ điều hòa."""

import numpy as np
from scipy.fft import next_fast_len, rfft, rfftfreq


def estimate_spectral_frame(frame, sample_rate, min_hz, max_hz):
    """Trả về Hz hoặc None, dùng Hann, FFT và tổng năm điều hòa."""
    windowed = (frame - np.mean(frame)) * np.hanning(frame.size)
    fft_size = next_fast_len(4 * frame.size)
    magnitude = np.abs(rfft(windowed, n=fft_size))
    frequencies = rfftfreq(fft_size, d=1 / sample_rate)
    bin_hz = sample_rate / fft_size
    resolution_hz = sample_rate / frame.size
    harmonics = np.arange(1, 6)

    # Nén căn bậc hai để một điều hòa mạnh bớt lấn át phần cơ bản yếu.
    # S(f) = tổng sqrt(A(h*f)) / sqrt(h).
    interior = frequencies[(frequencies > min_hz) & (frequencies < max_hz)]
    # Giữ cả hai biên để vẫn đo được khi dải cấu hình hẹp hơn một bin.
    candidates = np.concatenate(([min_hz], interior, [max_hz]))
    harmonic_amplitudes = np.interp(
        candidates[:, None] * harmonics, frequencies, magnitude, right=0.0
    )
    salience = np.sum(np.sqrt(harmonic_amplitudes) / np.sqrt(harmonics), axis=1)
    candidate = candidates[np.argmax(salience)]

    # Tìm đỉnh gần từng điều hòa để tinh chỉnh f0 bằng bình phương tối thiểu.
    peak_frequencies = []
    peak_amplitudes = []
    harmonic_numbers = []
    power_mask = np.zeros(magnitude.size, dtype=bool)
    search_band = (frequencies >= min_hz) & (frequencies <= 5 * max_hz)
    peak_threshold = 0.05 * np.max(magnitude[search_band])
    for harmonic in harmonics:
        expected = harmonic * candidate
        lower = max(1, int(np.ceil((expected - resolution_hz) / bin_hz)))
        upper = min(
            magnitude.size - 2,
            int(np.floor((expected + resolution_hz) / bin_hz)),
        )
        if lower > upper:
            continue
        peak = lower + np.argmax(magnitude[lower:upper + 1])
        if (
            magnitude[peak] < peak_threshold
            or magnitude[peak] <= magnitude[peak - 1]
            or magnitude[peak] <= magnitude[peak + 1]
        ):
            continue

        # Nội suy parabol trên log biên độ phổ để đạt độ phân giải dưới một bin.
        left, center, right = np.log(np.maximum(
            magnitude[peak - 1:peak + 2], np.finfo(float).tiny
        ))
        offset = (left - right) / (2 * (left - 2 * center + right))
        peak_frequency = (peak + np.clip(offset, -0.5, 0.5)) * bin_hz
        peak_frequencies.append(peak_frequency)
        peak_amplitudes.append(magnitude[peak])
        harmonic_numbers.append(harmonic)
        # Hai bin của FFT chưa đệm phủ thùy chính cửa sổ Hann.
        power_mask |= np.abs(frequencies - peak_frequency) <= 2 * resolution_hz

    # Một đỉnh tại 2f hoặc 3f riêng lẻ chưa đủ để suy ra f.
    if not harmonic_numbers or (1 not in harmonic_numbers and len(harmonic_numbers) < 2):
        return None
    power = magnitude**2
    if np.sum(power[power_mask]) < 0.6 * np.sum(power):
        return None

    orders = np.asarray(harmonic_numbers)
    weights = np.asarray(peak_amplitudes)
    # Khớp f_h ≈ h*f0. Mỗi đỉnh có trọng số theo biên độ.
    frequency = (
        np.sum(weights * orders * peak_frequencies)
        / np.sum(weights * orders**2)
    )
    return float(frequency)
