import math
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def bessel_i0(x, tol=1e-15, max_terms=200):
    """Tính hàm Bessel biến đổi loại I bậc 0 bằng chuỗi lũy thừa truy hồi.

    Cộng dồn từng số hạng ((x / 2)^m / m!)^2 theo hệ thức truy hồi để tránh
    tràn giai thừa khi m lớn và dừng khi số hạng mới nhỏ hơn ngưỡng tol.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    half_x_sq = (0.5 * x_arr) ** 2
    term = np.ones_like(x_arr, dtype=np.float64)
    total = np.ones_like(x_arr, dtype=np.float64)

    for m in range(1, max_terms + 1):
        term = term * half_x_sq / (m * m)
        total = total + term
        if np.max(np.abs(term)) <= tol * np.max(np.abs(total)):
            break

    return total


def kaiser_beta(A):
    """Tính tham số hình dạng beta của cửa sổ Kaiser từ độ suy hao A (dB)."""
    if A < 21.0:
        return 0.0
    if A <= 50.0:
        return 0.5842 * (A - 21.0) ** 0.4 + 0.07886 * (A - 21.0)
    return 0.1102 * (A - 8.7)


def kaiser_window(N, beta):
    """Tạo cửa sổ Kaiser w[n] độ dài N với tâm đối xứng alpha = (N - 1) / 2."""
    if not isinstance(N, (int, np.integer)) or N < 1:
        raise ValueError("Chiều dài cửa sổ N phải là số nguyên dương.")
    if N == 1:
        return np.ones(1, dtype=np.float64)

    alpha = 0.5 * (N - 1)
    n = np.arange(N, dtype=np.float64)
    radicand = np.maximum(0.0, 1.0 - ((n - alpha) / alpha) ** 2)
    return bessel_i0(beta * np.sqrt(radicand)) / bessel_i0(beta)


def ideal_bandpass_impulse(N, omega_c1, omega_c2):
    """Tính đáp ứng xung lý tưởng h_d[n] của bộ lọc thông dải với tâm alpha."""
    alpha = 0.5 * (N - 1)
    n = np.arange(N, dtype=np.float64)
    shifted = n - alpha

    hd = np.empty(N, dtype=np.float64)
    center_mask = shifted == 0.0
    hd[center_mask] = (omega_c2 - omega_c1) / math.pi
    hd[~center_mask] = (
        np.sin(omega_c2 * shifted[~center_mask])
        - np.sin(omega_c1 * shifted[~center_mask])
    ) / (math.pi * shifted[~center_mask])
    return hd


def compute_fir_frequency_response(h, sample_rate, num_points=8193):
    """Tính đáp ứng tần số H(e^{jw}) của bộ lọc FIR trên đoạn [0, pi].

    Dùng rFFT đệm không độ dài chẵn n_fft sao cho lưới tần số bao phủ đúng
    từ w = 0 đến w = pi (tương ứng 0 Hz đến fs / 2). Nếu h là FIR loại I
    (chiều dài lẻ, đối xứng chẵn), hàm tính thêm biên độ đại số thực A(e^{jw})
    bằng cách khử nhân tử pha tuyến tính exp(-j * alpha * w).
    """
    h = np.asarray(h, dtype=np.float64)
    if h.ndim != 1 or h.size == 0 or not np.all(np.isfinite(h)):
        raise ValueError("Mảng hệ số h phải một chiều, khác rỗng và hữu hạn.")
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("Sampling rate phải là số hữu hạn lớn hơn 0.")
    if not isinstance(num_points, (int, np.integer)) or num_points < 2:
        raise ValueError("num_points phải là số nguyên từ 2 trở lên.")

    min_fft = 1 << int(math.ceil(math.log2(max(2, h.size))))
    n_fft = max(2 * (int(num_points) - 1), min_fft)
    H = np.fft.rfft(h, n=n_fft)

    k = np.arange(H.size, dtype=np.float64)
    omega = 2.0 * math.pi * k / n_fft
    freqs_hz = omega * sample_rate / (2.0 * math.pi)
    magnitude = np.abs(H)
    magnitude_db = 20.0 * np.log10(np.maximum(magnitude, 1e-12))
    phase_rad = np.angle(H)
    phase_unwrapped_rad = np.unwrap(phase_rad)

    amplitude_real = None
    if h.size % 2 == 1 and np.allclose(h, h[::-1], rtol=1e-12, atol=1e-15):
        alpha = 0.5 * (h.size - 1)
        amplitude_real = np.real(H * np.exp(1j * alpha * omega))

    return {
        "omega": omega,
        "freqs_hz": freqs_hz,
        "H": H,
        "amplitude_real": amplitude_real,
        "magnitude": magnitude,
        "magnitude_db": magnitude_db,
        "phase_rad": phase_rad,
        "phase_unwrapped_rad": phase_unwrapped_rad,
    }


def evaluate_bandpass_specs(
    response,
    omega_l1,
    omega_l2,
    omega_u1,
    omega_u2,
    delta_p,
    delta_s,
):
    """Đối chiếu đáp ứng tần số thực tế với các chỉ tiêu dải thông và dải chặn."""
    omega = response["omega"]
    magnitude = response["magnitude"]

    stop_low_mask = omega <= omega_l1
    pass_mask = (omega >= omega_l2) & (omega <= omega_u1)
    stop_high_mask = omega >= omega_u2

    if not (np.any(stop_low_mask) and np.any(pass_mask) and np.any(stop_high_mask)):
        raise ValueError("Lưới tần số quá thưa để bao phủ đủ các dải thông và dải chặn.")

    actual_delta_p = float(np.max(np.abs(magnitude[pass_mask] - 1.0)))
    stop_low_max = float(np.max(magnitude[stop_low_mask]))
    stop_high_max = float(np.max(magnitude[stop_high_mask]))
    actual_delta_s = max(stop_low_max, stop_high_max)

    pb_min = float(np.min(magnitude[pass_mask]))
    pb_max = float(np.max(magnitude[pass_mask]))
    actual_Ap_db = 20.0 * math.log10(pb_max / max(pb_min, 1e-12))
    actual_As_db = -20.0 * math.log10(max(actual_delta_s, 1e-12))

    return {
        "passed": bool(actual_delta_p <= delta_p and actual_delta_s <= delta_s),
        "actual_delta_p": actual_delta_p,
        "actual_delta_s": actual_delta_s,
        "actual_Ap_db": actual_Ap_db,
        "actual_As_db": actual_As_db,
        "band_edges_rad": (omega_l1, omega_l2, omega_u1, omega_u2),
    }


def design_fir_bandpass_kaiser(
    sample_rate,
    fc1_hz,
    fc2_hz,
    delta_omega,
    delta_p=0.01,
    delta_s=0.001,
    num_freq_points=8193,
    auto_increase_N=True,
    max_extra_steps=50,
):
    """Thiết kế FIR thông dải loại I bằng cửa sổ Kaiser kèm đáp ứng tần số.

    Tính delta = min(delta_p, delta_s), suy ra A = -20*log10(delta), beta và
    chiều dài lẻ N từ delta_omega (rad/mẫu), nhân đáp ứng xung lý tưởng với
    cửa sổ Kaiser cùng tâm alpha rồi tính H(e^{jw}). Nếu auto_increase_N bật
    và đáp ứng tần số chưa thỏa mãn delta_p hoặc delta_s, tăng N thêm 2 mẫu
    ở mỗi vòng lặp cho đến khi đạt chỉ tiêu hoặc hết max_extra_steps.
    """
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("Sampling rate phải là số hữu hạn lớn hơn 0.")
    if not (0.0 < fc1_hz < fc2_hz < 0.5 * sample_rate):
        raise ValueError("Cần thỏa mãn 0 < fc1_hz < fc2_hz < sample_rate / 2.")
    if not (0.0 < delta_omega < math.pi):
        raise ValueError("Độ rộng dải quá độ delta_omega phải nằm trong (0, pi).")
    if not (0.0 < delta_p < 1.0 and 0.0 < delta_s < 1.0):
        raise ValueError("delta_p và delta_s phải nằm trong khoảng (0, 1).")

    omega_c1 = 2.0 * math.pi * fc1_hz / sample_rate
    omega_c2 = 2.0 * math.pi * fc2_hz / sample_rate
    half_tw = 0.5 * delta_omega
    omega_l1 = omega_c1 - half_tw
    omega_l2 = omega_c1 + half_tw
    omega_u1 = omega_c2 - half_tw
    omega_u2 = omega_c2 + half_tw

    if not (0.0 < omega_l1 < omega_l2 < omega_u1 < omega_u2 < math.pi):
        raise ValueError(
            "Dải quá độ quá rộng làm chồng lấn dải thông hoặc vượt khỏi (0, pi)."
        )

    delta = min(delta_p, delta_s)
    A = -20.0 * math.log10(delta)
    beta = kaiser_beta(A)

    N = max(3, int(math.ceil((A - 7.95) / (2.285 * delta_omega))) + 1)
    if N % 2 == 0:
        N += 1

    steps = max(0, int(max_extra_steps)) if auto_increase_N else 0
    for _ in range(steps + 1):
        hd = ideal_bandpass_impulse(N, omega_c1, omega_c2)
        w = kaiser_window(N, beta)
        h = hd * w
        response = compute_fir_frequency_response(
            h, sample_rate, num_points=num_freq_points
        )
        check = evaluate_bandpass_specs(
            response,
            omega_l1,
            omega_l2,
            omega_u1,
            omega_u2,
            delta_p,
            delta_s,
        )
        if check["passed"]:
            break
        if auto_increase_N:
            N += 2

    info = {
        "N": h.size,
        "alpha": (h.size - 1) // 2,
        "delta": delta,
        "A_db": A,
        "beta": beta,
        "omega_c1": omega_c1,
        "omega_c2": omega_c2,
        "specs": check,
    }
    return h, response, info


def apply_fir_bandpass(signal, h):
    """Lọc tín hiệu bằng tích chập với FIR loại I và bù đúng độ trễ nhóm alpha."""
    signal = np.asarray(signal, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)

    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Tín hiệu phải là mảng mono một chiều và có ít nhất một mẫu.")
    if h.ndim != 1 or h.size < 3 or h.size % 2 == 0:
        raise ValueError("Hệ số FIR phải là mảng một chiều có độ dài lẻ >= 3.")

    alpha = (h.size - 1) // 2
    if signal.size <= alpha:
        raise ValueError(
            f"Tín hiệu quá ngắn ({signal.size} mẫu) cho bộ lọc {h.size} hệ số "
            f"(cần lớn hơn {alpha} mẫu)."
        )

    padded = np.pad(signal, pad_width=alpha, mode="reflect")
    return np.convolve(padded, h, mode="valid")


def remove_dc_offset(signal):
    """Trừ giá trị trung bình khỏi từng mẫu của tín hiệu mono."""
    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Tín hiệu phải là mảng mono một chiều và có ít nhất một mẫu.")
    if not np.all(np.isfinite(signal)):
        raise ValueError("Tín hiệu chứa NaN hoặc giá trị vô cực.")

    return signal - np.mean(signal)


def short_time_rms(signal, sample_rate, window_ms=20, hop_ms=10):
    """Trả về chỉ số đầu của từng cửa sổ và giá trị RMS tương ứng."""
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("Sampling rate phải là số hữu hạn lớn hơn 0.")
    if not np.isfinite(window_ms) or not np.isfinite(hop_ms):
        raise ValueError("Cửa sổ RMS và bước dịch phải là số hữu hạn.")

    signal = np.asarray(signal, dtype=np.float64)
    window_size = round(sample_rate * window_ms / 1000)
    hop_size = round(sample_rate * hop_ms / 1000)

    if window_size < 1 or hop_size < 1:
        raise ValueError("Cửa sổ RMS và bước dịch phải có ít nhất một mẫu.")
    if signal.size < window_size:
        raise ValueError("Tín hiệu quá ngắn để tính một cửa sổ RMS đầy đủ.")

    last_start = signal.size - window_size
    frame_starts = np.arange(0, last_start + 1, hop_size)
    rms_values = np.empty(frame_starts.size, dtype=np.float64)

    for index, start in enumerate(frame_starts):
        window = signal[start:start + window_size]
        rms_values[index] = np.sqrt(np.mean(window ** 2))

    return frame_starts, rms_values


def detect_onset(
    signal,
    sample_rate,
    absolute_threshold=0.01,
    relative_threshold=0.10,
):
    """Trả về chỉ số đầu của cửa sổ RMS đầu tiên vượt cả hai ngưỡng."""
    if not np.isfinite(absolute_threshold) or absolute_threshold < 0:
        raise ValueError("Ngưỡng RMS tuyệt đối phải hữu hạn và không âm.")
    if not 0 <= relative_threshold < 1:
        raise ValueError("Ngưỡng RMS tương đối phải từ 0 đến dưới 1.")

    frame_starts, rms_values = short_time_rms(signal, sample_rate)
    peak_rms = np.max(rms_values)
    threshold = max(absolute_threshold, relative_threshold * peak_rms)

    for start, rms in zip(frame_starts, rms_values):
        if rms > threshold:
            return int(start)

    raise ValueError(
        "Không phát hiện được onset: không có cửa sổ RMS vượt ngưỡng."
    )


def preprocess_audio(
    signal,
    sample_rate,
    frame_duration_ms=1000,
    attack_skip_ms=100,
    absolute_threshold=0.01,
    relative_threshold=0.10,
    fir_taps=None,
):
    """Trả về tín hiệu đã loại DC (và lọc FIR nếu truyền fir_taps), onset và frame."""
    if not np.isfinite(frame_duration_ms) or frame_duration_ms < 1000:
        raise ValueError("Độ dài frame phải từ 1000 ms (1 giây) trở lên.")

    if not np.isfinite(attack_skip_ms) or attack_skip_ms < 0:
        raise ValueError("Thời gian bỏ attack phải hữu hạn và không âm.")

    signal_processed = remove_dc_offset(signal)
    if fir_taps is not None:
        signal_processed = apply_fir_bandpass(signal_processed, fir_taps)

    onset_index = detect_onset(
        signal_processed,
        sample_rate,
        absolute_threshold=absolute_threshold,
        relative_threshold=relative_threshold,
    )

    attack_samples = round(sample_rate * attack_skip_ms / 1000)
    frame_size = round(sample_rate * frame_duration_ms / 1000)
    frame_start = onset_index + attack_samples
    frame_end = frame_start + frame_size

    if frame_end > signal_processed.size:
        available_samples = max(0, signal_processed.size - frame_start)
        available_seconds = available_samples / sample_rate
        required_seconds = frame_size / sample_rate
        raise ValueError(
            f"Sau khi bỏ attack chỉ còn {available_seconds:.3f} giây, "
            f"cần {required_seconds:.3f} giây để cắt frame. "
            "Hãy chọn đoạn dài hơn trong bản thu gốc."
        )

    frame = signal_processed[frame_start:frame_end]
    return signal_processed, onset_index, frame_start, frame_end, frame


def save_processed_wav(output_path, sample_rate, frame):
    """Lưu frame một chiều thành WAV mono float32 với sampling rate gốc."""
    frame = np.asarray(frame, dtype=np.float64)

    if frame.ndim != 1 or frame.size == 0:
        raise ValueError("Frame cần lưu phải là mảng mono một chiều và có mẫu.")
    if not np.all(np.isfinite(frame)):
        raise ValueError("Frame chứa NaN hoặc giá trị vô cực.")
    if np.max(np.abs(frame)) > np.finfo(np.float32).max:
        raise ValueError("Biên độ của frame vượt phạm vi biểu diễn của float32.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(output_path, sample_rate, frame.astype(np.float32))