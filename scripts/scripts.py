import argparse
import sys
from pathlib import Path

from src.audioloader import load_wav
from src.preprocessing import (
    design_fir_bandpass_kaiser,
    preprocess_audio,
    save_processed_wav,
)


DEFAULT_FC1_HZ = 60.0
DEFAULT_FC2_HZ = 500.0
DEFAULT_DELTA_OMEGA = 0.004
DEFAULT_DELTA_P = 0.01
DEFAULT_DELTA_S = 0.001


def main():
    parser = argparse.ArgumentParser(
        description="Tiền xử lý một file hoặc toàn bộ file WAV trong data/raw."
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help='Đường dẫn tương đối trong data/raw, ví dụ "Dây 6/E2_01.wav".',
    )
    parser.add_argument(
        "--frame-ms",
        type=float,
        default=1000,
        help="Độ dài frame tính bằng mili giây. Tối thiểu và mặc định là 1000.",
    )
    parser.add_argument(
        "--skip-ms",
        type=float,
        default=100,
        help="Thời gian bỏ qua sau onset tính bằng mili giây. Mặc định là 100.",
    )
    parser.add_argument(
        "--fc1",
        type=float,
        default=DEFAULT_FC1_HZ,
        help=f"Tần số cắt dưới của bộ lọc FIR (Hz). Mặc định là {DEFAULT_FC1_HZ}.",
    )
    parser.add_argument(
        "--fc2",
        type=float,
        default=DEFAULT_FC2_HZ,
        help=f"Tần số cắt trên của bộ lọc FIR (Hz). Mặc định là {DEFAULT_FC2_HZ}.",
    )
    parser.add_argument(
        "--delta-omega",
        type=float,
        default=DEFAULT_DELTA_OMEGA,
        help=(
            "Độ rộng dải quá độ của bộ lọc FIR (rad/mẫu). "
            f"Mặc định là {DEFAULT_DELTA_OMEGA}."
        ),
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="Tắt bước lọc dải thông FIR Kaiser (chỉ chạy loại DC và cắt frame).",
    )
    args = parser.parse_args()

    raw_dir = Path("data/raw")
    processed_dir = Path("data/processed")

    if not raw_dir.is_dir():
        print(f"Lỗi: Không tìm thấy thư mục {raw_dir}.")
        return 1

    if args.file:
        input_path = raw_dir / args.file

        # Đảm bảo file được chọn nằm bên trong data/raw.
        try:
            input_path.resolve().relative_to(raw_dir.resolve())
        except ValueError:
            print("Lỗi: File đầu vào phải nằm trong thư mục data/raw.")
            return 1

        if not input_path.is_file() or input_path.suffix.lower() != ".wav":
            print(f"Lỗi: Không tìm thấy file WAV {input_path}.")
            return 1

        input_files = [input_path]
    else:
        input_files = sorted(
            path
            for path in raw_dir.rglob("*")
            if path.is_file() and path.suffix.lower() == ".wav"
        )

    if not input_files:
        print(f"Không tìm thấy file WAV nào trong {raw_dir}.")
        return 1

    successful = 0
    failed = 0
    skipped = 0
    filter_cache = {}

    print(f"Tìm thấy {len(input_files)} file WAV.")

    for input_path in input_files:
        relative_path = input_path.relative_to(raw_dir)

        # Giữ thư mục dây đàn và thêm hậu tố để phân biệt file đã xử lý.
        output_name = f"{input_path.stem}_processed.wav"
        output_path = processed_dir / relative_path.parent / output_name

        if output_path.exists():
            print(f"\n[BỎ QUA] Đã có file đầu ra: {output_path}")
            skipped += 1
            continue

        try:
            sample_rate, signal = load_wav(input_path)

            fir_taps = None
            if not args.no_filter:
                if sample_rate not in filter_cache:
                    h, _, info = design_fir_bandpass_kaiser(
                        sample_rate,
                        args.fc1,
                        args.fc2,
                        args.delta_omega,
                        delta_p=DEFAULT_DELTA_P,
                        delta_s=DEFAULT_DELTA_S,
                    )
                    if not info["specs"]["passed"]:
                        raise ValueError(
                            f"Bộ lọc FIR chưa đạt chỉ tiêu ở {sample_rate} Hz "
                            f"(As={info['specs']['actual_As_db']:.2f} dB)."
                        )
                    filter_cache[sample_rate] = (h, info)
                    print(
                        f"\n[FIR Kaiser @ {sample_rate} Hz] "
                        f"fc1={args.fc1} Hz, fc2={args.fc2} Hz, "
                        f"delta_omega={args.delta_omega}, N={info['N']}, "
                        f"beta={info['beta']:.4f}, "
                        f"As={info['specs']['actual_As_db']:.2f} dB"
                    )
                fir_taps = filter_cache[sample_rate][0]

            signal_processed, onset_index, frame_start, frame_end, frame = (
                preprocess_audio(
                    signal,
                    sample_rate,
                    frame_duration_ms=args.frame_ms,
                    attack_skip_ms=args.skip_ms,
                    fir_taps=fir_taps,
                )
            )

            save_processed_wav(output_path, sample_rate, frame)

            print(f"\n[THÀNH CÔNG] {relative_path}")
            print(f"  Sampling rate: {sample_rate} Hz")
            print(f"  Thời lượng bản ghi: {len(signal) / sample_rate:.3f} giây")
            print(f"  Onset ước lượng: {onset_index / sample_rate:.3f} giây")
            print(f"  Frame bắt đầu: {frame_start / sample_rate:.3f} giây")
            print(f"  Frame kết thúc: {frame_end / sample_rate:.3f} giây")
            print(f"  Độ dài frame: {len(frame)} mẫu")
            print(f"  File đầu ra: {output_path}")

            successful += 1

        except (ValueError, TypeError, OSError, EOFError, NotImplementedError) as error:
            print(f"\n[LỖI] {relative_path}")
            print(f"  {error}")
            failed += 1

    print("\n--- KẾT QUẢ ---")
    print(f"Thành công: {successful}")
    print(f"Bỏ qua vì file đầu ra đã tồn tại: {skipped}")
    print(f"Không xử lý được: {failed}")

    if failed > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())