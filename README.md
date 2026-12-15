# Nhận diện cao độ và lên dây guitar

Dự án chuẩn bị các đoạn WAV nốt đơn để phân tích cao độ bằng FFT và tự tương quan (Autocorrelation, viết tắt là ACF). Với mỗi lần gảy, chương trình đọc WAV, chuyển về mono, loại DC offset, tìm điểm bắt đầu của tiếng đàn và lưu một đoạn dài tối thiểu **1 giây**. Script kiểm tra dùng pYIN để đối chiếu cao độ trước và sau khi cắt.

Bộ lên dây có hai phương pháp đo tần số cơ bản từ WAV, gồm YIN dựa trên chu kỳ và tổng phổ điều hòa qua FFT. Cả hai tính độ lệch so với nốt đích để chỉ dẫn chỉnh dây. Xem [cách chạy và giải thích thuật toán](#7-nhận-diện-cao-độ-và-chỉnh-dây).

## 1. Cài đặt trên Windows

Cài Python 3 nếu máy chưa có. Mở thư mục gốc `Project` trong VS Code, chọn **Terminal → New Terminal** và dùng PowerShell. Khi đứng đúng thư mục, bạn sẽ thấy `requirements.txt`, `src` và `scripts` trong Explorer. Nếu gõ `python` và thấy dấu `>>>`, hãy gõ `exit()` để trở về PowerShell trước khi chạy các lệnh bên dưới. [Tải Python cho Windows](https://www.python.org/downloads/windows/)

```powershell
Set-Location -LiteralPath 'D:\DSP\Project'
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Đổi `D:\DSP\Project` thành đường dẫn trên máy nếu cần. `.venv` là môi trường Python riêng của dự án, chứa các thư viện được cài cho dự án. Các lệnh ở đây gọi thẳng Python trong `.venv`, vì vậy bạn có thể chạy chúng ngay trong PowerShell. Nếu đã có môi trường ảo, bỏ qua lệnh tạo `.venv`. [Tài liệu Python về môi trường ảo](https://docs.python.org/3/library/venv.html)

NumPy xử lý mảng mẫu và các phép tính như trung bình hay RMS. SciPy đọc và ghi WAV. Nếu `requirements.txt` có Matplotlib và pytest, chúng lần lượt phục vụ việc vẽ đồ thị và chạy kiểm thử. Để dùng script đối chiếu cao độ ở mục 6, cài thêm librosa trong cùng môi trường nếu chưa có:

```powershell
.\.venv\Scripts\python.exe -m pip install librosa
```

## 2. Chuẩn bị dữ liệu và hiểu cấu trúc dự án

```text
Project/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   ├── Dây 1/
│   │   │   └── A4.wav
│   │   ├── ...
│   │   └── Dây 6/
│   └── processed/           # Chương trình tạo khi lưu WAV đầu ra
├── results/
│   └── pitch_check.csv      # Tạo khi chạy kiểm tra cao độ
├── scripts/
│   ├── scripts.py          # Tiền xử lý một file hoặc cả bộ
│   ├── check_pitch.py      # Đối chiếu cao độ bằng pYIN
│   └── tune.py             # Đo cao độ và hướng dẫn chỉnh dây
└── src/
    ├── __init__.py
    ├── audioloader.py      # Đọc WAV, đổi kiểu mẫu và gộp kênh
    ├── preprocessing.py    # Loại DC, lọc FIR Kaiser, tìm onset, cắt frame và lưu WAV
    ├── pitch_detection.py  # Chọn YIN/FFT, chia khung và tổng hợp kết quả
    ├── spectral_pitch.py   # Nhận diện trong miền tần số bằng tổng phổ điều hòa
    └── tuning.py           # Đổi Hz sang nốt và tính độ lệch cent
```

Đưa sáu thư mục đã cắt từ `D:\DSP\Filter` vào `data/raw/`. Trong dự án này, `raw` là các **file từng lần gảy đã tách từ bản thu dài**. Giữ bản thu dài riêng để đối chiếu lời đọc tên nốt, số dây và thứ tự thu.

- Mỗi WAV đầu vào nên có một lần gảy. Giữ một khoảng nền ngắn trước tiếng gảy nếu có, rồi giữ đủ phần tiếng đàn phía sau. Khi cắt trong Audacity, nghe lại để loại tiếng đọc nhãn và tránh lấy sang lần gảy kế tiếp.
- Có thể dùng WAV mono hoặc stereo. Code đọc sampling rate từ WAV. Dùng cùng sampling rate cho cả bộ nếu quy trình xuất file của bạn cho phép. Ví dụ trong tài liệu này dùng `44.100 Hz`.
- Giữ tên nốt và quãng tám ở đầu tên file, ví dụ `G2.wav`, `E2_01.wav` hoặc `F#2_02.wav`. Script kiểm tra cũng hiểu `Fs2` là F♯2. Nếu thêm số lần thu hoặc thông tin khác sau tên nốt, ngăn cách bằng dấu gạch dưới, dấu gạch ngang hoặc dấu cách.
- Dùng thư mục để ghi **dây đã chơi**, còn tên file để ghi **cao độ dự kiến**. Cùng nốt A2 có thể chơi trên dây 5 buông hoặc dây 6 phím 5. Muốn xác minh dây, hãy dựa vào bản thu gốc hoặc thông tin của người chơi.

## 3. Các khái niệm xử lý tín hiệu dùng trong code

### Mẫu, biên độ và sampling rate

Microphone biến dao động âm thanh thành tín hiệu điện. Khi ghi âm, hệ thống đo tín hiệu ở các thời điểm cách đều nhau. Mỗi giá trị đo là một **mẫu**. Dãy mẫu theo thời gian tạo thành **waveform**, tức đường sóng bạn thấy trong Audacity. Trục ngang là thời gian và trục dọc là biên độ mẫu. Mẫu âm và mẫu dương thể hiện hai hướng dao động quanh mức tham chiếu.

**Sampling rate** là số mẫu ghi mỗi giây. Ở `44.100 Hz`, một giây có `44.100` mẫu trên mỗi kênh. Mẫu ở chỉ số `n` nằm tại thời điểm `n / sample_rate` giây, tính từ đầu file. Sampling rate cho biết tần suất đo tín hiệu. **Cao độ** phụ thuộc vào tần số lặp của tiếng đàn. Chẳng hạn, nốt E2 có tần số cơ bản khoảng `82,41 Hz`, nghĩa là dạng sóng lặp gần 82 lần mỗi giây.

Một WAV mono có một dãy mẫu. WAV stereo có hai dãy mẫu trái và phải. Dự án lấy trung bình hai kênh tại từng thời điểm để tạo tín hiệu mono. Nếu hai kênh có các thành phần lệch pha mạnh, biên độ của các thành phần đó có thể giảm sau khi gộp.

### DC và DC offset

**DC** là viết tắt của *Direct Current*. Trong xử lý tín hiệu, thành phần DC là phần **không đổi theo thời gian**, tương ứng tần số `0 Hz`. Khi waveform dao động quanh một mức khác 0, độ lệch đó được gọi là **DC offset**. Ví dụ:

```text
Mẫu đo được:          [ 0,3   0,5   0,7 ]
Trung bình (offset):           0,5
Sau khi trừ offset:   [-0,2   0,0   0,2 ]
```

Code ước lượng DC bằng trung bình của **toàn file mono**, rồi trừ giá trị này khỏi từng mẫu:

```text
signal_dc[n] = signal[n] − mean(signal)
```

Sau phép trừ, trung bình của toàn file gần 0. Phần dao động quanh đường giữa vẫn có cùng khoảng cách giữa các mẫu, nên thao tác này đưa waveform về quanh 0 mà không đổi tốc độ dao động. Trừ DC giúp giảm đóng góp tại `0 Hz` trong phổ của đoạn được trừ trung bình và giảm phần năng lượng nền do offset khi tính RMS. Một frame cắt ra vẫn có thể có trung bình khác 0 vì code đã trừ trung bình trên cả file. Tiếng ù, lời nói và tiếng dây khác đều là tín hiệu biến thiên theo thời gian, nên vẫn có thể xuất hiện sau bước này.

### Bộ lọc dải thông FIR (cửa sổ Kaiser)

Để giữ lại dải tần số hữu ích của tiếng đàn guitar và loại bỏ nhiễu ngoài dải (nhiễu tần thấp như tiếng ù hoặc nhiễu rít tần cao) mà không làm méo pha dạng sóng, `preprocessing.py` cài đặt sẵn bộ lọc **FIR thông dải Loại I** (chiều dài lẻ `N`, đối xứng chẵn quanh tâm `alpha = (N − 1) / 2`, pha tuyến tính) thiết kế theo phương pháp **cửa sổ Kaiser**.

- **Thiết kế (`design_fir_bandpass_kaiser()`):** Quy đổi `fc1_hz`, `fc2_hz` sang tần số góc chuẩn hóa `omega_c1`, `omega_c2`. Từ độ gợn sóng cho phép (`delta_p`, `delta_s`) và độ rộng dải quá độ `delta_omega`, hàm tính độ suy hao `A = −20 log₁₀(min(delta_p, delta_s))`, tham số hình dạng `beta` và chiều dài lẻ `N`, rồi nhân đáp ứng xung lý tưởng `hd` với cửa sổ Kaiser `w` (dùng hàm Bessel `bessel_i0()`). Đáp ứng tần số được kiểm tra bằng rFFT đệm không; nếu chưa đạt chỉ tiêu, `N` tự động tăng thêm `2` mẫu cho đến khi đạt.
- **Áp dụng lọc (`apply_fir_bandpass()`):** Đệm phản chiếu (`reflect`) thêm `alpha` mẫu ở hai đầu tín hiệu rồi thực hiện tích chập `valid`. Cách này giữ nguyên độ dài tín hiệu, giảm méo biên và bù đúng độ trễ nhóm `alpha` mẫu để vị trí onset không bị lệch.

Trong `preprocess_audio()`, bước lọc FIR chạy ngay sau `remove_dc_offset()` khi truyền `fir_taps`. Khi chạy qua `scripts/scripts.py`, chương trình mặc định thiết kế và áp dụng bộ lọc FIR Kaiser với `fc1 = 60 Hz`, `fc2 = 500 Hz` và `delta_omega = 0,004 rad/mẫu` (bao phủ dải tần số cơ bản của nốt đơn guitar trong bộ dữ liệu từ D♯2 khoảng `77,8 Hz` đến A4 `440 Hz`, đồng thời loại nhiễu ngoài dải); có thể đổi các thông số này qua tham số dòng lệnh hoặc tắt bằng `--no-filter`.

### RMS và onset

**RMS** (*Root Mean Square*) đo độ lớn của tín hiệu trong một đoạn ngắn. Đầu tiên bình phương các mẫu để giá trị âm và dương cùng đóng góp. Sau đó lấy trung bình rồi lấy căn bậc hai. Ví dụ, hai mẫu `−0,5` và `+0,5` có trung bình bằng 0 nhưng RMS bằng `0,5`.

```text
RMS = sqrt(mean(window ** 2))
```

Chương trình tính RMS cho các cửa sổ dài **20 ms**, bắt đầu cách nhau **10 ms**. Ở `44.100 Hz`, mỗi cửa sổ có `882` mẫu và dịch `441` mẫu. Hai cửa sổ liền nhau chồng lên một nửa. Code dùng các cửa sổ có đủ số mẫu.

**Onset** là mốc ước lượng khi tiếng gảy bắt đầu. Code chọn **đầu cửa sổ đầu tiên** có RMS lớn hơn cả hai mức sau:

- `0,01` trên thang biên độ của tín hiệu.
- `10%` RMS cao nhất trong file.

Nếu RMS cao nhất là `0,30`, ngưỡng thực tế là `max(0,01; 0,10 × 0,30) = 0,03`. Cửa sổ vượt ngưỡng có thể bắt đầu hơi sớm rồi chứa tiếng gảy ở phần cuối, nên onset là mốc xấp xỉ. Tiếng nói hoặc va chạm đủ lớn cũng có thể vượt ngưỡng. Vì vậy, phần cắt dữ liệu trong Audacity có ảnh hưởng trực tiếp đến kết quả.

### Attack, phần ngân và frame đầu ra

**Attack** là phần quá độ ngay khi gảy dây. Trong khoảng này, biên độ và thành phần tần số có thể thay đổi nhanh. Chương trình mặc định bỏ qua **100 ms sau onset ước lượng** để ưu tiên lấy phần tiếng đàn đang ngân. Sau đó chương trình cắt **1.000 ms** làm frame đầu ra.

```text
File đầu vào:  [ khoảng nền ][ gảy ][           tiếng đàn ngân           ]
                               ↑
                         onset ước lượng
                               |100 ms|<--------- frame 1 giây --------->|
```

Ở `44.100 Hz`, frame 1 giây có **44.100 mẫu**. Với cấu hình mặc định, cần còn ít nhất **1,1 giây từ onset ước lượng đến cuối file nguồn**. Nếu thiếu mẫu, chương trình báo lỗi cho file đó. WAV đầu ra lưu các mẫu thật được cắt từ tín hiệu đã loại DC, ở dạng **mono float32** và giữ sampling rate gốc.

### FFT, tự tương quan và họa âm

- **FFT** là cách tính phổ tần số. Trong phổ, các đỉnh cho biết thành phần nào mạnh. Tiếng guitar thường có **tần số cơ bản** `f₀` và các **họa âm** gần `2f₀`, `3f₀`, v.v. Ví dụ với C4 khoảng `261,63 Hz`, các họa âm đầu có thể xuất hiện gần `523` và `785 Hz`. Đỉnh mạnh nhất có thể là một họa âm, vì vậy nên đọc cả cụm đỉnh. Khi FFT dùng toàn bộ 1 giây mẫu mà không đệm thêm, khoảng cách giữa các bin là `1 Hz`. Độ chính xác ước lượng còn phụ thuộc vào cửa sổ, độ nhiễu và cách chọn đỉnh.
- **Tự tương quan (ACF)** đo mức giống nhau giữa tín hiệu và bản sao của nó sau khi dịch một số mẫu. Nếu tín hiệu lặp sau khoảng `L` mẫu, tần số có thể ước lượng bằng `f₀ ≈ sample_rate / L`. Ở `44.100 Hz`, E2 có chu kỳ gần `535` mẫu. Chọn nhầm điểm lặp dài gấp đôi có thể cho kết quả thấp một quãng tám.
- **pYIN** là bộ dò cao độ được gọi trong `check_pitch.py` để đối chiếu dữ liệu. Bộ lên dây ở mục 7 có YIN và tổng phổ điều hòa qua FFT, được cài đặt bằng NumPy và SciPy. [Tài liệu librosa về ước lượng tần số cơ bản](https://librosa.org/doc/dev/auto_tutorials/01-intro/03-f0.html)

## 4. Code thực hiện các bước

| Hàm hoặc file | Công việc |
|---|---|
| `audioloader.py → load_wav()` | Dùng SciPy đọc WAV. Chuyển PCM số nguyên sang float theo thang của kiểu dữ liệu. Ví dụ `int16` được chia cho `32768`. Với PCM không dấu, đưa mức giữa về 0 rồi đổi thang. WAV đã là float giữ thang biên độ. Hàm kiểm tra file rỗng, giá trị không hữu hạn và số kênh, sau đó trả về `sample_rate, signal`. |
| `preprocessing.py → remove_dc_offset()` | Kiểm tra tín hiệu mono và trừ trung bình toàn file. |
| `preprocessing.py → bessel_i0(), kaiser_beta(), kaiser_window()` | Tính hàm Bessel `I₀`, tham số hình dạng `beta` và tạo cửa sổ Kaiser độ dài `N`. |
| `preprocessing.py → ideal_bandpass_impulse()` | Tính đáp ứng xung lý tưởng của bộ lọc thông dải đối xứng qua tâm `alpha`. |
| `preprocessing.py → compute_fir_frequency_response(), evaluate_bandpass_specs()` | Tính đáp ứng tần số bằng rFFT đệm không và kiểm tra sai số dải thông, dải chặn. |
| `preprocessing.py → design_fir_bandpass_kaiser()` | Thiết kế bộ lọc FIR thông dải Loại I bằng cửa sổ Kaiser và tự tăng `N` khi cần. |
| `preprocessing.py → apply_fir_bandpass()` | Đệm phản chiếu `alpha` mẫu hai đầu và tích chập `valid` để lọc và bù trễ pha tuyến tính. |
| `preprocessing.py → short_time_rms()` | Duyệt các cửa sổ ngắn và trả về chỉ số đầu cửa sổ cùng giá trị RMS tương ứng. |
| `preprocessing.py → detect_onset()` | Tính ngưỡng RMS, rồi trả về vị trí đầu cửa sổ đầu tiên vượt ngưỡng. Nếu không tìm thấy, hàm báo lỗi. |
| `preprocessing.py → preprocess_audio()` | Điều phối loại DC, lọc FIR thông dải (nếu truyền `fir_taps`) và tìm onset. Đổi thời gian bỏ attack và độ dài frame sang số mẫu, kiểm tra đủ dữ liệu rồi cắt. Trả về `signal_processed, onset_index, frame_start, frame_end, frame`. `frame_end` là biên phải, nên số mẫu bằng `frame_end - frame_start`. |
| `preprocessing.py → save_processed_wav()` | Tạo thư mục đích khi cần và ghi frame thành WAV mono float32. Phép đổi kiểu có thể làm tròn nhẹ giá trị mẫu. Bộ nhận diện FFT áp dụng cửa sổ Hann khi phân tích từng khung. |
| `scripts/scripts.py → main()` | Đọc tham số dòng lệnh, thiết kế bộ lọc FIR Kaiser theo từng sampling rate (`--fc1`, `--fc2`, `--delta-omega`, mặc định `60–500 Hz`, `0,004`; tắt bằng `--no-filter`), duyệt WAV trong `data/raw/`, gọi `preprocess_audio()` và lưu file `_processed.wav`. |
| `scripts/check_pitch.py → note_from_filename(), measure_pitch(), main()` | Đọc nhãn nốt từ tên, đo cao độ cho từng cặp raw và processed, tính độ lệch và xuất CSV. |

## 5. Chạy tiền xử lý

Chạy các lệnh từ thư mục gốc `Project`. Trong `-m scripts.scripts`, phần đầu là thư mục `scripts` của dự án, phần sau là file `scripts.py` bỏ đuôi `.py`.

**Xem tham số và chạy thử một file**:

```powershell
.\.venv\Scripts\python.exe -m scripts.scripts --help
.\.venv\Scripts\python.exe -m scripts.scripts --file "Dây 1/A4.wav" --frame-ms 1000 --skip-ms 100
```

Đường dẫn sau `--file` tính từ `data/raw/`. Thay tên ví dụ bằng tên thực tế và giữ dấu ngoặc kép khi đường dẫn có khoảng trắng. Kết quả của ví dụ là `data/processed/Dây 1/A4_processed.wav`.

**Chạy toàn bộ sáu dây**:

```powershell
.\.venv\Scripts\python.exe -m scripts.scripts --frame-ms 1000 --skip-ms 100
```

Lệnh trên chạy trọn quy trình tiền xử lý trong `preprocess_audio()` cho toàn bộ dữ liệu chỉ trong một lần chạy: loại DC offset, lọc dải thông FIR Kaiser (mặc định `--fc1 60`, `--fc2 500`, `--delta-omega 0.004`), ước lượng onset theo RMS, bỏ đoạn attack và cắt frame đầu ra. Sau đó bạn chỉ cần chạy tiếp bước kiểm tra hoặc nhận diện cao độ ở mục 6 và mục 7. Nếu muốn đổi dải lọc hoặc bỏ qua bước lọc FIR để đối chiếu, thêm `--fc1`, `--fc2`, `--delta-omega` hoặc `--no-filter`.

Script bỏ qua đầu ra đã tồn tại. Nếu `data/processed/` đang chứa bộ 200 ms hoặc bộ chạy với thông số cũ, đổi tên thư mục đó để lưu riêng trước khi tạo bộ mới. Nếu chỉ muốn làm lại một nốt, chuyển riêng file processed cũ của nốt đó ra khỏi thư mục đầu ra, rồi chạy lại với `--file`.

| Khi terminal báo | Cách xử lý |
|---|---|
| `No module named 'src.audioloader'` | Kiểm tra đang đứng ở thư mục gốc và tên file khớp dòng import. Nếu file tên `audio_loader.py`, dùng `from src.audio_loader import load_wav`. |
| `Không tìm thấy file WAV` | Kiểm tra tên file, thư mục dây và đường dẫn sau `--file`. |
| `Không phát hiện được onset` | Mở file raw và nghe xem tiếng gảy có đủ rõ không. Kiểm tra khoảng yên lặng đầu file và xem lại mức RMS của tín hiệu. |
| `Sau khi bỏ attack chỉ còn ... giây` | Cắt lại từ bản thu dài nếu còn đủ tiếng ngân. Nếu buộc phải giảm `--skip-ms` cho riêng một file, ghi lại tham số đó để biết frame bắt đầu sớm hơn các mẫu khác. |
| `[BỎ QUA] Đã có file đầu ra` | Đối chiếu thời lượng và thông số của file cũ. Chuyển file cũ ra nếu cần tạo lại. |

## 6. Kiểm tra kết quả

### Kiểm tra file và vị trí cắt

1. Đọc tổng số `Thành công`, `Bỏ qua` và `Không xử lý được` trong terminal. Đối chiếu với số WAV trong `data/raw/`.
2. Với vài file đại diện ở các dây khác nhau, kiểm tra số mẫu. Frame **1 giây ở 44.100 Hz** phải có **44.100 mẫu**. Dùng `Frame bắt đầu` và `Frame kết thúc` trong terminal để xác định đúng phần bản ghi được lấy.
3. Nghe file processed trong Audacity. Kiểm tra đoạn cắt có tiếng đàn đủ rõ, gồm đúng lần gảy cần phân tích và nằm ngoài phần lời nói. Nếu đoạn đầu ra có vấn đề, mở file raw tương ứng để xem onset đã được chọn ở đâu.

### Đối chiếu cao độ của toàn bộ dữ liệu

```powershell
.\.venv\Scripts\python.exe -m scripts.check_pitch
```

Mở `results/pitch_check.csv` trong Excel. Script ghép mỗi WAV raw với WAV processed cùng thư mục dây, thêm hậu tố `_processed` vào tên. Nếu lưu processed ở thư mục khác, cập nhật `PROCESSED_DIR` trong `check_pitch.py`.

pYIN đọc mỗi file dưới dạng mono ở `22.050 Hz` trong bộ nhớ. Nó xét các khung dài `2.048` mẫu, khoảng `93 ms`, dịch `256` mẫu, khoảng `11,6 ms`. Mỗi khung có thể có một ước lượng cao độ trong dải `55–880 Hz`. Script lấy **trung vị của các khung có cao độ** để đại diện cho mỗi file. Vì đo cả file raw và đoạn processed, các giá trị trung vị có thể đến từ những phần khác nhau của tiếng đàn.

| Cột | Cách đọc |
|---|---|
| `raw_hz` và `processed_hz` | Tần số cơ bản trung vị đo được trên từng file. |
| `not_do_duoc` | Nốt chuẩn gần nhất với tần số đo được của processed. |
| `lech_so_voi_raw_cent` | Độ lệch giữa processed và raw. Script đánh dấu khi vượt `20 cent` theo trị tuyệt đối. |
| `lech_so_voi_nhan_cent` | Độ lệch giữa processed và nốt ghi trong tên file. Script đánh dấu từ `50 cent` theo trị tuyệt đối. |
| `processed_giay` và `khung_co_cao_do_pct` | Thời lượng và tỷ lệ khung processed được pYIN gán cao độ. Script đánh dấu khi thời lượng dưới 1 giây hoặc tỷ lệ này dưới 50%. |
| `kiem_tra` | Trạng thái dùng để lọc các dòng cần nghe lại, đối chiếu nhãn hoặc tìm đầu ra bị thiếu. |

**Cent** là đơn vị đo khoảng cách cao độ theo tỷ lệ tần số. Một bán cung bằng **100 cent** và một quãng tám bằng **1.200 cent**. Script dùng `1200 × log₂(f_đo / f_tham_chiếu)`. Giá trị dương nghĩa là đo cao hơn tham chiếu, giá trị âm nghĩa là thấp hơn.

## 7. Nhận diện cao độ và chỉnh dây

### Chạy trên WAV

Mở PowerShell ở thư mục gốc của project. Để chỉnh dây, gảy **một dây buông** và chọn số dây bằng `--string`. Dây 1 là dây mỏng nhất. Tùy chọn `--raw` gọi phần tiền xử lý hiện có trước khi đo.

```powershell
.\.venv\Scripts\python.exe -m scripts.tune "data/processed/Dây 6/E2_01_processed.wav" --string 6
.\.venv\Scripts\python.exe -m scripts.tune "data/raw/Dây 6/D#2_01.wav" --raw --string 6
.\.venv\Scripts\python.exe -m scripts.tune "data/processed/Dây 1/A4_processed.wav"
.\.venv\Scripts\python.exe -m scripts.tune "data/processed/Dây 6/E2_01_processed.wav" --string 6 --method fft
```

Bộ nhận diện có `--method yin` và `--method fft`. Mặc định là `yin`. Dùng cùng WAV, số dây và dung sai khi đối chiếu hai phương pháp.

Bỏ `--string` để xem nốt gần nhất và độ lệch so với nốt đó, chẳng hạn khi phân tích một nốt bấm phím. Khi có `--string 6`, mục tiêu luôn là E2. Bản thu `D#2_01.wav` đo được khoảng **77,44 Hz (D♯2)**, thấp hơn E2 **107,62 cent**, nên chương trình chỉ dẫn **siết dây**. Có thể đổi dung sai mặc định ±5 cent bằng `--tolerance`.

| Dây buông | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| Nốt chuẩn | E4 | B3 | G3 | D3 | A2 | E2 |
| Tần số (Hz) | 329,63 | 246,94 | 196,00 | 146,83 | 110,00 | 82,41 |

### Phương pháp 1: dùng YIN để tìm chu kỳ

1. **Chia khung và kiểm tra mức tín hiệu.** `estimate_pitch()` nhận tín hiệu mono và sampling rate gốc, trừ DC rồi chia khung. Với dải mặc định 55–880 Hz, khung dài 120 ms và dịch 30 ms. Khung 120 ms chứa gần 10 chu kỳ của E2 và WAV dài một giây cho 30 khung đầy đủ. Code bỏ qua khung có RMS quanh mức trung bình không vượt 0,001 trên thang biên độ WAV đã chuyển sang float.
2. **Tính sai khác tại các độ trễ.** `_yin_difference()` dùng `d(τ) = Σ[x[n] − x[n+τ]]²`, với cùng số hạng ở mọi độ trễ `τ`. Nếu dịch khoảng một chu kỳ, hai dãy mẫu gần trùng nhau và `d(τ)` nhỏ. Khai triển bình phương cho hai tổng năng lượng và một tích chéo. Code lấy hai tổng năng lượng từ tổng tích lũy của `x²` và tính tích chéo ở các độ trễ bằng tương quan qua FFT. FFT ở đây phục vụ phép tính độ giống nhau theo độ trễ.
3. **Chọn độ trễ từ hàm sai khác chuẩn hóa.** `_estimate_frame()` chia `d(τ)` cho trung bình của `d(1), …, d(τ)`. Trong các đáy cục bộ, code chọn đáy đầu tiên có giá trị chuẩn hóa dưới 0,10. Hai hoặc ba lần chu kỳ cũng có thể cho đáy sâu. Chọn đáy đầu tiên giúp giảm lỗi chọn các bội đó. Khung bị bỏ qua nếu thiếu đáy đạt ngưỡng hoặc tần số ước lượng nằm ngoài dải tìm kiếm. [Bài báo gốc về YIN của de Cheveigné và Kawahara](https://www.ee.columbia.edu/~dpwe/papers/deChevK02-yin.pdf)
4. **Nội suy chu kỳ và đổi sang Hz.** Vị trí đáy ban đầu là một số nguyên mẫu. Code dùng giá trị sai khác ở đáy và hai điểm liền kề để nội suy parabol, rồi tính `f₀ = sample_rate / độ_trễ_nội_suy`. Ví dụ, khoảng 535,1 mẫu ở 44.100 Hz tương ứng với khoảng 82,41 Hz.
5. **Kiểm tra độ ổn định giữa các khung.** Code lấy trung vị của các tần số hợp lệ và giữ các khung nằm trong ±30 cent quanh trung vị. Nếu nhóm này chiếm hơn một nửa tổng số khung, trung vị của nhóm là kết quả cuối cùng. Nếu thiếu đồng thuận, hàm trả về `None` và CLI yêu cầu gảy lại.

### Phương pháp 2: dùng FFT và tổng phổ điều hòa

Hàm `estimate_spectral_frame()` trong `src/spectral_pitch.py` nhận một khung và tìm cấu trúc điều hòa trong phổ. Ý tưởng là một nốt có các đỉnh gần `f₀, 2f₀, 3f₀, …`, nên có thể chấm điểm mỗi tần số ứng viên bằng tổng đóng góp của những thành phần này. [Tài liệu Harmonic Summation của AudioLabs](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C8/C8S2_SalienceRepresentation.html)

1. **Nhân cửa sổ Hann.** Trừ trung bình khung rồi nhân `w[n] = 0,5 − 0,5 cos(2πn/(N−1))`. Việc giảm biên độ ở hai đầu khung giúp giảm rò rỉ phổ khi tính FFT. Dữ liệu WAV gốc vẫn được đọc theo sampling rate của file.
2. **Tính phổ biên độ.** Dùng `rfft` với độ dài `next_fast_len(4N)`. Đệm zero giúp lấy mẫu phổ dày hơn để nội suy vị trí đỉnh. Khả năng phân biệt hai thành phần gần nhau vẫn phụ thuộc thời lượng khung và cửa sổ. Mỗi bin `k` ứng với `k × sample_rate / fft_size` Hz.
3. **Chấm điểm ứng viên.** Với mỗi ứng viên `f` trong 55–880 Hz, nội suy biên độ phổ `A(hf)` tại năm vị trí điều hòa. Điểm được tính theo `S(f) = Σ[h=1..5] sqrt(A(hf)) / sqrt(h)`. Nén căn bậc hai giúp các thành phần yếu đóng góp rõ hơn khi một điều hòa có biên độ lớn. Trọng số `1/sqrt(h)` giảm ảnh hưởng của các bậc cao. Chọn ứng viên có điểm lớn nhất.
4. **Tinh chỉnh các đỉnh.** Với mỗi bậc `h`, tìm đỉnh cục bộ quanh `hf` trong khoảng ±`sample_rate/N` Hz. Giữ đỉnh cao ít nhất 5% đỉnh mạnh nhất trong dải 55–4400 Hz, giới hạn theo Nyquist. Nội suy parabol trên log biên độ ở đỉnh và hai bin kề cho tần số `f_h` chính xác hơn. [Nội suy đỉnh phổ của Julius O. Smith](https://www.dsprelated.com/freebooks/sasp/Quadratic_Interpolation_Spectral_Peaks.html)
5. **Kiểm tra cấu trúc phổ.** Cần có đỉnh bậc 1 hoặc ít nhất hai đỉnh ở các bậc khác. Năng lượng trong vùng ±`2 × sample_rate/N` Hz quanh các đỉnh được giữ phải chiếm ít nhất 60% tổng năng lượng phổ. Các điều kiện này giúp loại khung nhiễu và giảm việc suy diễn tần số thấp từ một đỉnh cao riêng lẻ.
6. **Ước lượng tần số cơ bản.** Khớp các đỉnh theo mô hình `f_h ≈ h f₀` bằng bình phương tối thiểu có trọng số. Với `a_h` là biên độ đỉnh, nghiệm là `f₀ = Σ(a_h h f_h) / Σ(a_h h²)`. Khung được chấp nhận khi tần số cuối cùng nằm trong dải cấu hình.

Các tham số năm điều hòa, trọng số, ngưỡng 5% và ngưỡng 60% là lựa chọn thiết kế của bản cài đặt này. Hàm chỉ dùng mẫu âm thanh và sampling rate để đo, còn tên file dùng cho đối chiếu kết quả thực nghiệm.

### Phần dùng chung của hai phương pháp

Hai phương pháp cùng dùng khung 120 ms, bước dịch 30 ms, ngưỡng RMS 0,001 và kiểm tra đồng thuận ±30 cent quanh trung vị. Cần hơn một nửa tổng số khung đồng thuận. Với đoạn một giây có 30 khung, cần ít nhất 16 khung. `PitchEstimate` trả về tần số, số khung ổn định và tổng số khung.

| Nội dung | YIN | FFT và tổng phổ điều hòa |
|---|---|---|
| Đại lượng trực tiếp tìm kiếm | Độ trễ lặp của dạng sóng | Các vị trí điều hòa trong phổ |
| Vai trò FFT | Tính nhanh tích tương quan trong hàm sai khác | Tạo phổ biên độ để tìm cấu trúc điều hòa |
| Nội suy | Đáy của hàm sai khác | Đỉnh log biên độ phổ |
| Điểm thuận lợi | Khai thác tính tuần hoàn của cả dạng sóng | Quan sát và khai thác vị trí nhiều điều hòa |
| Nguồn sai số | Chọn nhầm chu kỳ, tiếng đàn biến đổi hoặc nhiều nhiễu | Điều hòa yếu, đỉnh nhiễu, lệch tính điều hòa, nhầm quãng tám |

Các tham số khung và độ ổn định giống nhau giúp đối chiếu hai phương pháp trên cùng điều kiện. Bộ hiện tại xử lý WAV một nốt ngoại tuyến. Tốc độ dịch khung mô tả bước phân tích trong file.

### Chỉ dẫn chỉnh dây trong `src/tuning.py`

`tuning_advice()` đổi tần số sang số MIDI theo công thức `69 + 12 × log₂(f₀ / 440)`, trong đó MIDI 69 là A4 ở 440 Hz. Làm tròn số MIDI cho biết nốt gần nhất. Số MIDI của dây buông đã chọn cho biết nốt đích. Tần số đích được tính bằng `440 × 2^((MIDI_đích − 69) / 12)`.

Độ lệch tính theo `1200 × log₂(f₀ / f_đích)`. Với dung sai mặc định, dưới −5 cent thì siết dây để tăng cao độ, trên +5 cent thì nới dây để hạ cao độ, và trong khoảng [−5, +5] cent thì dây đạt yêu cầu. Script `scripts/tune.py` in cả nốt đo được, nốt đích, tần số, số cent và chỉ dẫn.

