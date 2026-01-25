# Drowsiness Detection System

Hệ thống phát hiện buồn ngủ sử dụng webcam và deep learning để theo dõi trạng thái mắt theo thời gian thực.

---

## Mô tả dự án

Dự án này sử dụng công nghệ nhận diện khuôn mặt và deep learning để phát hiện tình trạng buồn ngủ của người dùng (đặc biệt hữu ích cho tài xế). Hệ thống phân tích trạng thái mắt (mở/đóng) và phát cảnh báo âm thanh khi phát hiện dấu hiệu buồn ngủ.

---

## Tính năng

- Phát hiện trạng thái mắt (mở/đóng) theo thời gian thực
- Cảnh báo âm thanh khi phát hiện cả hai mắt đều nhắm
- Hiển thị video với khung màu phản hồi trực quan
- Hỗ trợ bật/tắt âm thanh cảnh báo bằng phím tắt
- Xử lý nhẹ nhàng với webcam độ phân giải thấp

---

## Công nghệ sử dụng

| Thành phần | Công nghệ |
|------------|-----------|
| Xử lý hình ảnh | OpenCV |
| Nhận diện khuôn mặt | face_recognition, dlib |
| Deep Learning | Keras/TensorFlow |
| Âm thanh | Pygame |
| Facial Landmarks | dlib (68 điểm) |

---

## Yêu cầu hệ thống

- Python 3.8 trở lên
- Webcam
- RAM tối thiểu 4GB
- Windows/macOS/Linux

---

## Cài đặt

### 1. Clone repository

```bash
git clone https://github.com/khangnguyen1521/SleepDetection.git
cd SleepDetection
```

### 2. Tạo môi trường ảo (khuyến nghị)

```bash
python -m venv .venv
```

### 3. Kích hoạt môi trường ảo

**Windows:**
```bash
.venv\Scripts\activate
```

**macOS/Linux:**
```bash
source .venv/bin/activate
```

### 4. Cài đặt dependencies

```bash
pip install -r requirements.txt
```

---

## Cấu trúc thư mục

```
SleepDetection/
├── sleep_detect.py                      # Script phát hiện buồn ngủ chính
├── alert.mp3                            # Âm thanh cảnh báo
├── shape_predictor_68_face_landmarks.dat # Model facial landmarks (dlib)
├── weights.149-0.01.hdf5                # Model Keras đã huấn luyện
├── requirements.txt                     # Danh sách thư viện cần cài
├── .gitignore
└── README.md
```

---

## Cách sử dụng

### Chạy chương trình

```bash
python sleep_detect.py
```

### Phím điều khiển

| Phím | Chức năng |
|------|-----------|
| Q | Thoát chương trình |
| M | Bật/Tắt âm thanh cảnh báo |

---

## Cấu hình

Bạn có thể điều chỉnh các tham số trong file `sleep_detect.py`:

```python
SCALE = 0.5              # Tỷ lệ thu nhỏ khung hình (giảm để tăng tốc độ)
ALARM_THRESHOLD = 2      # Ngưỡng số frame mắt nhắm để kích hoạt cảnh báo
```

---

## Cách hoạt động

1. **Nhận diện khuôn mặt**: Sử dụng thư viện face_recognition để xác định vị trí khuôn mặt
2. **Trích xuất vùng mắt**: Sử dụng dlib với 68 facial landmarks để xác định vị trí mắt
3. **Dự đoán trạng thái**: Model Keras phân loại trạng thái mắt (mở = 1, đóng = 0)
4. **Phát cảnh báo**: Nếu cả hai mắt đều nhắm quá ngưỡng cho phép, phát âm thanh cảnh báo

---

## Các file model cần thiết

File model cần tải về và đặt trong thư mục dự án:

| File | Mô tả | Link tải |
|------|-------|----------|
| shape_predictor_68_face_landmarks.dat | Model facial landmarks | [dlib.net](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2) |
| weights.149-0.01.hdf5 | Model phân loại trạng thái mắt | Tự huấn luyện hoặc liên hệ tác giả |

---

## Xử lý lỗi thường gặp

**Lỗi: FileNotFoundError - shape_predictor_68_face_landmarks.dat**
- Tải file model từ link ở trên và giải nén vào thư mục dự án

**Lỗi: Không tìm thấy webcam**
- Kiểm tra kết nối webcam
- Đảm bảo không có ứng dụng khác đang sử dụng webcam

**Lỗi: ModuleNotFoundError**
- Chạy lại `pip install -r requirements.txt`
- Đảm bảo đã kích hoạt môi trường ảo

---

## Tác giả

**Khang Nguyen**
**Tran Dinh Son**

---