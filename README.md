# NT532 — Lab 05: Ứng dụng nhận diện khuôn mặt trong mô hình IoT

Ứng dụng nhận diện khuôn mặt theo kiến trúc **edge computing**: Raspberry Pi đọc camera và gửi ảnh lên PC/Laptop làm edge server, server chạy MTCNN + FaceNet + SVM rồi trả kết quả về cho Pi hiển thị.

**Môn:** Công nghệ Internet of Things hiện đại — **GVHD:** Phan Trung Phát

---

## Kiến trúc

```
Raspberry Pi 4                    Edge Server (PC/Laptop)
┌────────────────┐                ┌──────────────────────────┐
│ Camera v2.1    │                │ Flask API  POST /recog   │
│      ↓         │   HTTP POST    │      ↓                   │
│ Nén JPEG       │ ─────────────► │ MTCNN  (phát hiện mặt)   │
│ + Base64       │                │      ↓                   │
│                │                │ FaceNet (embedding 512-D)│
│ Hiển thị       │ ◄───────────── │      ↓                   │
│ kết quả        │   tên người    │ SVM    (phân lớp)        │
└────────────────┘                └──────────────────────────┘
```

## Cấu trúc thư mục

```
.
├── src/                      # Mã nguồn edge server
│   ├── face_rec_flask.py     #   Flask API, endpoint /recog
│   ├── classifier.py         #   Trích embedding + huấn luyện SVM
│   ├── align_dataset_mtcnn.py#   Tiền xử lý dataset
│   ├── facenet.py            #   Thư viện lõi
│   └── align/                #   MTCNN (detect_face.py + det1/2/3.npy)
├── client.py                 # Chạy trên Raspberry Pi
├── danhgia_endtoend.py       # Đo độ chính xác đầu-cuối
├── Models/                   # (không có trong repo — xem bên dưới)
├── Dataset/                  # (không có trong repo — xem bên dưới)
├── BAO_CAO.md                # Báo cáo Yêu cầu 1, 2, 3
├── PHAN_TICH_MA_NGUON.md     # Báo cáo Yêu cầu 4 — phân tích mã nguồn
└── HUONG_DAN_CHAY.md         # Hướng dẫn vận hành chi tiết
```

## Hai thứ không có trong repo

**`Models/`** — mô hình quá nặng cho git (`.pb` 92 MB, checkpoint 107 MB vượt giới hạn 100 MB của GitHub). Tải `20180402-114759.pb` từ [link Drive của bài thực hành](https://drive.google.com/drive/folders/1pGjoz7Glhb6JbjHpktzfSfmzIIxIOms) rồi đặt vào `Models/`. File `facemodel.pkl` sẽ được sinh ra ở Bước 5.

**`Dataset/`** — chứa ảnh khuôn mặt thật của các thành viên. Không công bố lên GitHub vì đây là dữ liệu sinh trắc học. Tự tạo theo cấu trúc:

```
Dataset/raw/<TenThanhVien>/*.jpg      # tối thiểu 15–20 ảnh mỗi người
```

Tên thư mục chính là nhãn hiển thị khi nhận diện.

---

## Cài đặt

### Edge server (PC/Laptop)

```bash
uv sync                                  # hoặc: pip install -r requirements.txt
```

### Raspberry Pi

```bash
sudo apt install -y python3-opencv python3-picamera2 python3-requests
```

Pi **không cần** TensorFlow — toàn bộ phần tính toán nặng nằm ở edge server.

---

## Chạy

```bash
# Bước 4 — tiền xử lý (trên laptop)
python src/align_dataset_mtcnn.py Dataset/raw Dataset/processed \
    --image_size 160 --margin 32 --random_order --gpu_memory_fraction 0.25

# Bước 5 — huấn luyện SVM (trên laptop)
python src/classifier.py TRAIN Dataset/processed \
    Models/20180402-114759.pb Models/facemodel.pkl --batch_size 1000

# Đánh giá độ chính xác
python src/classifier.py CLASSIFY Dataset/processed \
    Models/20180402-114759.pb Models/facemodel.pkl --batch_size 1000

# Bước 6 — edge server (trên laptop)
python src/face_rec_flask.py

# Bước 7 — demo (trên Raspberry Pi, cần VNC để thấy cửa sổ)
python3 client.py http://<IP_EDGE_SERVER>:8000
```

> Nếu edge server chạy trong **WSL2**, Raspberry Pi không kết nối thẳng vào được vì WSL2 nằm sau NAT. Cần `netsh portproxy` trên Windows — xem `HUONG_DAN_CHAY.md`.

---

## Kết quả đạt được

| Phép đo | Kết quả |
|---|---|
| Tiền xử lý (Bước 4) | 29/29 ảnh align thành công |
| Độ chính xác trên toàn bộ dữ liệu | **100%** (29/29) |
| Độ chính xác trên tập test độc lập | **100%** (9/9) |
| Độ chính xác đầu-cuối qua HTTP | **82,8%** (24/29) |
| Thời gian nhận diện từ Raspberry Pi | **230–235 ms** sau warm-up |

---

## Các sửa đổi so với mã nguồn gốc

Mã nguồn được cung cấp không chạy được trên Python 3.11 + TensorFlow 2.20 + NumPy 2.4. Nhóm sửa **8 dòng** trong `src/face_rec_flask.py`:

| Sửa đổi | Lý do |
|---|---|
| `np.fromstring` → `np.frombuffer` | Hàm cũ đã bị xoá ở NumPy 2.0, mọi request trả HTTP 500 |
| Thêm `cv2.cvtColor(..., COLOR_BGR2RGB)` | MTCNN/FaceNet huấn luyện trên RGB, `cv2.imdecode` trả BGR |
| `cropped = frame` → cắt theo bounding box | Mã gốc bỏ qua kết quả MTCNN, đưa nguyên khung hình vào FaceNet |
| Kẹp toạ độ bằng `np.maximum`/`np.minimum` | MTCNN có thể trả toạ độ âm khi mặt sát mép ảnh |

Chi tiết đầy đủ trong `PHAN_TICH_MA_NGUON.md`.

`client.py` được cung cấp chỉ là stub 28 dòng đọc một file ảnh cố định — nhóm mở rộng để đọc camera, đo thời gian và hiển thị kết quả (Yêu cầu 2 và 3).

---

## Nguồn

Mã nguồn gốc dựa trên [davidsandberg/facenet](https://github.com/davidsandberg/facenet) (MIT License).
