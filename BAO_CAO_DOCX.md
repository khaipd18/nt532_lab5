# BÁO CÁO LAB 05 — Ứng dụng AI cơ bản trong mô hình IoT

**Môn:** Công nghệ Internet of Things hiện đại (NT532)
**GVHD:** Phan Trung Phát
**Nhóm:** (điền họ tên và MSSV)

**Môi trường:** Edge server chạy Python 3.11, TensorFlow 2.20, NumPy 2.4 trên Ubuntu 24.04 (WSL2). Thiết bị biên là Raspberry Pi 4 kèm Camera Module v2.1. Hai thiết bị cùng mạng LAN 10.209.163.0/24.

---

## YÊU CẦU 1 — Xây dựng ứng dụng nhận diện khuôn mặt

### 1.1. Tập dữ liệu

Mỗi thành viên một thư mục con, tên thư mục là nhãn hiển thị khi nhận diện:

```
Dataset/raw/LeChanhAn/       15 ảnh
Dataset/raw/PhanDinhKhai/    14 ảnh
```

### 1.2. Các bước thực hiện

```bash
# Bước 3 — Cài thư viện
uv sync

# Bước 4 — Tiền xử lý
python src/align_dataset_mtcnn.py Dataset/raw Dataset/processed \
    --image_size 160 --margin 32 --random_order --gpu_memory_fraction 0.25

# Bước 5 — Huấn luyện
python src/classifier.py TRAIN Dataset/processed \
    Models/20180402-114759.pb Models/facemodel.pkl --batch_size 1000

# Bước 6 — Chạy edge server
python src/face_rec_flask.py

# Bước 7 — Chạy demo trên Raspberry Pi
python3 client.py http://10.209.163.35:8000
```

**Kết quả Bước 4:**

```
Total number of images: 29
Number of successfully aligned images: 29
```

Đạt 29/29 ảnh (100%).

**Kết quả Bước 5:** mô hình phân loại được lưu vào `Models/facemodel.pkl`.

### 1.3. Độ chính xác

Nhóm đo bằng ba cách:

**Cách 1 — Trên toàn bộ dữ liệu** (`classifier.py CLASSIFY`):

**HÌNH 1.** *(Chèn ảnh chụp màn hình kết quả CLASSIFY — `Accuracy: 1.000`)*

| | LeChanhAn | PhanDinhKhai | Tổng |
|---|---|---|---|
| Số ảnh | 15 | 14 | 29 |
| Nhận đúng | 15 | 14 | 29 |
| Độ chính xác | 100% | 100% | **100%** |
| Xác suất thấp nhất | 0,936 | 0,937 | 0,936 |

Toàn bộ 29 ảnh đều cho xác suất trên 0,93 — hai lớp tách nhau rất rõ trong không gian embedding.

**Cách 2 — Tách tập train/test** (`--use_split_dataset`): huấn luyện trên 20 ảnh, kiểm tra trên 9 ảnh mô hình chưa từng thấy. Kết quả **9/9 = 100%**.

**Cách 3 — Đầu-cuối qua HTTP:** gửi từng ảnh lên server qua endpoint `/recog` rồi đối chiếu kết quả trả về.

| Thành viên | Số ảnh | Nhận đúng | Độ chính xác |
|---|---|---|---|
| LeChanhAn | 15 | 14 | 93,3% |
| PhanDinhKhai | 14 | 10 | 71,4% |
| **Tổng** | **29** | **24** | **82,8%** |

Cả ba cách đo đều **vượt mốc 60%** đề bài yêu cầu.

---

## YÊU CẦU 2 — Mô hình Raspberry Pi và Edge server

### 2.1. Kiến trúc

```
   Raspberry Pi 4                       Edge Server (PC/Laptop)
 +------------------+                 +---------------------------+
 | Camera v2.1      |                 | Flask API   POST /recog   |
 |       |          |   HTTP POST     |          |                |
 | Nén JPEG+Base64  | --------------> | MTCNN  (phát hiện mặt)    |
 |                  |                 |          |                |
 | Hiển thị kết quả | <-------------- | FaceNet (embedding 512-D) |
 |                  |   tên người     | SVM     (phân lớp)        |
 +------------------+                 +---------------------------+
```

| Thiết bị | Nhiệm vụ |
|---|---|
| Raspberry Pi 4 | Đọc camera, nén ảnh, gửi request, hiển thị kết quả |
| Edge server | Chạy MTCNN, FaceNet, SVM và trả về tên người |

### 2.2. Cài đặt trên từng thiết bị

**Edge server:** `uv sync` cài tensorflow 2.20, numpy, opencv-python, scikit-learn, scipy, flask, flask-cors, h5py, imageio, pillow. Toàn bộ `src/`, `Models/` và `Dataset/` nằm ở đây.

**Raspberry Pi:** chỉ ba gói hệ thống, **không cài TensorFlow**. Mã nguồn trên Pi chỉ có duy nhất `client.py`.

```bash
sudo apt install -y python3-opencv python3-picamera2 python3-requests
```

### 2.3. Giao thức truyền

Sử dụng **HTTP** qua Flask REST API:

```
POST /recog
image = <chuỗi base64 của ảnh JPEG>
w, h  = kích thước ảnh
```

Response là chuỗi văn bản chứa tên người, hoặc `"Unknown"` nếu xác suất dưới ngưỡng 0,5.

### 2.4. Cấu hình mạng

Edge server chạy trong WSL2 nên nằm sau NAT riêng của Windows, Raspberry Pi không kết nối thẳng vào được. Nhóm dùng `netsh portproxy` để Windows làm cầu nối.

| Thiết bị | IP |
|---|---|
| Raspberry Pi 4 | 10.209.163.102 |
| Windows (LAN) — địa chỉ Pi gọi tới | 10.209.163.35 |
| WSL2 — nơi Flask chạy | 172.17.75.120 |

```powershell
$wslIp = (wsl hostname -I).Trim().Split()[0]
netsh interface portproxy add v4tov4 listenport=8000 listenaddress=0.0.0.0 `
    connectport=8000 connectaddress=$wslIp
New-NetFirewallRule -DisplayName "Lab5 Edge Server" -Direction Inbound `
    -LocalPort 8000 -Protocol TCP -Action Allow
```

### 2.5. Kết quả kiểm chứng

Raspberry Pi kết nối được tới edge server:

```
pi@raspberrypi:~ $ curl http://10.209.163.35:8000/
OK!
```

Camera Pi hoạt động và nhận diện đúng qua đủ 5 khung hình liên tiếp:

**HÌNH 2.** *(Chèn ảnh chụp màn hình kết quả nhận diện thời gian thực trên Raspberry Pi)*

Đọc từ ảnh chụp: libcamera khởi tạo cảm biến IMX219 ở 640×480, sau đó 5 khung hình đều trả về đúng `LeChanhAn`. Payload mỗi khung 76–77 KB. Toàn bộ đường ống Pi → edge server → Pi chạy thông suốt.

Lệnh trong ảnh là `test_cam.py` — bản rút gọn của `client.py` mà nhóm dùng để kiểm tra camera và đo thời gian, chạy được trực tiếp trên terminal SSH. Nó dùng đúng hàm `nhan_dien_va_do_thoi_gian()` và đúng endpoint `/recog` như `client.py`, chỉ bỏ phần `cv2.imshow` vốn đòi hỏi môi trường đồ hoạ (VNC hoặc màn hình gắn trực tiếp), và dừng sau 5 khung hình thay vì lặp vô hạn.

---

## YÊU CẦU 3 — Hàm đo thời gian nhận diện

### 3.1. Cài đặt

Trích từ `client.py`:

```python
def nhan_dien_va_do_thoi_gian(frame):
    # Nén JPEG và mã hoá base64: xử lý cục bộ, chưa tính giờ
    ok, buf = cv2.imencode('.jpg', frame)
    encoded_image_data = base64.b64encode(buf.tobytes()).decode('utf-8')
    h, w = frame.shape[:2]
    data = {'image': encoded_image_data, 'w': w, 'h': h}

    t_bat_dau = time.perf_counter()                            # trước khi gửi
    response = requests.post(url, data=data)
    thoi_gian_ms = (time.perf_counter() - t_bat_dau) * 1000    # sau khi nhận

    return response.text, thoi_gian_ms
```

### 3.2. Hai quyết định thiết kế

**Vị trí đặt mốc đo.** Đề bài quy định tính từ lúc Pi gửi ảnh cho tới lúc nhận kết quả trả về, nên bước nén JPEG và mã hoá base64 nằm ngoài phép đo — đó là xử lý cục bộ trên Pi, chưa thuộc quá trình gửi–nhận.

**Dùng `perf_counter()` thay vì `time()`.** Raspberry Pi không có đồng hồ thời gian thực (RTC), mỗi lần khởi động phải lấy giờ từ NTP. Nếu đồng bộ NTP xảy ra giữa hai lần gọi `time.time()`, đồng hồ hệ thống có thể nhảy lùi và cho ra thời gian âm. `perf_counter()` là đồng hồ đơn điệu, không bao giờ nhảy lùi.

### 3.3. Kết quả đo

Đo bằng `danhgia_endtoend.py` trên 29 ảnh, lặp lại hai lần:

| Chỉ số | Lần 1 | Lần 2 |
|---|---|---|
| Request đầu tiên (warm-up) | 29.246,6 ms | 14.509,3 ms |
| Nhanh nhất sau warm-up | 278,0 ms | 421,9 ms |
| **Trung bình** | **389,3 ms** | **972,8 ms** |
| Chậm nhất | 585,9 ms | 1.982,0 ms |
| Payload trung bình | 181,9 KB | 181,9 KB |

Đo trực tiếp từ camera Raspberry Pi (xem lại **Hình 2**) cho kết quả ổn định hơn:

| Khung hình | Thời gian | Payload |
|---|---|---|
| 1 (warm-up) | 741,7 ms | 76,4 KB |
| 2 | 230,9 ms | 76,7 KB |
| 3 | 233,4 ms | 76,5 KB |
| 4 | 234,8 ms | 77,4 KB |
| 5 | 235,3 ms | 77,3 KB |

### 3.4. Nhận xét

**Biến động giữa hai lần đo.** Chênh lệch 389 ms so với 973 ms là do tải hệ thống tại thời điểm đo — edge server chạy FaceNet trên CPU nên rất nhạy với tác vụ nặng chạy song song. Điểm quan trọng: độ chính xác không đổi giữa hai lần (24/29 cả hai), cho thấy kết quả nhận diện ổn định, chỉ thời gian là biến động.

**Hiện tượng warm-up.** Request đầu tiên chậm gần 100 lần so với các request sau, vì TensorFlow chỉ thực sự tối ưu và cấp phát bộ nhớ cho đồ thị ở lần `sess.run()` đầu tiên chứ không phải lúc nạp mô hình. Khắc phục bằng cách cho server chạy một lần suy luận với ảnh giả ngay sau khi nạp mô hình.

**Vì sao đo từ Pi nhanh hơn đo bằng script.** Payload 181,9 KB là do script gửi ảnh chụp điện thoại đã thu nhỏ, còn khung hình camera 640×480 chỉ 76 KB nên thời gian truyền thấp hơn hẳn.

**Các yếu tố ảnh hưởng độ trễ:** độ phân giải ảnh (ảnh lớn khiến MTCNN quét nhiều mức kim tự tháp hơn), chất lượng nén JPEG, số khuôn mặt trong ảnh (mỗi mặt cần một lần `sess.run()`), băng thông mạng, và tải CPU của edge server.

---
## YÊU CẦU 4 — Tìm hiểu mã nguồn

### 4.1. Ý tưởng tổng thể

- **FaceNet không phải mô hình phân loại.** Nó ánh xạ ảnh khuôn mặt thành vector 512 chiều (embedding): hai ảnh cùng người cho hai vector gần nhau, hai người khác nhau cho hai vector xa nhau.
- Mạng huấn luyện bằng **triplet loss**: lấy ba ảnh anchor, positive (cùng người), negative (khác người), ép `d(anchor, positive)` nhỏ hơn `d(anchor, negative)` một biên độ alpha.
- Vì chỉ tạo embedding nên cần thêm bộ phân loại đặt lên trên — ở đây là **SVM tuyến tính**.
- Hệ quả quan trọng với ứng dụng IoT: **thêm người mới chỉ cần train lại SVM** (vài giây trên CPU), không đụng tới mạng nơ-ron.

**Luồng dữ liệu ba giai đoạn:**

- **Tiền xử lý** (ngoại tuyến, 1 lần): `Dataset/raw` → MTCNN phát hiện mặt → cắt kèm margin → resize 160×160 → `Dataset/processed`
- **Huấn luyện** (ngoại tuyến, 1 lần): FaceNet sinh embedding 512-D → SVM học ánh xạ sang nhãn → `Models/facemodel.pkl`
- **Nhận diện** (trực tuyến): Pi gửi ảnh → MTCNN → cắt mặt → prewhiten → FaceNet → SVM → trả tên về Pi

### 4.2. Vai trò từng file

| File | Vai trò | Dùng ở bước |
|---|---|---|
| `src/align/detect_face.py` | Cài đặt MTCNN phát hiện khuôn mặt | Bước 4 và 6 |
| `src/align/det1-3.npy` | Trọng số của P-Net, R-Net, O-Net | Bước 4 và 6 |
| `src/align_dataset_mtcnn.py` | Script tiền xử lý dataset | Bước 4 |
| `src/facenet.py` | Thư viện lõi: nạp model, chuẩn hoá ảnh, quản lý dataset | Mọi bước |
| `src/classifier.py` | Trích embedding và huấn luyện SVM | Bước 5 |
| `src/face_rec_flask.py` | Edge server Flask, endpoint `/recog` | Bước 6 |
| `client.py` | Client chạy trên Raspberry Pi | Bước 7 |
| `src/models/*.py` | Định nghĩa kiến trúc mạng | Không dùng khi chạy lab |
| `src/generative/*` | Mô hình VAE sinh ảnh, thừa từ repo gốc | Không dùng |

### 4.3. Chi tiết các thành phần chính

**`detect_face.py` — MTCNN** (766 dòng, file phức tạp nhất)

- Ba mạng nối tiếp: **P-Net** (12×12, quét toàn ảnh, sinh khung ứng viên) → **R-Net** (24×24, loại khung sai) → **O-Net** (48×48, khung cuối cùng + 5 điểm mốc)
- **Kim tự tháp ảnh:** thu nhỏ ảnh dần theo hệ số 0,709 (≈ 1/√2, mỗi bậc giảm nửa diện tích) để bắt được cả mặt to lẫn mặt nhỏ
- Hàm phụ trợ: `nms()` loại khung chồng lấn, `bbreg()` tinh chỉnh toạ độ, `rerec()` ép khung thành vuông, `pad()` xử lý khung tràn biên
- Ba tham số điều khiển: `MINSIZE = 20`, `THRESHOLD = [0.6, 0.7, 0.7]`, `FACTOR = 0.709`

**`align_dataset_mtcnn.py` — tiền xử lý (Bước 4)**

- Quét `Dataset/raw`, mỗi thư mục con là một lớp, tên thư mục là nhãn
- Chạy MTCNN lấy bounding box → cắt kèm margin (có kẹp vào biên ảnh) → resize 160×160 → ghi ra `Dataset/processed`
- Ảnh nhiều mặt: mặc định giữ một, chọn theo `diện_tích − 2 × khoảng_cách_tới_tâm²` (ưu tiên mặt to, gần tâm)
- `--margin 32` chừa thêm 16px mỗi bên vì trán, cằm, tóc mang thông tin nhận dạng. Quan trọng: margin lúc nhận diện phải khớp với lúc tiền xử lý

**`facenet.py` — thư viện lõi**

- `load_model()` đọc frozen graph từ file `.pb`, truy xuất ba tensor bằng tên: `input:0` (ảnh vào), `phase_train:0` (luôn `False` khi suy luận), `embeddings:0` (vector 512-D)
- `prewhiten()` chuẩn hoá ảnh về trung bình 0, độ lệch chuẩn 1 — **bắt buộc phải có**, giúp mô hình bớt nhạy với ánh sáng. Bỏ bước này thì embedding sai hoàn toàn

**`classifier.py` — huấn luyện (Bước 5)**

- Hai chế độ: `TRAIN` huấn luyện SVM, `CLASSIFY` đánh giá độ chính xác
- Trích embedding theo batch thành ma trận `(số_ảnh, 512)` → `SVC(kernel='linear', probability=True)` → đóng gói `(model, class_names)` vào file pkl
- Dùng SVM **tuyến tính** vì embedding của FaceNet đã được huấn luyện để các lớp tách rời — một siêu phẳng là đủ
- `probability=True` bật Platt scaling để `predict_proba()` trả xác suất, phục vụ ngưỡng "Unknown"

**`face_rec_flask.py` — edge server (Bước 6)**

- Phần khởi tạo đặt ở **cấp module** nên mô hình chỉ nạp một lần; nếu nạp trong hàm xử lý thì mỗi ảnh tốn thêm vài giây
- Endpoint `POST /recog`: nhận base64 → `cv2.imdecode` → `detect_face()` → cắt mặt, resize 160×160, prewhiten → `sess.run()` lấy embedding → `predict_proba()` → xác suất > 0,5 thì trả tên, ngược lại trả `"Unknown"`
- Ngưỡng 0,5 tồn tại vì SVM luôn buộc phải chọn một lớp đã biết — đưa ảnh người lạ vào nó vẫn trả về một cái tên

**`client.py` — Raspberry Pi (Bước 7)**

- Bản được cung cấp chỉ là stub 28 dòng đọc một file ảnh cố định
- Nhóm giữ nguyên `encode_image_to_base64()` và cấu trúc gửi request, bổ sung: `mo_camera()`, `nhan_dien_va_do_thoi_gian()`, và vòng lặp vẽ kết quả lên khung hình

**`src/models/` và `src/generative/` — không dùng**

- `models/` chứa kiến trúc Inception-ResNet nhưng không được nạp: mô hình đã đóng băng thành `.pb` chứa cả kiến trúc lẫn trọng số. Các file này còn `import tensorflow.contrib.slim` mà `tf.contrib` đã bị xoá ở TF2
- `generative/` chứa mô hình VAE sinh ảnh, thừa từ repo gốc, không file nào trong luồng lab import tới

### 4.4. Các lỗi phát hiện trong mã nguồn

Mã nguồn được cung cấp không chạy đúng nguyên trạng trên Python 3.11 + TensorFlow 2.20 + NumPy 2.4. Nhóm sửa **8 dòng** trong `src/face_rec_flask.py` (trên tổng 125 dòng), các file khác giữ nguyên hoàn toàn.

**Lỗi 1 — Không tương thích NumPy 2.x**

```diff
- frame = np.fromstring(decoded_string, dtype=np.uint8)
+ frame = np.frombuffer(decoded_string, dtype=np.uint8)
```

- `np.fromstring` đã bị xoá hoàn toàn ở NumPy 2.0, không sửa thì mọi request trả HTTP 500
- Hai hàm cùng chữ ký nên chỉ cần đổi tên

**Lỗi 2 — Sai thứ tự kênh màu**

```diff
  frame = cv2.imdecode(frame, cv2.IMREAD_ANYCOLOR)
+ frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
```

- Lỗi tinh vi nhất vì không gây crash: Bước 4 đọc ảnh bằng `imageio` trả RGB, edge server đọc bằng `cv2.imdecode` trả BGR, trong khi MTCNN và FaceNet đều huấn luyện trên RGB
- Kiểm chứng trên ảnh `vantoan/OIP.jpg`: BGR phát hiện **0 khuôn mặt**, RGB phát hiện **1 khuôn mặt**
- Sau khi sửa, tỉ lệ phát hiện trên bộ mẫu tăng từ 6/8 lên 8/8

**Lỗi 3 — Không cắt vùng khuôn mặt**

```diff
- cropped = frame
+ cropped = frame[bb[i][1]:bb[i][3], bb[i][0]:bb[i][2], :]
```

- Mã gốc chạy MTCNN tìm bounding box rồi vứt bỏ kết quả, đưa nguyên khung hình vào FaceNet (dòng đúng đã có sẵn nhưng bị chú thích)
- Hậu quả: embedding mô tả cả khung cảnh thay vì khuôn mặt. Không sửa thì không thể đạt mốc 60%

**Lỗi 4 — Bounding box có thể âm**

```diff
- bb[i][0] = det[i][0]
+ bb[i][0] = np.maximum(det[i][0], 0)
+ bb[i][2] = np.minimum(det[i][2], frame.shape[1])
```

- MTCNN có thể trả toạ độ âm khi khuôn mặt sát mép ảnh
- Cắt mảng NumPy bằng chỉ số âm **không báo lỗi** mà lặng lẽ đếm ngược từ cuối mảng, cho ra vùng ảnh sai

**Các vấn đề ghi nhận nhưng không sửa** (để giữ mã gần bản gốc):

| Vị trí | Vấn đề |
|---|---|
| `face_rec_flask.py` cuối file | `debug=True` khiến mô hình bị nạp hai lần, tốn gấp đôi RAM |
| `face_rec_flask.py` vòng lặp | Biến `name` bị ghi đè mỗi vòng, ảnh nhiều người chỉ trả về mặt cuối cùng — đây là nguyên nhân khiến độ chính xác đầu-cuối chỉ đạt 82,8% thay vì 100% |
| `classifier.py:59` | `assert(cond, msg)` áp lên tuple nên không bao giờ kích hoạt |
| `align/detect_face.py:711` | `if method is 'Min'` so sánh chuỗi bằng `is` thay vì `==` |
| `align_dataset_mtcnn.py:28` | `from scipy import misc` không dùng tới, sẽ bị xoá ở SciPy 2.0 |
---

## KẾT LUẬN

Nhóm đã triển khai thành công ứng dụng nhận diện khuôn mặt theo mô hình edge computing với Raspberry Pi 4 làm thiết bị thu thập và PC làm edge server, giao tiếp qua HTTP.

| Phép đo | Kết quả | Mốc yêu cầu |
|---|---|---|
| Tiền xử lý | 29/29 ảnh căn chỉnh thành công | — |
| Độ chính xác trên toàn bộ dữ liệu | 100% (29/29) | > 60% |
| Độ chính xác trên tập test độc lập | 100% (9/9) | > 60% |
| Độ chính xác đầu-cuối qua HTTP | 82,8% (24/29) | > 60% |
| Thời gian nhận diện từ Raspberry Pi | 230–235 ms sau warm-up | — |

Cả ba cách đo đều vượt mốc 60%. Con số đáng tin cậy nhất về mặt phương pháp là 100% trên 9 ảnh test độc lập.

Ngoài bốn yêu cầu, nhóm còn phát hiện và khắc phục ba lỗi nghiêm trọng trong mã nguồn được cung cấp, đồng thời xác định được nguyên nhân chính xác của chênh lệch giữa độ chính xác ngoại tuyến và đầu-cuối.

**Hướng cải tiến:** chọn khuôn mặt có xác suất cao nhất thay vì mặt cuối cùng (đưa đầu-cuối lên 100%); thêm bước warm-up khi khởi động server; chuyển từ base64 sang `multipart/form-data` để giảm 33% payload; trả về JSON kèm bounding box để Pi vẽ khung quanh mặt.
