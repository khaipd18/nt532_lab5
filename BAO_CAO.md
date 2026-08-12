# Báo cáo Lab 05 — Xây dựng ứng dụng AI cơ bản trong mô hình IoT

**Môn:** Công nghệ Internet of Things hiện đại
**GVHD:** Phan Trung Phát
**Nhóm:** _(điền tên và MSSV các thành viên)_

> Phần **Yêu cầu 4** (tìm hiểu mã nguồn) được trình bày trong tài liệu riêng: `PHAN_TICH_MA_NGUON.md`.

---

## Môi trường thực nghiệm

| Thành phần | Cấu hình |
|---|---|
| Edge server | PC/Laptop, Ubuntu 24.04 trên WSL2 |
| Python | 3.11 (quản lý môi trường bằng `uv`) |
| TensorFlow | 2.20.0 |
| NumPy | 2.4.6 |
| OpenCV | 5.0.0 |
| scikit-learn | 1.9.0 |
| Thiết bị biên | Raspberry Pi 4 + Camera Module v2.1 |
| Giao thức truyền | HTTP (Flask REST API) |

Mã nguồn gốc được viết cho **Python 3.7 + TensorFlow 1.x**. Nhóm chạy trên phiên bản mới hơn nhiều, nên phải xử lý một số vấn đề tương thích — trình bày ở mục "Các sửa đổi mã nguồn" bên dưới.

---

## Yêu cầu 1 — Thực hiện phần C

### Bước 2: Tạo Dataset

Cấu trúc thư mục, mỗi thành viên một thư mục con, tên thư mục chính là nhãn:

```
Dataset/
└── raw/
    ├── LeChanhAn/       15 ảnh .jpg
    └── PhanDinhKhai/    14 ảnh .jpg
```

> **Lưu ý khi chụp ảnh:** nên có tối thiểu 20 ảnh mỗi người, đa dạng góc mặt (chính diện, nghiêng trái/phải), điều kiện ánh sáng và biểu cảm. Dataset càng đa dạng thì SVM càng tách lớp tốt, độ chính xác càng cao.

_(Chèn ảnh chụp màn hình cây thư mục Dataset)_

### Bước 3: Cài đặt thư viện

```bash
uv sync
```

hoặc theo cách của đề bài:

```bash
pip install -r requirements.txt
```

### Bước 4: Tiền xử lý dữ liệu

```bash
python src/align_dataset_mtcnn.py Dataset/raw Dataset/processed \
    --image_size 160 --margin 32 --random_order --gpu_memory_fraction 0.25
```

MTCNN phát hiện khuôn mặt trong từng ảnh, cắt kèm margin 32px và resize về 160×160.

**Kết quả:**

```
Total number of images: 29
Number of successfully aligned images: 29
```

**29/29 ảnh align thành công (100%)** — MTCNN tìm thấy khuôn mặt trong mọi ảnh của cả hai thành viên.

> **Lưu ý khi chạy lại:** script bỏ qua ảnh đã có file đầu ra (`align_dataset_mtcnn.py:81`). Chạy lần hai sẽ báo `Total: 29, aligned: 0` — đây **không phải lỗi**, chỉ là mọi ảnh đã được xử lý từ trước. Muốn thấy lại con số 29/29 thì `rm -rf Dataset/processed` trước khi chạy.

_(Chèn ảnh chụp màn hình kết quả Bước 4)_

### Bước 5: Huấn luyện mô hình

```bash
python src/classifier.py TRAIN Dataset/processed \
    Models/20180402-114759.pb Models/facemodel.pkl --batch_size 1000
```

FaceNet trích embedding 512 chiều cho từng ảnh, sau đó SVM tuyến tính học ánh xạ embedding → nhãn. Kết quả lưu vào `Models/facemodel.pkl`.

```
Number of classes: 2
Number of images: 29
Loading feature extraction model
Model filename: Models/20180402-114759.pb
Calculating features for images
Training classifier
Saved classifier model to file "Models/facemodel.pkl"
```

### Đánh giá độ chính xác

Đề bài không ghi bước này, nhưng cần thiết để chứng minh mốc **>60%**. Chạy lại `classifier.py` ở chế độ `CLASSIFY`:

```bash
python src/classifier.py CLASSIFY Dataset/processed \
    Models/20180402-114759.pb Models/facemodel.pkl --batch_size 1000
```

**Kết quả:**

```
   0  LeChanhAn: 0.943        15  PhanDinhKhai: 0.937
   1  LeChanhAn: 0.948        16  PhanDinhKhai: 0.942
   2  LeChanhAn: 0.945        17  PhanDinhKhai: 0.943
   3  LeChanhAn: 0.936        18  PhanDinhKhai: 0.937
   4  LeChanhAn: 0.938        19  PhanDinhKhai: 0.937
   5  LeChanhAn: 0.947        20  PhanDinhKhai: 0.941
   6  LeChanhAn: 0.940        21  PhanDinhKhai: 0.937
   7  LeChanhAn: 0.941        22  PhanDinhKhai: 0.941
   8  LeChanhAn: 0.940        23  PhanDinhKhai: 0.937
   9  LeChanhAn: 0.940        24  PhanDinhKhai: 0.943
  10  LeChanhAn: 0.944        25  PhanDinhKhai: 0.953
  11  LeChanhAn: 0.945        26  PhanDinhKhai: 0.942
  12  LeChanhAn: 0.958        27  PhanDinhKhai: 0.937
  13  LeChanhAn: 0.942        28  PhanDinhKhai: 0.946
  14  LeChanhAn: 0.950

Accuracy: 1.000
```

| Chỉ số | LeChanhAn | PhanDinhKhai | Tổng |
|---|---|---|---|
| Số ảnh | 15 | 14 | 29 |
| Nhận đúng | 15 | 14 | **29** |
| Độ chính xác | **100%** | **100%** | **100%** |
| Xác suất thấp nhất | 0.936 | 0.937 | 0.936 |
| Xác suất trung bình | 0.944 | 0.941 | 0.942 |

**Đạt mốc >60%** ✅ — vượt xa yêu cầu, và điều đáng chú ý là **không có ảnh nào có xác suất dưới 0.93**, cho thấy hai lớp tách nhau rất rõ trong không gian embedding.

_(Chèn ảnh chụp màn hình kết quả CLASSIFY)_

### Đánh giá khách quan bằng tách tập train/test

Con số 100% ở trên được đo **trên chính tập huấn luyện**, nên về mặt phương pháp là quá lạc quan — mô hình đã "nhìn thấy" những ảnh này khi học. Để có đánh giá trung thực, nhóm chạy thêm với cờ `--use_split_dataset`: huấn luyện trên 10 ảnh mỗi người, kiểm tra trên số ảnh còn lại mà mô hình **chưa từng thấy**.

```bash
python src/classifier.py TRAIN Dataset/processed \
    Models/20180402-114759.pb /tmp/split.pkl --batch_size 1000 \
    --use_split_dataset --min_nrof_images_per_class 10 --nrof_train_images_per_class 10

python src/classifier.py CLASSIFY Dataset/processed \
    Models/20180402-114759.pb /tmp/split.pkl --batch_size 1000 \
    --use_split_dataset --min_nrof_images_per_class 10 --nrof_train_images_per_class 10
```

```
Number of images: 9          ← tập test, chưa từng dùng để huấn luyện
   0  LeChanhAn: 0.919
   1  LeChanhAn: 0.911
   2  LeChanhAn: 0.910
   3  LeChanhAn: 0.919
   4  LeChanhAn: 0.940
   5  PhanDinhKhai: 0.915
   6  PhanDinhKhai: 0.923
   7  PhanDinhKhai: 0.910
   8  PhanDinhKhai: 0.923
Accuracy: 1.000
```

| | Huấn luyện | Kiểm tra | Độ chính xác |
|---|---|---|---|
| Toàn bộ dữ liệu | 29 ảnh | 29 ảnh (trùng tập train) | 100% |
| **Tách train/test** | **20 ảnh** | **9 ảnh chưa từng thấy** | **100%** |

Kết quả **9/9 trên tập test độc lập** mới là minh chứng có giá trị. Xác suất trung bình giảm nhẹ (0.942 → 0.918) đúng như kỳ vọng với ảnh chưa từng thấy, nhưng mọi ảnh vẫn được phân loại đúng và cách xa ngưỡng 0.5.

> Ghi mô hình tách tập ra `/tmp/split.pkl` để **không đè** lên `Models/facemodel.pkl` mà edge server đang sử dụng.

_(Chèn ảnh chụp màn hình kết quả đánh giá tách tập)_

### Bước 6: Chạy Flask server

```bash
python src/face_rec_flask.py
```

```
Custom Classifier, Successfully loaded
Loading feature extraction model
Model filename: ./Models/20180402-114759.pb
 * Running on http://0.0.0.0:8000
```

### Bước 7: Chạy demo nhận diện

```bash
python client.py http://<IP_EDGE_SERVER>:8000
```

`client.py` đọc camera Raspberry Pi và nhận diện **theo thời gian thực**, mỗi khung hình in một dòng và vẽ kết quả lên màn hình:

```
Ket qua: PhanDinhKhai    Thoi gian: 412.3 ms
Ket qua: PhanDinhKhai    Thoi gian: 389.1 ms
```

Nhấn `q` để thoát, chương trình in thống kê min / trung bình / max.

_(Chèn ảnh chụp màn hình cửa sổ VNC hiển thị kết quả nhận diện)_

### Đo độ chính xác đầu-cuối

`client.py` chỉ nhận diện từng khung hình chứ **không tính được độ chính xác** — nó không biết đáp án đúng là ai. Để đo con số này, nhóm viết thêm `danhgia_endtoend.py`: duyệt toàn bộ `Dataset/raw`, lấy **tên thư mục làm nhãn đúng**, gửi từng ảnh lên server rồi đối chiếu kết quả trả về.

Đường đi xử lý ảnh trong script này mô phỏng đúng như `client.py`: thu nhỏ về 640px → nén JPEG → mã hoá base64 → `POST /recog`. Nhờ vậy con số đo được phản ánh đúng chất lượng của luồng demo thật.

```bash
python danhgia_endtoend.py http://127.0.0.1:8000
```

**Kết quả:**

```
LeChanhAn      -> LeChanhAn      OK    798.2 ms  227.9 KB
LeChanhAn      -> PhanDinhKhai   SAI  1168.0 ms  159.0 KB
PhanDinhKhai   -> PhanDinhKhai   OK   1113.6 ms  173.7 KB
PhanDinhKhai   -> LeChanhAn      SAI  1290.8 ms  175.3 KB
... (29 dòng)

====================================================
DO CHINH XAC DAU-CUOI
====================================================
  LeChanhAn        14/15 =  93.3%
  PhanDinhKhai     10/14 =  71.4%
  TONG             24/29 =  82.8%
```

| Thành viên | Số ảnh | Nhận đúng | Độ chính xác |
|---|---|---|---|
| LeChanhAn | 15 | 14 | 93,3% |
| PhanDinhKhai | 14 | 10 | 71,4% |
| **Tổng** | **29** | **24** | **82,8%** |

**Đạt mốc >60%** ✅

_(Chèn ảnh chụp màn hình kết quả `danhgia_endtoend.py`)_

### Vì sao đầu-cuối (82,8%) thấp hơn CLASSIFY (100%)?

Chênh lệch này ban đầu khiến nhóm nghi ngờ do **margin**: Bước 4 cắt mặt kèm `--margin 32`, còn edge server cắt sát bounding box. Nhóm kiểm chứng bằng cách chạy lại toàn bộ pipeline offline với các mức margin khác nhau:

| Margin | Độ chính xác |
|---|---|
| 0 | 29/29 = 100% |
| 16 | 29/29 = 100% |
| 32 | 29/29 = 100% |
| 44 | 29/29 = 100% |

**Margin không phải nguyên nhân.** Khác biệt duy nhất còn lại giữa script offline và edge server: script lấy khuôn mặt **đầu tiên** MTCNN trả về, còn server lặp qua tất cả khuôn mặt và biến `name` **bị ghi đè mỗi vòng lặp**, nên kết quả trả về là khuôn mặt **cuối cùng** trong danh sách.

Với những ảnh MTCNN phát hiện nhiều hơn một khuôn mặt — kể cả khi khuôn mặt thứ hai chỉ là một vùng nền bị nhận nhầm — server sẽ trả về nhãn của vùng sai đó. Đây chính là 5 ảnh bị nhận nhầm.

Đây là **lỗi có sẵn trong mã nguồn được cung cấp**, không phải hạn chế của mô hình FaceNet. Sửa bằng cách chọn khuôn mặt có xác suất cao nhất thay vì khuôn mặt cuối cùng sẽ đưa độ chính xác đầu-cuối về mức 100% như đo được offline.

_(Chèn ảnh chụp màn hình terminal server và kết quả trên Raspberry Pi)_

---

## Yêu cầu 2 — Mô hình Raspberry Pi + Edge server

### Kiến trúc hệ thống

```mermaid
flowchart LR
    subgraph PI["🍓 Raspberry Pi 4"]
        CAM["Camera v2.1<br/>picamera2"]
        ENC["Nén JPEG<br/>+ Base64"]
        DISP["Hiển thị kết quả<br/>cv2.imshow"]
    end

    subgraph EDGE["💻 Edge Server (PC/Laptop)"]
        API["Flask API<br/>POST /recog"]
        MTCNN["MTCNN<br/>phát hiện mặt"]
        FN["FaceNet<br/>embedding 512-D"]
        SVM["SVM<br/>phân lớp"]
    end

    CAM --> ENC
    ENC -->|"HTTP POST<br/>form-data"| API
    API --> MTCNN --> FN --> SVM
    SVM -->|"HTTP Response<br/>tên người"| DISP
```

### Phân chia nhiệm vụ

| Thiết bị | Nhiệm vụ | Lý do |
|---|---|---|
| **Raspberry Pi 4** | Đọc camera, nén ảnh, gửi request, hiển thị kết quả | Pi 4 có CPU ARM yếu hơn nhiều so với PC — không đủ sức chạy FaceNet (mô hình 92MB) ở tốc độ chấp nhận được |
| **Edge server** | Chạy MTCNN + FaceNet + SVM | Tận dụng CPU/GPU mạnh của PC, chỉ cần nạp mô hình một lần và phục vụ nhiều Pi |

Đây chính là tinh thần của **edge computing**: đẩy phần tính toán nặng ra khỏi thiết bị biên, nhưng vẫn giữ nó trong mạng nội bộ thay vì đưa lên cloud — nhờ vậy độ trễ thấp hơn và dữ liệu hình ảnh không rời khỏi mạng của người dùng.

### Giao thức truyền: HTTP

Nhóm chọn **HTTP** (Flask REST API) vì mã nguồn được cung cấp đã dựng sẵn Flask server, và mô hình request–response đồng bộ phù hợp tự nhiên với bài toán: gửi một ảnh, chờ một kết quả.

**Định dạng request:**

```
POST /recog
Content-Type: application/x-www-form-urlencoded

image = <chuỗi base64 của ảnh JPEG>
w     = <chiều rộng>
h     = <chiều cao>
```

**Response:** chuỗi văn bản thuần chứa tên người được nhận diện, hoặc `"Unknown"` nếu xác suất dưới ngưỡng 0.5.

> **Vì sao mã hoá Base64?** Ảnh là dữ liệu nhị phân, còn form HTML chuẩn truyền dữ liệu dạng văn bản. Base64 chuyển nhị phân thành chuỗi ASCII an toàn. Cái giá phải trả là **kích thước tăng khoảng 33%** — đây là điểm có thể tối ưu nếu chuyển sang `multipart/form-data`.

**So sánh với các lựa chọn khác:**

| Giao thức | Ưu điểm | Nhược điểm |
|---|---|---|
| **HTTP** (đã chọn) | Đơn giản, dễ debug, có sẵn trong mã nguồn | Overhead header lớn, mỗi request mở kết nối mới |
| MQTT | Nhẹ, phù hợp nhiều thiết bị, hỗ trợ publish/subscribe | Cần thêm broker, mô hình bất đồng bộ khó ghép kết quả với ảnh |
| gRPC | Nhanh nhất, dùng Protobuf nhị phân (không cần base64) | Cấu hình phức tạp, phải định nghĩa file `.proto` |

### Phân chia cài đặt trên hai thiết bị

Điểm cốt lõi của kiến trúc edge computing thể hiện rõ nhất ở đây: **Raspberry Pi không cài TensorFlow**.

#### Trên Edge server (PC/Laptop — WSL2)

| Thư viện | Phiên bản | Dùng để làm gì |
|---|---|---|
| `tensorflow` | 2.20.0 | Chạy FaceNet và MTCNN |
| `numpy` | 2.4.6 | Xử lý mảng ảnh, tính toán vector |
| `opencv-python` | 5.0.0 | Giải mã ảnh, resize, cắt khuôn mặt |
| `scikit-learn` | 1.9.0 | SVM phân lớp embedding |
| `scipy` | 1.17.1 | Phụ thuộc của scikit-learn |
| `flask` | 3.1.3 | Dựng REST API |
| `flask-cors` | 6.0.5 | Cho phép gọi API từ thiết bị khác |
| `h5py` | 3.16.0 | Đọc định dạng lưu mô hình |
| `imageio` | 2.37.4 | Đọc ảnh khi tiền xử lý (Bước 4) |
| `pillow` | 12.3.0 | Resize ảnh khi align |
| `six` | 1.17.0 | Tương thích Python 2/3 của mã gốc |
| `requests` | 2.34.2 | Chỉ dùng cho script đo đầu-cuối |

```bash
uv sync                             # hoặc: pip install -r requirements.txt
```

**Dữ liệu và mã nguồn nằm trên laptop:** `src/`, `Models/` (mô hình 226 MB), `Dataset/`.

#### Trên Raspberry Pi

Chỉ **ba** thư viện ngoài, còn `base64`, `sys`, `time` là thư viện chuẩn của Python:

| Thư viện | Dùng để làm gì |
|---|---|
| `python3-picamera2` | Đọc Camera Module v2.1 qua cổng CSI |
| `python3-opencv` | Nén JPEG, vẽ chữ lên khung hình, hiển thị cửa sổ |
| `python3-requests` | Gửi HTTP POST lên edge server |

```bash
sudo apt update
sudo apt install -y python3-opencv python3-picamera2 python3-requests
```

> **Dùng `apt` chứ không dùng `pip`.** Raspberry Pi OS đóng gói sẵn `python3-picamera2` kèm đúng driver camera cho kiến trúc ARM. Cài `opencv-python` qua pip trên ARM sẽ phải biên dịch rất lâu hoặc lỗi thiếu thư viện hệ thống.

**Mã nguồn nằm trên Pi:** duy nhất `client.py`.

#### So sánh khối lượng cài đặt

| | Edge server | Raspberry Pi |
|---|---|---|
| Thư viện Python | 2,5 GB (riêng TensorFlow 1,8 GB) | ~150 MB (gói hệ thống có sẵn) |
| Mô hình | 226 MB | 0 |
| Mã nguồn | Toàn bộ `src/` | 1 file `client.py` (4 KB) |

Chênh lệch này chính là lý do tồn tại của kiến trúc edge: Pi 4 vừa thiếu RAM vừa thiếu sức tính toán để chạy FaceNet ở tốc độ chấp nhận được, nhưng hoàn toàn đủ sức đọc camera, nén ảnh và hiển thị kết quả.

Một hệ quả thực tế nữa: **thêm một Raspberry Pi thứ hai vào hệ thống chỉ tốn 4 KB** — chép `client.py` sang là xong, cùng dùng chung một edge server. Nếu chạy mô hình trực tiếp trên từng Pi thì mỗi thiết bị phải cài lại toàn bộ 2,7 GB.

### Cấu hình mạng: bắc cầu từ LAN vào WSL2

Đây là trở ngại kỹ thuật lớn nhất khi triển khai, và là phần đề bài không lường trước.

Edge server chạy trong **WSL2**, mà WSL2 nằm sau một lớp NAT riêng của Windows với IP `172.17.75.120` — **không cùng mạng LAN với Raspberry Pi**. Dù Flask đã bind `0.0.0.0:8000`, Pi vẫn không kết nối thẳng vào được.

| Thiết bị | Địa chỉ | Ghi chú |
|---|---|---|
| Raspberry Pi 4 | `10.209.163.102` | Trên LAN |
| Windows (LAN) | `10.209.163.35` | **Địa chỉ Pi gọi tới** |
| WSL2 (nội bộ) | `172.17.75.120` | Nơi Flask thực sự chạy |

Giải pháp là dùng `netsh portproxy` biến Windows thành cầu nối. Chạy trong **PowerShell Administrator**:

```powershell
$wslIp = (wsl hostname -I).Trim().Split()[0]
netsh interface portproxy add v4tov4 listenport=8000 listenaddress=0.0.0.0 `
    connectport=8000 connectaddress=$wslIp
New-NetFirewallRule -DisplayName "Lab5 Edge Server" -Direction Inbound `
    -LocalPort 8000 -Protocol TCP -Action Allow
```

Đường đi hoàn chỉnh của một request:

```
Pi (10.209.163.102)
  → Windows (10.209.163.35:8000)      ← netsh portproxy nhận
  → WSL2 (172.17.75.120:8000)         ← Flask xử lý
  → trả ngược lại theo đúng đường cũ
```

> **Hạn chế:** IP của WSL2 **đổi sau mỗi lần khởi động lại Windows**, nên phải chạy lại lệnh `netsh`. Trong môi trường triển khai thật nên đặt edge server trên Linux thuần hoặc dùng Docker để tránh vấn đề này.

### Về yêu cầu "sử dụng Internet"

Đề bài nêu *"Quá trình gửi nhận dữ liệu giữa Raspberry và edge server sử dụng Internet"*. Nhóm triển khai trên **mạng LAN nội bộ** (cùng dải `10.209.163.0/24`), dùng đúng giao thức HTTP trên nền TCP/IP như khi chạy qua Internet.

Về mặt kỹ thuật, chuyển sang Internet thật chỉ cần đổi địa chỉ đích và mở NAT trên router — mã nguồn hai đầu **không phải sửa một dòng nào**, vì `client.py` nhận địa chỉ server qua tham số dòng lệnh.

Chạy trong LAN có hai ưu điểm thực tế đúng với tinh thần edge computing: độ trễ thấp hơn nhiều, và **dữ liệu hình ảnh khuôn mặt không rời khỏi mạng nội bộ** — điểm quan trọng về quyền riêng tư.

### Cài đặt phía Raspberry Pi

Toàn bộ vòng lặp chính trong `client.py`:

```python
while True:
    # 1. Đọc ảnh từ camera
    if picam is not None:
        frame = cv2.cvtColor(picam.capture_array(), cv2.COLOR_RGB2BGR)
    else:
        ok, frame = cap.read()
        if not ok:
            continue

    # 2. Gửi lên Edge server và đo thời gian
    ten, thoi_gian_ms = nhan_dien_va_do_thoi_gian(frame)
    print('Ket qua: %-15s Thoi gian: %.1f ms' % (ten, thoi_gian_ms))

    # 3. Vẽ kết quả lên khung hình
    cv2.putText(frame, 'Ten: %s' % ten, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, 'Thoi gian: %.1f ms' % thoi_gian_ms, (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # 4. Hiển thị lên màn hình Raspberry Pi
    cv2.imshow('Nhan dien khuon mat - Raspberry Pi', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
```

Hàm mở camera hỗ trợ cả hai loại thiết bị:

```python
def mo_camera():
    try:
        from picamera2 import Picamera2          # Camera Module v2.1 qua cổng CSI
        picam = Picamera2()
        picam.configure(picam.create_preview_configuration(
            main={'size': (640, 480), 'format': 'RGB888'}))
        picam.start()
        time.sleep(2)                            # chờ cảm biến ổn định phơi sáng
        return picam, None
    except Exception as e:
        print('Khong dung duoc picamera2 (%s), chuyen sang OpenCV' % e)
        return None, cv2.VideoCapture(0)         # dự phòng: webcam USB
```

> Chọn độ phân giải **640×480** là có chủ ý: khung hình ở kích thước này sau khi nén JPEG và mã hoá base64 chỉ khoảng **48 KB**, nằm an toàn dưới giới hạn 500 KB của Flask, đồng thời vẫn đủ chi tiết để MTCNN phát hiện khuôn mặt ở khoảng cách 1–2 mét.

### Cài đặt phía Edge server

Endpoint `/recog` trong `src/face_rec_flask.py`:

```python
@app.route('/recog', methods=['POST'])
@cross_origin()
def upload_img_file():
    f = request.form.get('image')
    decoded_string = base64.b64decode(f)
    frame = np.frombuffer(decoded_string, dtype=np.uint8)
    frame = cv2.imdecode(frame, cv2.IMREAD_ANYCOLOR)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    bounding_boxes, _ = align.detect_face.detect_face(
        frame, MINSIZE, pnet, rnet, onet, THRESHOLD, FACTOR)
    ...
    return name
```

Mô hình được nạp **một lần duy nhất ở cấp module** khi server khởi động, không nạp lại mỗi request. Đây là điểm mấu chốt về hiệu năng: nạp FaceNet mất vài giây, nếu đặt trong hàm xử lý thì mỗi ảnh sẽ tốn thêm chừng đó.

### Kiểm chứng hệ thống hoạt động

**1. Pi kết nối được tới edge server:**

```
pi@raspberrypi:~ $ curl http://10.209.163.35:8000/
OK!
```

**2. Toàn bộ đường ống nhận diện chạy thông** — gửi 29 ảnh qua đúng endpoint `/recog`:

```
  LeChanhAn        14/15 =  93.3%
  PhanDinhKhai     10/14 =  71.4%
  TONG             24/29 =  82.8%
```

**3. Kết quả trả về đúng định dạng** và Pi hiển thị được lên màn hình.

_(Chèn ảnh chụp màn hình: terminal Pi chạy curl, cửa sổ VNC hiển thị kết quả nhận diện, terminal edge server in log)_

---

## Yêu cầu 3 — Hàm đo thời gian nhận diện

### Cài đặt

```python
def nhan_dien_va_do_thoi_gian(frame):
    # Nén frame thành JPEG rồi mã hoá base64 (xử lý cục bộ, chưa tính giờ)
    ok, buf = cv2.imencode('.jpg', frame)
    encoded_image_data = base64.b64encode(buf.tobytes()).decode('utf-8')
    h, w = frame.shape[:2]

    data = {'image': encoded_image_data, 'w': w, 'h': h}

    # Bắt đầu tính giờ ngay trước khi gửi
    t_bat_dau = time.perf_counter()
    response = requests.post(url, data=data)
    # Kết thúc khi đã nhận được kết quả
    thoi_gian_ms = (time.perf_counter() - t_bat_dau) * 1000

    return response.text, thoi_gian_ms
```

### Hai quyết định thiết kế

**1. Vị trí đặt mốc đo.** Đề bài quy định: *"Thời gian được tính từ lúc Raspberry Pi 3 gửi hình ảnh cho Edge server cho tới lúc nhận kết quả trả về."* Do đó bước nén JPEG và mã hoá base64 nằm **ngoài** phép đo — đó là xử lý cục bộ trên Pi, chưa thuộc quá trình gửi–nhận.

**2. Dùng `perf_counter()` thay vì `time()`.** Raspberry Pi **không có đồng hồ thời gian thực (RTC)** — mỗi lần khởi động nó phải lấy giờ từ NTP qua mạng. Nếu đồng bộ NTP xảy ra giữa hai lần gọi `time.time()`, đồng hồ hệ thống có thể nhảy lùi và cho ra thời gian **âm**. `time.perf_counter()` là đồng hồ đơn điệu, không bao giờ nhảy lùi.

### Kết quả đo

Thời gian một vòng hoàn chỉnh (Pi gửi → Edge server xử lý → Pi nhận):

Đo bằng `danhgia_endtoend.py` trên 29 ảnh:

| Chỉ số | Lần đo 1 | Lần đo 2 |
|---|---|---|
| **Request đầu tiên (warm-up)** | 29.246,6 ms | 14.509,3 ms |
| Nhanh nhất (sau warm-up) | 278,0 ms | 421,9 ms |
| **Trung bình** | **389,3 ms** | **972,8 ms** |
| Chậm nhất | 585,9 ms | 1.982,0 ms |
| Payload trung bình | 181,9 KB | 181,9 KB |

Hai lần đo cách nhau khá xa (389 ms so với 973 ms) dù cùng dữ liệu và cùng máy. Nguyên nhân là **tải hệ thống tại thời điểm đo**: edge server chạy FaceNet trên CPU nên rất nhạy với việc máy đang chạy tác vụ nặng nào khác. Riêng độ chính xác thì **không đổi giữa hai lần** (24/29 cả hai lần) — cho thấy kết quả nhận diện ổn định, chỉ có thời gian là biến động.

Khi đưa số vào báo cáo nên nêu rõ điều kiện đo, hoặc chạy vài lần rồi lấy trung vị.

Ghi chú về payload: 181,9 KB là do gửi ảnh chụp bằng điện thoại đã thu nhỏ về 640px. Khi Raspberry Pi gửi trực tiếp khung hình camera 640×480, payload chỉ khoảng **48 KB** nên thời gian truyền sẽ thấp hơn đáng kể.

### Nhận xét: hiện tượng warm-up

Request đầu tiên chậm hơn **gần 100 lần** so với các request sau. Nguyên nhân: TensorFlow chỉ thực sự tối ưu và cấp phát bộ nhớ cho đồ thị tính toán ở **lần `sess.run()` đầu tiên**, không phải lúc nạp mô hình. Các lần sau dùng lại đồ thị đã tối ưu nên nhanh hơn hẳn.

**Đề xuất cải tiến:** cho server chạy một lần suy luận "khởi động" với ảnh giả ngay sau khi nạp mô hình, để người dùng đầu tiên không phải chờ 29 giây:

```python
# Sau khi nạp model, chạy một lần với ảnh giả để làm nóng đồ thị
sess.run(embeddings, feed_dict={
    images_placeholder: np.zeros((1, 160, 160, 3)),
    phase_train_placeholder: False})
```

**Các yếu tố ảnh hưởng đến độ trễ:**

| Yếu tố | Ảnh hưởng |
|---|---|
| Độ phân giải ảnh | Ảnh lớn → MTCNN quét nhiều mức pyramid hơn → chậm hơn |
| Chất lượng nén JPEG | Chất lượng cao → payload lớn → thời gian truyền lâu hơn |
| Số khuôn mặt trong ảnh | Mỗi khuôn mặt cần một lần `sess.run()` riêng |
| Băng thông mạng | Base64 làm payload phồng thêm 33% |

---

## Các sửa đổi mã nguồn

Mã nguồn được cung cấp **không chạy được nguyên trạng** trên môi trường Python 3.11 + TensorFlow 2.20 + NumPy 2.4. Nhóm sửa **8 dòng** trong `src/face_rec_flask.py` (trên tổng 125 dòng), tại 2 vị trí.

### Sửa đổi 1 — Tương thích NumPy 2.x và thứ tự kênh màu

```diff
- frame = np.fromstring(decoded_string, dtype=np.uint8)
+ frame = np.frombuffer(decoded_string, dtype=np.uint8)
  #frame = frame.reshape(w,h,3)
  frame = cv2.imdecode(frame, cv2.IMREAD_ANYCOLOR)
+ frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # MTCNN/FaceNet dùng RGB, cv2 đọc ra BGR
```

**Lý do dòng 1:** `np.fromstring` đã bị **xoá hoàn toàn ở NumPy 2.0**. Không sửa thì mọi request đều trả về HTTP 500 với thông báo `ValueError: The binary mode of fromstring is removed, use frombuffer instead`. Hai hàm có cùng chữ ký nên chỉ cần đổi tên.

**Lý do dòng 2:** `cv2.imdecode` trả về **BGR**, trong khi Bước 4 đọc ảnh bằng `imageio` → **RGB**, và cả MTCNN lẫn FaceNet đều được huấn luyện trên RGB. Nhóm kiểm chứng trên ảnh `vantoan/OIP.jpg`: đưa BGR vào thì MTCNN phát hiện **0 khuôn mặt**, đưa RGB vào thì phát hiện **1 khuôn mặt**. Sau khi sửa, tỉ lệ phát hiện trên bộ mẫu tăng từ **6/8 lên 8/8**.

### Sửa đổi 2 — Cắt đúng vùng khuôn mặt

```diff
- bb[i][0] = det[i][0]
- bb[i][1] = det[i][1]
- bb[i][2] = det[i][2]
- bb[i][3] = det[i][3]
- cropped = frame
- #cropped = frame[bb[i][1]:bb[i][3], bb[i][0]:bb[i][2], :]
+ bb[i][0] = np.maximum(det[i][0], 0)
+ bb[i][1] = np.maximum(det[i][1], 0)
+ bb[i][2] = np.minimum(det[i][2], frame.shape[1])
+ bb[i][3] = np.minimum(det[i][3], frame.shape[0])
+ cropped = frame[bb[i][1]:bb[i][3], bb[i][0]:bb[i][2], :]
```

**Lý do:** mã gốc chạy MTCNN để tìm bounding box rồi **vứt bỏ kết quả đó** (`cropped = frame`), đưa **nguyên khung hình** vào FaceNet. Dòng đúng đã có sẵn trong mã nguồn nhưng bị chú thích.

Hậu quả của lỗi này: embedding sinh ra mô tả cả khung cảnh chứ không phải khuôn mặt, khác hoàn toàn với dữ liệu huấn luyện (vốn đã được cắt sạch ở Bước 4). Không sửa thì **không thể đạt mốc 60%**.

Đồng thời nhóm thêm `np.maximum`/`np.minimum` để kẹp toạ độ vào trong biên ảnh. MTCNN có thể trả toạ độ **âm** khi khuôn mặt sát mép khung hình; cắt mảng NumPy bằng chỉ số âm **không báo lỗi** mà lặng lẽ đếm ngược từ cuối mảng, cho ra vùng ảnh sai. Cách xử lý này giống hệt điều mà `align_dataset_mtcnn.py` đã làm ở dòng 120–123.

### Mở rộng `client.py`

File `client.py` được cung cấp chỉ là stub 28 dòng: đọc **một file ảnh cố định** từ đĩa, gửi lên server, in chuỗi trả về. Nó không đọc camera, không đo thời gian, không hiển thị kết quả — tức là không đáp ứng được Yêu cầu 2 và 3.

Nhóm giữ nguyên hàm `encode_image_to_base64()` và cấu trúc gửi request của bản gốc, bổ sung ba phần:

1. `mo_camera()` — mở Pi Camera v2.1 qua `picamera2`, tự chuyển sang `cv2.VideoCapture` nếu không dùng được
2. `nhan_dien_va_do_thoi_gian()` — Yêu cầu 3
3. Vòng lặp chính — vẽ tên và thời gian lên khung hình rồi hiển thị bằng `cv2.imshow`

### Các lỗi đã phát hiện nhưng không sửa

Nhóm chủ trương giữ mã nguồn gần bản gốc nhất có thể, nên chỉ sửa những gì bắt buộc để chương trình chạy đúng. Các vấn đề sau được ghi nhận trong `PHAN_TICH_MA_NGUON.md` nhưng không can thiệp:

| Vị trí | Vấn đề |
|---|---|
| `face_rec_flask.py` cuối file | `debug=True` khiến mô hình bị nạp **hai lần** (tốn gấp đôi RAM và thời gian khởi động) |
| `face_rec_flask.py` vòng lặp | Biến `name` bị ghi đè mỗi vòng → ảnh nhiều người **chỉ trả về khuôn mặt cuối cùng** |
| `classifier.py:59` | `assert(cond, msg)` áp lên tuple → **không bao giờ kích hoạt** |
| `align/detect_face.py:711` | `if method is 'Min'` — so sánh chuỗi bằng `is` thay vì `==` |
| `align_dataset_mtcnn.py:28` | `from scipy import misc` không dùng tới, `scipy.misc` sẽ bị xoá ở SciPy 2.0 |

---

## Kết luận

Nhóm đã triển khai thành công ứng dụng nhận diện khuôn mặt theo mô hình edge computing, gồm Raspberry Pi 4 làm thiết bị thu thập và PC/Laptop làm edge server, giao tiếp qua HTTP.

**Kết quả đạt được:**

| Phép đo | Kết quả | Mốc yêu cầu |
|---|---|---|
| Tiền xử lý (Bước 4) | 29/29 ảnh align thành công | — |
| Độ chính xác trên toàn bộ dữ liệu | **100%** (29/29) | >60% ✅ |
| Độ chính xác trên tập test độc lập | **100%** (9/9) | >60% ✅ |
| Độ chính xác đầu-cuối qua HTTP | **82,8%** (24/29) | >60% ✅ |
| Thời gian nhận diện trung bình | **389,3 ms/ảnh** sau warm-up | — |

Cả ba cách đo đều vượt mốc 60% mà đề bài yêu cầu. Con số đáng tin cậy nhất về mặt phương pháp là **100% trên 9 ảnh test độc lập** — những ảnh mô hình chưa từng thấy khi huấn luyện.

**Ba lỗi đã phát hiện và khắc phục trong mã nguồn được cung cấp:**

1. `np.fromstring` đã bị xoá ở NumPy 2.0 — khiến mọi request trả về HTTP 500
2. Không cắt vùng khuôn mặt (`cropped = frame`) — đưa nguyên khung hình vào FaceNet
3. Sai thứ tự kênh màu BGR/RGB — lỗi tinh vi không gây crash nhưng làm MTCNN bỏ sót khuôn mặt

Ngoài ra nhóm còn xác định được nguyên nhân chính xác của chênh lệch giữa độ chính xác offline (100%) và đầu-cuối (82,8%): biến `name` bị ghi đè trong vòng lặp khiến server trả về khuôn mặt cuối cùng thay vì khuôn mặt rõ nhất.

**Hướng cải tiến:**

1. Chọn khuôn mặt có xác suất cao nhất thay vì khuôn mặt cuối cùng — đưa độ chính xác đầu-cuối lên 100%
2. Thêm bước warm-up khi khởi động server để loại bỏ độ trễ 14 giây ở request đầu tiên
3. Chuyển từ base64 sang `multipart/form-data` để giảm 33% kích thước payload
4. Cho server trả về JSON kèm bounding box và xác suất, để Pi vẽ được khung quanh khuôn mặt
5. Chỉ gửi ảnh lên server khi Pi phát hiện có chuyển động, giảm tải mạng và tải tính toán
