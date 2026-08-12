# Phân tích mã nguồn — Lab 05: Ứng dụng nhận diện khuôn mặt FaceNet

Tài liệu này trả lời **Yêu cầu 4**: tìm hiểu các file trong mã nguồn được cung cấp, trình bày quy trình và các bước xử lý.

---

## 1. Ý tưởng tổng thể

Điều quan trọng nhất cần nắm: **FaceNet không phải là mô hình phân loại**. Nó không biết "đây là Nguyễn Văn A". Việc nó làm là ánh xạ một ảnh khuôn mặt thành một **vector 512 chiều** (gọi là *embedding*), sao cho:

- Hai ảnh của **cùng một người** → hai vector **gần nhau** trong không gian 512 chiều
- Hai ảnh của **hai người khác nhau** → hai vector **xa nhau**

Mạng được huấn luyện bằng **triplet loss**: mỗi lần lấy 3 ảnh — *anchor* (ảnh gốc), *positive* (cùng người), *negative* (khác người) — rồi ép khoảng cách `d(anchor, positive)` nhỏ hơn `d(anchor, negative)` một biên độ `alpha`. Công thức này nằm ở `facenet.py:44`.

Vì FaceNet chỉ tạo embedding, ta cần **một bộ phân loại đặt lên trên** để trả lời "vector này là của ai". Lab dùng **SVM tuyến tính** (`sklearn.svm.SVC`).

Hệ quả thực tế rất quan trọng: **thêm người mới vào hệ thống chỉ cần train lại SVM** (vài giây trên CPU), hoàn toàn không phải đụng đến mạng nơ-ron. Đây là lý do kiến trúc này phù hợp với ứng dụng IoT thực tế.

### Luồng dữ liệu ba giai đoạn

```
GIAI ĐOẠN 1 — TIỀN XỬ LÝ (offline, chạy 1 lần)
  Dataset/raw/<Tên>/*.jpg
        │
        ├─ MTCNN: phát hiện khuôn mặt, trả bounding box
        ├─ Cắt khuôn mặt + thêm margin 32px
        └─ Resize về 160×160
        │
        ▼
  Dataset/processed/<Tên>/*.png

GIAI ĐOẠN 2 — HUẤN LUYỆN (offline, chạy 1 lần)
  Dataset/processed/
        │
        ├─ FaceNet (.pb đóng băng) → embedding 512-D cho từng ảnh
        └─ SVM tuyến tính học ánh xạ: embedding → nhãn người
        │
        ▼
  Models/facemodel.pkl   (chứa SVM + danh sách tên lớp)

GIAI ĐOẠN 3 — NHẬN DIỆN (online, thời gian thực)
  Raspberry Pi: camera → JPEG → base64 → HTTP POST
        │
        ▼
  Edge server: MTCNN → cắt mặt → prewhiten → FaceNet → SVM → tên + xác suất
        │
        ▼
  Raspberry Pi: vẽ bounding box + tên lên màn hình
```

---

## 2. Bảng tổng hợp các file

| File | Vai trò | Dùng ở bước nào |
|---|---|---|
| `src/align/detect_face.py` | Cài đặt MTCNN — phát hiện khuôn mặt | Bước 4 và Bước 6 |
| `src/align/det1.npy`, `det2.npy`, `det3.npy` | Trọng số đã huấn luyện của P-Net, R-Net, O-Net | Bước 4 và Bước 6 |
| `src/align_dataset_mtcnn.py` | Script tiền xử lý dataset | **Bước 4** |
| `src/facenet.py` | Thư viện lõi: nạp model, chuẩn hoá ảnh, quản lý dataset, các hàm loss | Mọi bước |
| `src/classifier.py` | Trích embedding + huấn luyện SVM | **Bước 5** |
| `src/face_rec_flask.py` | Edge server Flask, endpoint `/recog` | **Bước 6** |
| `client.py` | Client chạy trên Raspberry Pi | **Bước 7** |
| `src/models/*.py` | Định nghĩa kiến trúc mạng (Inception-ResNet…) | **Không dùng khi chạy lab** |
| `src/generative/*` | Mô hình VAE sinh ảnh, thừa từ repo gốc | **Không dùng** |
| `Models/20180402-114759.pb` | FaceNet đã đóng băng, huấn luyện trên VGGFace2 | Bước 5 và Bước 6 |

---

## 3. Chi tiết từng file

### 3.1. `src/align/detect_face.py` — MTCNN

Đây là file phức tạp nhất trong repo (766 dòng). Nó cài đặt **MTCNN** (Multi-task Cascaded Convolutional Networks), thuật toán phát hiện khuôn mặt gồm **ba mạng nối tiếp**, mỗi mạng lọc bớt các đề xuất sai của mạng trước:

| Mạng | Kích thước đầu vào | Nhiệm vụ | Lớp cài đặt |
|---|---|---|---|
| **P-Net** (Proposal) | 12×12, quét toàn ảnh | Sinh ra rất nhiều khung ứng viên, nhanh nhưng nhiễu | `PNet` (dòng 216) |
| **R-Net** (Refine) | 24×24 | Loại phần lớn khung sai, tinh chỉnh toạ độ | `RNet` (dòng 232) |
| **O-Net** (Output) | 48×48 | Cho khung cuối cùng + **5 điểm mốc** (2 mắt, mũi, 2 khoé miệng) | `ONet` (dòng 251) |

**Cơ chế đa tỉ lệ (image pyramid).** Để bắt được cả mặt to lẫn mặt nhỏ, ảnh gốc được thu nhỏ dần theo hệ số `factor = 0.709` thành một chồng ảnh, P-Net quét trên từng mức. Con số `0.709` xấp xỉ `1/√2` — nghĩa là mỗi bậc pyramid làm **diện tích** ảnh giảm đúng một nửa.

**Các hàm phụ trợ quan trọng:**

- `nms()` (dòng 687) — *Non-Maximum Suppression*: khi nhiều khung chồng lên cùng một khuôn mặt, chỉ giữ khung có điểm số cao nhất, loại các khung có IoU vượt ngưỡng
- `bbreg()` (dòng 646) — *bounding box regression*: áp phần hiệu chỉnh toạ độ mà mạng dự đoán vào khung thô
- `rerec()` (dòng 755) — ép khung chữ nhật thành **hình vuông**, vì tầng sau cần đầu vào vuông
- `pad()` (dòng 720) — xử lý trường hợp khung tràn ra ngoài biên ảnh
- `generateBoundingBox()` (dòng 660) — chuyển bản đồ xác suất của P-Net thành danh sách toạ độ khung

**Ba tham số điều khiển** (xuất hiện ở cả `align_dataset_mtcnn.py` lẫn `face_rec_flask.py`):

```python
MINSIZE   = 20                # bỏ qua khuôn mặt nhỏ hơn 20px
THRESHOLD = [0.6, 0.7, 0.7]   # ngưỡng tin cậy cho P-Net, R-Net, O-Net
FACTOR    = 0.709             # hệ số thu nhỏ của image pyramid
```

Tăng `MINSIZE` → chạy nhanh hơn nhưng bỏ sót mặt ở xa. Tăng `THRESHOLD` → ít báo nhầm hơn nhưng dễ bỏ sót.

**Hàm `create_mtcnn(sess, model_path)`** (dòng 276) nạp trọng số từ ba file `.npy` và trả về ba hàm `pnet_fun`, `rnet_fun`, `onet_fun`. Chi tiết đáng chú ý: nếu `model_path` rỗng, hàm tự lấy thư mục chứa chính file `detect_face.py` — nhờ vậy `align_dataset_mtcnn.py` gọi `create_mtcnn(sess, None)` vẫn chạy đúng bất kể thư mục hiện hành.

---

### 3.2. `src/align_dataset_mtcnn.py` — Bước 4, tiền xử lý

```bash
python src/align_dataset_mtcnn.py Dataset/raw Dataset/processed \
    --image_size 160 --margin 32 --random_order --gpu_memory_fraction 0.25
```

Luồng xử lý:

1. `facenet.get_dataset()` quét `Dataset/raw`, **mỗi thư mục con là một lớp (một người)**, tên thư mục chính là nhãn
2. Nạp MTCNN một lần duy nhất (dòng 55)
3. Với từng ảnh: đọc bằng `imageio`, chuyển ảnh xám sang RGB nếu cần, bỏ kênh alpha (`img[:,:,0:3]`)
4. Chạy `detect_face()` lấy bounding box
5. **Nếu ảnh có nhiều mặt** (dòng 103-113): mặc định chỉ giữ **một** khuôn mặt, chọn theo công thức `diện_tích − 2 × khoảng_cách_tới_tâm²` — tức là ưu tiên mặt **to** và **gần tâm ảnh**. Đây thường là chủ thể của bức ảnh. Bật `--detect_multiple_faces` nếu muốn giữ hết
6. Cắt khuôn mặt kèm **margin** (dòng 120-123), có kẹp vào biên ảnh bằng `np.maximum`/`np.minimum`
7. Resize về `image_size` bằng nội suy **BILINEAR** của PIL
8. Ghi ra `Dataset/processed/<Tên>/<tên_file>.png`

Script cũng ghi `bounding_boxes_XXXXX.txt` (toạ độ của từng ảnh) và `revision_info.txt` (lưu git hash + tham số dòng lệnh, phục vụ tái lập thí nghiệm).

> **Ý nghĩa của `--margin 32`:** không cắt sát viền khuôn mặt mà chừa thêm 16px mỗi bên. Phần trán, cằm, tóc mang thông tin nhận dạng có ích. Quan trọng hơn: **giá trị margin lúc nhận diện phải khớp với lúc tiền xử lý**, nếu không ảnh đưa vào FaceNet sẽ có tỉ lệ khác với ảnh nó đã học, làm embedding lệch đi.

> **Vì sao `--random_order`:** cho phép chạy nhiều tiến trình song song trên cùng dataset. Mỗi tiến trình xáo thứ tự khác nhau và bỏ qua ảnh đã có file đầu ra (dòng 81), nên không giẫm chân nhau.

---

### 3.3. `src/facenet.py` — thư viện lõi

File tiện ích dùng chung (582 dòng). Không chạy trực tiếp. Các hàm thực sự được dùng trong lab:

**`load_model(model)`** (dòng 365) — nạp mô hình. Hỗ trợ hai định dạng:
- File `.pb` → đọc **frozen graph**, `ParseFromString` rồi `tf.import_graph_def` (đây là đường đi của lab)
- Thư mục checkpoint → khôi phục qua metagraph + `Saver`

Sau khi nạp, đồ thị TensorFlow có ba tensor được truy xuất bằng **tên chuỗi**:

| Tensor | Ý nghĩa |
|---|---|
| `input:0` | Ảnh đầu vào, shape `(batch, 160, 160, 3)` |
| `phase_train:0` | Cờ boolean, luôn đặt `False` khi suy luận (tắt dropout, cố định batch-norm) |
| `embeddings:0` | Vector đầu ra 512 chiều |

**`prewhiten(x)`** (dòng 213) — chuẩn hoá ảnh, **bắt buộc phải có**:

```python
mean = np.mean(x)
std  = np.std(x)
std_adj = np.maximum(std, 1.0/np.sqrt(x.size))   # chặn dưới, tránh chia cho 0
y = (x - mean) / std_adj
```

Đưa ảnh về trung bình 0, độ lệch chuẩn 1. Nhờ vậy mô hình bớt nhạy với điều kiện **ánh sáng** — ảnh chụp tối hay sáng đều được kéo về cùng thang. Bỏ bước này thì embedding sai hoàn toàn.

**`get_dataset(path)`** (dòng 318) và **lớp `ImageClass`** (dòng 306) — quy ước tổ chức dữ liệu: mỗi thư mục con là một lớp, tên thư mục là nhãn.

**`load_data(paths, do_random_crop, do_random_flip, image_size)`** (dòng 243) — nạp một batch ảnh, áp `prewhiten` → `crop` → `flip`. Trong `classifier.py` cả hai cờ ngẫu nhiên đều `False` vì suy luận cần kết quả tất định.

**`distance(emb1, emb2, distance_metric)`** (dòng 409) — khoảng cách Euclid hoặc cosine giữa hai embedding. Lab không gọi hàm này (đã dùng SVM), nhưng nó cho thấy cách so khớp trực tiếp không cần SVM.

**`triplet_loss()`** (dòng 44) và **`center_loss()`** (dòng 64) — hàm mất mát để **huấn luyện mạng từ đầu**. Lab dùng model đã đóng băng nên không chạm tới, nhưng đọc để hiểu nguyên lý.

**`store_revision_info()`** (dòng 519) — ghi git hash và tham số chạy vào file log.

---

### 3.4. `src/models/` — kiến trúc mạng

| File | Nội dung |
|---|---|
| `inception_resnet_v1.py` | Kiến trúc backbone của FaceNet — chính là mạng bên trong file `.pb` |
| `inception_resnet_v2.py` | Biến thể sâu hơn |
| `squeezenet.py` | Kiến trúc nhẹ, dành cho thiết bị yếu |
| `dummy.py` | Mạng rỗng để kiểm thử |

**Các file này không được nạp khi chạy lab.** Vì mô hình đã được đóng băng thành `.pb` (cả kiến trúc lẫn trọng số nằm chung trong đồ thị), TensorFlow dựng lại mạng từ file đó chứ không đọc code Python. Chúng chỉ có giá trị tham khảo, hoặc dùng khi muốn huấn luyện lại từ đầu.

Lưu ý kỹ thuật: các file này `import tensorflow.contrib.slim`, mà **`tf.contrib` đã bị xoá hoàn toàn ở TensorFlow 2.x**. Nghĩa là chúng sẽ báo lỗi nếu cố import. Điều này **không ảnh hưởng đến lab**, chính vì luồng chạy dùng `.pb` chứ không dùng code kiến trúc.

---

### 3.5. `src/classifier.py` — Bước 5, huấn luyện

```bash
python src/classifier.py TRAIN Dataset/processed \
    Models/20180402-114759.pb Models/facemodel.pkl --batch_size 1000
```

Hai chế độ: `TRAIN` (huấn luyện SVM) và `CLASSIFY` (đánh giá độ chính xác).

Các bước ở chế độ `TRAIN`:

1. `get_dataset()` + `get_image_paths_and_labels()` → danh sách đường dẫn ảnh và nhãn số tương ứng
2. `facenet.load_model()` nạp FaceNet
3. **Trích embedding theo batch** (dòng 82-88):
   ```python
   feed_dict = {images_placeholder: images, phase_train_placeholder: False}
   emb_array[start:end,:] = sess.run(embeddings, feed_dict=feed_dict)
   ```
   Kết quả là ma trận `(số_ảnh, 512)`
4. **Huấn luyện SVM** (dòng 95-96):
   ```python
   model = SVC(kernel='linear', probability=True)
   model.fit(emb_array, labels)
   ```
5. **Lưu bằng pickle** (dòng 102-103) — đóng gói `(model, class_names)` vào `facemodel.pkl`

> **Vì sao dùng SVM tuyến tính?** Vì embedding của FaceNet đã được huấn luyện để các lớp *tách rời nhau* trong không gian 512-D. Không cần bộ phân loại phi tuyến phức tạp — một siêu phẳng là đủ. Tham số `probability=True` bật hiệu chỉnh Platt scaling, nhờ đó `predict_proba()` trả về xác suất, phục vụ ngưỡng "Unknown".

Chế độ `CLASSIFY` chạy lại quá trình trích embedding rồi in độ chính xác (dòng 121-122). **Đây là con số cần đưa vào báo cáo cho Yêu cầu 1 (>60%).**

---

### 3.6. `src/face_rec_flask.py` — Bước 6, edge server

Chạy trên PC/Laptop. Cấu trúc gồm hai phần:

**Phần khởi tạo** (chạy một lần lúc khởi động, ở cấp module):
- Nạp `facemodel.pkl` bằng pickle → lấy `model` (SVM) và `class_names`
- Tạo TF session, nạp FaceNet, lấy ba tensor `input:0` / `embeddings:0` / `phase_train:0`
- Nạp MTCNN

Đặt phần này ở cấp module là có chủ ý: **model chỉ nạp một lần**, mọi request sau đó dùng lại session sẵn có. Nếu nạp trong hàm xử lý request thì mỗi ảnh sẽ tốn vài giây nạp lại mô hình.

**Endpoint `POST /recog`** — với mỗi request:

1. Nhận trường form `image` (chuỗi base64), `w`, `h`
2. Giải base64 → mảng byte → `cv2.imdecode()` thành ảnh BGR
3. `detect_face()` lấy bounding box
4. Với từng khuôn mặt: cắt ảnh theo bbox → `cv2.resize` về 160×160 (nội suy CUBIC) → `prewhiten` → `reshape` thành `(1,160,160,3)`
5. `sess.run(embeddings, ...)` → vector 512-D
6. `model.predict_proba()` → xác suất cho từng lớp; `np.argmax` lấy lớp cao nhất
7. Nếu xác suất **> 0.5** thì trả tên, ngược lại trả `"Unknown"`

> **Ngưỡng 0.5 dùng để làm gì?** SVM luôn buộc phải chọn một lớp trong số các lớp đã biết — đưa ảnh người lạ vào, nó vẫn trả về một cái tên. Ngưỡng xác suất là lớp phòng vệ để hệ thống nói được "tôi không biết người này".

---

### 3.7. `client.py` — Bước 7, chạy trên Raspberry Pi

Mã nguồn được cung cấp **có** file `client.py`, nhưng chỉ là một stub 28 dòng: đọc **một file ảnh cố định** từ đĩa, gửi lên server, in chuỗi trả về ra terminal.

```python
image_path = 'Dataset/raw/vanhau/OIP.jpg'
encoded_image_data = encode_image_to_base64(image_path)
data = {'image': encoded_image_data, 'w': 100, 'h': 100}
response = requests.post(url, data=data)
print(response.text)
```

Stub này **không đáp ứng được Yêu cầu 2 và 3**: không đọc camera, không đo thời gian, không hiển thị kết quả lên màn hình. Nhóm giữ nguyên hàm `encode_image_to_base64()` và cấu trúc gửi request của bản gốc, rồi bổ sung ba phần còn thiếu.

**Hàm đo thời gian (Yêu cầu 3):**

```python
def nhan_dien_va_do_thoi_gian(frame):
    ok, buf = cv2.imencode('.jpg', frame)
    encoded_image_data = base64.b64encode(buf.tobytes()).decode('utf-8')
    h, w = frame.shape[:2]
    data = {'image': encoded_image_data, 'w': w, 'h': h}

    t_bat_dau = time.perf_counter()                      # ← trước khi gửi
    response = requests.post(url, data=data)
    thoi_gian_ms = (time.perf_counter() - t_bat_dau) * 1000   # ← sau khi nhận

    return response.text, thoi_gian_ms
```

Mốc đo đặt đúng như đề yêu cầu: **từ lúc Pi gửi ảnh đi cho tới lúc nhận được kết quả trả về**. Việc nén JPEG và mã hoá base64 nằm *ngoài* phép đo, vì đó là xử lý cục bộ trên Pi chứ không thuộc quá trình gửi–nhận.

Dùng `time.perf_counter()` chứ không dùng `time.time()`: Raspberry Pi **không có đồng hồ thời gian thực (RTC)** nên đồng hồ hệ thống có thể nhảy khi đồng bộ NTP, làm hỏng phép đo. `perf_counter()` là đồng hồ đơn điệu, không bị ảnh hưởng.

Hai phần bổ sung còn lại: hàm `mo_camera()` ưu tiên `picamera2` (thư viện chuẩn cho Pi Camera v2.1 trên Raspberry Pi OS mới) và tự chuyển sang `cv2.VideoCapture` nếu không dùng được; vòng lặp chính vẽ tên và thời gian lên khung hình bằng `cv2.putText` rồi hiển thị bằng `cv2.imshow`.

---

### 3.8. `src/generative/` — không liên quan

Thư mục chứa mô hình **VAE (Variational Autoencoder)** để *sinh* và *chỉnh sửa* ảnh khuôn mặt (ví dụ thêm/bớt nụ cười). Đây là phần thừa từ repo facenet gốc của David Sandberg, **không file nào trong luồng lab import tới nó**. Có thể xoá mà không ảnh hưởng gì.

---

## 4. Nhận xét về chất lượng mã nguồn

Trong quá trình tìm hiểu, nhóm phát hiện một số vấn đề trong mã nguồn được cung cấp:

### 4.1. Lỗi nghiêm trọng — không cắt khuôn mặt

`face_rec_flask.py`, trong vòng lặp xử lý từng khuôn mặt:

```python
cropped = frame                                              # ← dòng đang chạy
#cropped = frame[bb[i][1]:bb[i][3], bb[i][0]:bb[i][2], :]    # ← dòng đúng, bị chú thích
```

Chương trình chạy MTCNN để tìm bounding box, rồi **vứt bỏ kết quả đó** và đưa **nguyên khung hình** vào FaceNet. Toàn bộ nền, quần áo, người đi ngang đều lọt vào ảnh 160×160.

Hậu quả: embedding sinh ra không mô tả khuôn mặt mà mô tả cả khung cảnh, khác hoàn toàn với dữ liệu lúc train (vốn đã được cắt sạch ở Bước 4). Độ chính xác sụt nghiêm trọng, **không thể đạt mốc 60%**. Nhóm đã sửa bằng cách khôi phục dòng bị chú thích.

### 4.2. Lỗi nghiêm trọng — sai thứ tự kênh màu

Đây là lỗi tinh vi nhất, không gây crash nên rất khó phát hiện.

Bước 4 đọc ảnh bằng `imageio.imread()` → trả về **RGB**. Nhưng edge server đọc ảnh bằng `cv2.imdecode()` → trả về **BGR** (quy ước riêng của OpenCV). Trong khi đó cả MTCNN lẫn FaceNet đều được huấn luyện trên ảnh **RGB**.

Hậu quả là mạng nhận đầu vào có kênh đỏ và kênh lam bị hoán đổi. Nhóm kiểm chứng trực tiếp trên ảnh `Dataset/raw/vantoan/OIP.jpg`:

| Đầu vào | Số khuôn mặt MTCNN phát hiện |
|---|---|
| BGR (như code gốc) | **0** |
| RGB (sau khi sửa) | **1** |

Sau khi thêm một dòng `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`, tỉ lệ phát hiện trên bộ ảnh mẫu tăng từ **6/8 lên 8/8**.

Đây cũng là một sự thiếu nhất quán giữa hai file: `align_dataset_mtcnn.py` làm đúng (dùng `imageio`), còn `face_rec_flask.py` thì không.

### 4.3. Không tương thích NumPy 2.x

```python
frame = np.fromstring(decoded_string, dtype=np.uint8)
```

`np.fromstring` bị đánh dấu lỗi thời từ NumPy 1.14 và **đã bị xoá ở NumPy 2.0**. Trên môi trường hiện đại, dòng này ném `AttributeError` ngay lập tức. Hàm thay thế là `np.frombuffer` với cùng chữ ký.

### 4.4. Bounding box có thể âm

MTCNN có thể trả toạ độ **nằm ngoài biên ảnh** (giá trị âm hoặc vượt chiều rộng/cao) khi khuôn mặt sát mép khung hình. Cắt mảng NumPy bằng chỉ số âm **không báo lỗi** mà lặng lẽ đếm ngược từ cuối mảng, cho ra vùng ảnh sai hoàn toàn.

Đáng chú ý là `align_dataset_mtcnn.py` **có** xử lý đúng chỗ này (dòng 120-123 dùng `np.maximum`/`np.minimum` để kẹp), nhưng `face_rec_flask.py` thì không — một sự thiếu nhất quán giữa hai file.

### 4.5. Câu lệnh `assert` vô tác dụng

`classifier.py` dòng 59:

```python
assert(len(cls.image_paths)>0, 'There must be at least one image for each class in the dataset')
```

Đây là `assert` áp lên một **tuple hai phần tử**. Trong Python, tuple khác rỗng luôn mang giá trị chân lý `True`, nên câu lệnh này **không bao giờ kích hoạt**, kể cả khi có lớp rỗng thật. Python 3 còn phát cảnh báo `SyntaxWarning` cho trường hợp này. Cách viết đúng là bỏ cặp ngoặc: `assert len(...) > 0, 'thông điệp'`.

### 4.6. So sánh chuỗi bằng `is`

`align/detect_face.py` dòng 711:

```python
if method is 'Min':
```

`is` so sánh **định danh đối tượng** chứ không so sánh **giá trị**. Đoạn này chạy được nhờ cơ chế *string interning* của CPython, nhưng đó là chi tiết cài đặt không được bảo đảm. Cách đúng là `if method == 'Min':`.

### 4.7. Nạp mô hình hai lần

```python
app.run(debug=True, host='0.0.0.0', port='8000')
```

`debug=True` bật cơ chế auto-reload của Flask, khiến tiến trình con nạp lại toàn bộ module — mà mô hình được nạp ở cấp module. Kết quả: FaceNet và MTCNN nạp **hai lần**, tốn gấp đôi RAM và thời gian khởi động. Khắc phục bằng `use_reloader=False`.

### 4.8. Các điểm nhỏ khác

- `align_dataset_mtcnn.py` có `from scipy import misc` nhưng **không hề dùng** — code thực tế dùng PIL và imageio. `scipy.misc` đã lỗi thời và sẽ bị xoá ở SciPy 2.0
- `face_rec_flask.py` import thừa `argparse`, `math`, `collections`, `render_template`
- Biến `IMAGE_SIZE = 182` được khai báo nhưng không dùng tới
- Hai tham số `w`, `h` client gửi lên không được sử dụng (kích thước ảnh đã nằm sẵn trong header JPEG)
- Trong `face_rec_flask.py` bản gốc, biến `name` bị ghi đè qua mỗi vòng lặp, nên khi khung hình có nhiều người thì **chỉ khuôn mặt cuối cùng được trả về**

---

## 5. Ghi chú về môi trường

Mã nguồn gốc được viết cho **Python 3.7 + TensorFlow 1.x**. Nhóm chạy trên **Python 3.11 + TensorFlow 2.20 + NumPy 2.4**, quản lý phụ thuộc bằng `uv`.

Phần lớn mã đã được chuyển sang API `tf.compat.v1` (`tf.compat.v1.Session`, `tf.compat.v1.placeholder`, `tf.compat.v1.GraphDef`…), đây là lớp tương thích cho phép code phong cách TF1 chạy trên TF2. Cụ thể, mô hình lập trình ở đây là **đồ thị tĩnh**: dựng graph trước, rồi `sess.run()` để thực thi — khác hẳn chế độ *eager execution* mặc định của TF2.

Riêng thư mục `src/generative/` vẫn còn ở dạng TF1 thuần (dùng `tf.Session`, `tf.placeholder`, và các hàm hàng đợi `tf.train.batch_join`, `string_input_producer` đã bị loại bỏ ở TF2). Vì không thuộc luồng lab nên nhóm giữ nguyên.

---

## 6. Tóm tắt các bước thực hiện

| Bước | Lệnh | Đầu vào | Đầu ra |
|---|---|---|---|
| 4 | `align_dataset_mtcnn.py` | `Dataset/raw/` | `Dataset/processed/` (ảnh 160×160) |
| 5 | `classifier.py TRAIN` | `Dataset/processed/` + `.pb` | `Models/facemodel.pkl` |
| — | `classifier.py CLASSIFY` | `Dataset/processed/` + `.pkl` | Độ chính xác (%) |
| 6 | `face_rec_flask.py` | `.pb` + `.pkl` | Edge server ở cổng 8000 |
| 7 | `client.py` | Camera Pi | Kết quả nhận diện + thời gian |
