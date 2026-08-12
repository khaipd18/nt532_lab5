# Hướng dẫn chạy Lab 05 trên cả hai thiết bị

Tài liệu vận hành đầy đủ cho ứng dụng nhận diện khuôn mặt: từ chuẩn bị dữ liệu đến demo trực tiếp trên Raspberry Pi.

---

## Sơ đồ hệ thống và địa chỉ thực tế

```mermaid
flowchart LR
    subgraph PI["🍓 Raspberry Pi 4 — 10.209.163.102"]
        CAM["Camera v2.1<br/>(imx219)"]
        CLI["client.py"]
        SCR["Màn hình VNC"]
    end

    subgraph WIN["🪟 Windows — 10.209.163.35"]
        PROXY["netsh portproxy<br/>0.0.0.0:8000"]
    end

    subgraph WSL["🐧 WSL2 — 172.17.75.120"]
        SRV["face_rec_flask.py<br/>Flask :8000"]
        MODEL["FaceNet + MTCNN + SVM"]
    end

    CAM --> CLI
    CLI -->|"HTTP POST /recog"| PROXY
    PROXY --> SRV
    SRV --> MODEL
    MODEL -->|"tên người"| CLI
    CLI --> SCR
```

| Thiết bị | Địa chỉ | Vai trò |
|---|---|---|
| Raspberry Pi 4 | `10.209.163.102` | Đọc camera, gửi ảnh, hiển thị kết quả |
| Windows (LAN) | `10.209.163.35` | **Địa chỉ Pi phải gọi tới** |
| WSL2 (nội bộ) | `172.17.75.120` | Nơi Flask server thực sự chạy |

> **Vì sao cần Windows làm trung gian?** WSL2 nằm sau một lớp NAT riêng, **không cùng mạng LAN với Pi**. Dù Flask đã bind `0.0.0.0:8000`, Pi vẫn không kết nối thẳng vào WSL2 được. Phải dùng `netsh portproxy` trên Windows để bắc cầu.

Bỏ qua các IP `172.17.64.1` (vEthernet WSL), `192.168.56.1` (VirtualBox), `192.168.170/236/159.1` (VMware) — đều là adapter ảo.

---

# PHẦN A — Máy tính (WSL2)

## A1. Chuẩn bị môi trường

Chỉ làm một lần.

```bash
cd /home/khaipd18/nt532/lab5
uv sync
```

Kiểm tra:

```bash
uv run python -c "import tensorflow as tf, numpy, cv2, sklearn; print('tf', tf.__version__, '| numpy', numpy.__version__, '| cv2', cv2.__version__)"
```

Kết quả đúng: `tf 2.20.0 | numpy 2.4.6 | cv2 5.0.0` (Python 3.11).

## A2. Chuẩn bị Dataset

```
Dataset/raw/
├── LeChanhAn/       *.jpg
└── PhanDinhKhai/    *.jpg
```

Tên thư mục chính là nhãn sẽ hiện lên màn hình khi nhận diện. Mỗi người nên có **tối thiểu 15–20 ảnh**, đa dạng góc mặt, ánh sáng và biểu cảm.

## A3. Bước 4 — Tiền xử lý

```bash
uv run python src/align_dataset_mtcnn.py Dataset/raw Dataset/processed \
    --image_size 160 --margin 32 --random_order --gpu_memory_fraction 0.25
```

Kết quả mong đợi ở dòng cuối:

```
Total number of images: 29
Number of successfully aligned images: 29
```

> Nếu số align nhỏ hơn số ảnh, những ảnh thiếu là ảnh MTCNN không tìm thấy mặt (quá tối, quá nghiêng, mặt quá nhỏ). Xoá chúng khỏi `Dataset/raw` rồi chụp bù.

**Chạy lại từ đầu:** script bỏ qua ảnh đã có file đầu ra. Muốn làm lại sạch thì `rm -rf Dataset/processed` trước.

## A4. Bước 5 — Huấn luyện SVM

```bash
uv run python src/classifier.py TRAIN Dataset/processed \
    Models/20180402-114759.pb Models/facemodel.pkl --batch_size 1000
```

```
Number of classes: 2
Number of images: 29
Training classifier
Saved classifier model to file "Models/facemodel.pkl"
```

## A5. Đánh giá độ chính xác

Đề không ghi bước này nhưng cần để chứng minh mốc **>60%**.

**Cách 1 — đánh giá trên toàn bộ dữ liệu** (số liệu đề bài cần):

```bash
uv run python src/classifier.py CLASSIFY Dataset/processed \
    Models/20180402-114759.pb Models/facemodel.pkl --batch_size 1000
```

Kết quả đã đo: `Accuracy: 1.000` (29/29), xác suất dao động 0.936–0.958.

**Cách 2 — tách tập train/test** (trung thực hơn, nên đưa vào báo cáo):

```bash
uv run python src/classifier.py TRAIN Dataset/processed \
    Models/20180402-114759.pb /tmp/split.pkl --batch_size 1000 \
    --use_split_dataset --min_nrof_images_per_class 10 --nrof_train_images_per_class 10

uv run python src/classifier.py CLASSIFY Dataset/processed \
    Models/20180402-114759.pb /tmp/split.pkl --batch_size 1000 \
    --use_split_dataset --min_nrof_images_per_class 10 --nrof_train_images_per_class 10
```

Train trên 10 ảnh/người, test trên 9 ảnh **chưa từng thấy**. Kết quả đã đo: `Accuracy: 1.000` (9/9).

> Ghi file tạm ra `/tmp/split.pkl` để **không đè** lên `Models/facemodel.pkl` mà server đang dùng.

## A6. Bước 6 — Chạy Edge server

```bash
cd /home/khaipd18/nt532/lab5
uv run python src/face_rec_flask.py
```

Chờ tới khi thấy:

```
Custom Classifier, Successfully loaded
Loading feature extraction model
 * Running on all addresses (0.0.0.0)
 * Running on http://172.17.75.120:8000
```

**Để nguyên terminal này chạy.** Mở terminal khác cho các lệnh tiếp theo.

### Các cảnh báo vô hại khi khởi động

| Thông báo | Ý nghĩa |
|---|---|
| `Could not find cuda drivers` | Máy không có GPU NVIDIA, TF chạy CPU |
| `failed call to cuInit ... ERROR (303)` | Hệ quả của dòng trên |
| `FastGFile is deprecated` | API cũ, TF 2.20 vẫn hỗ trợ |
| `div is deprecated` | Trong `detect_face.py` |
| `MLIR V1 optimization pass is not enabled` | Thông tin, không phải lỗi |

### `Address already in use`

Đã có tiến trình khác giữ cổng 8000:

```bash
pkill -f "[f]ace_rec_flask"
ss -tlnp | grep :8000        # kiểm tra đã trống
```

Dùng `"[f]ace_rec_flask"` chứ đừng dùng `face_rec_flask.py` — mẫu sau khớp với chính dòng lệnh đang chạy và sẽ giết luôn shell của bạn.

> **Mẹo:** log khởi động in `oneDNN custom operations are on` **hai lần** vì `debug=True` bật reloader của Flask, làm nạp FaceNet 92MB hai lượt. Thêm `use_reloader=False` vào dòng `app.run()` cuối file sẽ khởi động nhanh gấp đôi và hết lỗi bind cổng.

---

# PHẦN B — Windows (PowerShell Administrator)

Chỉ cần làm lại **mỗi lần khởi động máy**, vì IP của WSL2 đổi sau mỗi lần reboot.

```powershell
$wslIp = (wsl hostname -I).Trim().Split()[0]
netsh interface portproxy add v4tov4 listenport=8000 listenaddress=0.0.0.0 connectport=8000 connectaddress=$wslIp
New-NetFirewallRule -DisplayName "Lab5 Edge Server" -Direction Inbound -LocalPort 8000 -Protocol TCP -Action Allow
```

> Phải chạy dòng `$wslIp = ...` **trước**. Nếu chạy `netsh` khi biến còn rỗng, rule sẽ trỏ sai và Pi không kết nối được.

Kiểm tra:

```powershell
netsh interface portproxy show v4tov4
ipconfig | Select-String "IPv4"
```

Trong danh sách IPv4, lấy địa chỉ **cùng dải với Pi** — ở đây là `10.209.163.35`.

**Xoá rule khi không dùng nữa:**

```powershell
netsh interface portproxy delete v4tov4 listenport=8000 listenaddress=0.0.0.0
```

---

# PHẦN C — Raspberry Pi 4

## C1. Cài thư viện

Chỉ làm một lần.

```bash
sudo apt update
sudo apt install -y python3-opencv python3-picamera2 python3-requests
```

> Dùng `apt` chứ **không** dùng `pip` cho ba gói này. Raspberry Pi OS đóng gói sẵn `python3-picamera2` kèm đúng driver camera; cài `opencv-python` qua pip trên ARM sẽ biên dịch rất lâu hoặc lỗi thiếu thư viện hệ thống.

Nếu Pi OS chặn cài vào môi trường hệ thống:

```bash
python3 -m venv --system-site-packages ~/lab5-env
source ~/lab5-env/bin/activate
```

## C2. Kiểm tra camera

**Bước 1 — Pi có nhận camera không:**

```bash
rpicam-hello --list-cameras
```

Nếu báo `command not found` thì Pi OS đời cũ hơn, dùng `libcamera-hello --list-cameras`.

Thấy dòng kiểu `0 : imx219 [3280x2464]` là đúng — `imx219` chính là cảm biến của Camera Module v2.1.

> `No cameras available`: tắt nguồn, cắm lại cáp ribbon (mặt tiếp điểm xanh quay về phía cổng Ethernet), bật lại. Nếu vẫn không được, bật camera trong `sudo raspi-config` → Interface Options.

**Bước 2 — chụp thử ra file:**

```bash
rpicam-still -o test.jpg -t 2000 --nopreview
ls -lh test.jpg
```

Đừng chạy `rpicam-hello` không tham số qua SSH — nó mở cửa sổ preview mà terminal không có màn hình.

**Bước 3 — kiểm tra `picamera2` từ Python** (đây mới là thứ `client.py` dùng):

```bash
python3 -c "
from picamera2 import Picamera2
import time
p = Picamera2()
p.configure(p.create_preview_configuration(main={'size':(640,480),'format':'RGB888'}))
p.start(); time.sleep(2)
a = p.capture_array()
print('OK, shape =', a.shape)
p.stop()"
```

Ra `OK, shape = (480, 640, 3)` là đạt.

## C3. Kiểm tra kết nối tới Edge server

```bash
curl http://10.209.163.35:8000/
```

Phải trả về `OK!`. Chưa ra được thì xem bảng xử lý sự cố cuối tài liệu — **đừng chạy tiếp**.

## C4. Test trọn vòng, không cần màn hình

Chạy được qua SSH/PuTTY vì không mở cửa sổ nào. Paste nguyên khối:

```bash
cat > test_cam.py << 'EOF'
import base64, time, cv2, requests
from picamera2 import Picamera2

url = 'http://10.209.163.35:8000/recog'
p = Picamera2()
p.configure(p.create_preview_configuration(main={'size':(640,480),'format':'RGB888'}))
p.start(); time.sleep(2)

for i in range(5):
    frame = cv2.cvtColor(p.capture_array(), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode('.jpg', frame)
    b64 = base64.b64encode(buf.tobytes()).decode('utf-8')
    t0 = time.perf_counter()
    r = requests.post(url, data={'image': b64, 'w': 640, 'h': 480})
    ms = (time.perf_counter() - t0) * 1000
    print('[%d] Ket qua: %-15s Thoi gian: %.1f ms  (%.1f KB)' % (i+1, r.text.strip(), ms, len(b64)/1024))

p.stop()
EOF
python3 test_cam.py
```

Ngồi trước camera khi chạy. Kết quả mong đợi:

```
[1] Ket qua: PhanDinhKhai    Thoi gian: 15234.5 ms  (48.2 KB)
[2] Ket qua: PhanDinhKhai    Thoi gian:   412.3 ms  (47.9 KB)
[3] Ket qua: PhanDinhKhai    Thoi gian:   389.1 ms  (48.5 KB)
```

**Lần đầu chậm 15–30 giây là bình thường** — TensorFlow chỉ tối ưu đồ thị ở lần `sess.run()` đầu tiên, không phải lúc nạp mô hình. Từ lần thứ hai mới là con số thật để đưa vào báo cáo.

## C5. Chép `client.py` sang Pi

Từ **WSL**:

```bash
scp /home/khaipd18/nt532/lab5/client.py pi@10.209.163.102:~/
```

## C6. Bước 7 — Chạy demo có hiển thị (cần VNC)

`client.py` dùng `cv2.imshow`, **PuTTY không hiện được cửa sổ**. Đề bài yêu cầu dùng VNC.

Bật VNC trên Pi:

```bash
sudo raspi-config      # Interface Options → VNC → Enable
```

Từ máy Windows, dùng **VNC Viewer** nối tới `10.209.163.102`. Trong cửa sổ Terminal của phiên VNC:

```bash
python3 client.py http://10.209.163.35:8000
```

Cửa sổ camera hiện lên, mỗi khung hình có:

- **Ten:** tên người nhận diện được, hoặc `Unknown`
- **Thoi gian:** thời gian trọn vòng gửi–nhận (Yêu cầu 3)

Nhấn `q` để thoát. Chương trình in thống kê min / trung bình / max để đưa vào báo cáo.

---

# Trình tự tóm tắt mỗi lần demo

| # | Nơi chạy | Lệnh |
|---|---|---|
| 1 | PowerShell (Admin) | `$wslIp = (wsl hostname -I).Trim().Split()[0]` rồi `netsh ... connectaddress=$wslIp` |
| 2 | WSL | `uv run python src/face_rec_flask.py` — chờ dòng `Running on` |
| 3 | Pi (PuTTY) | `curl http://10.209.163.35:8000/` → phải ra `OK!` |
| 4 | Pi (VNC) | `python3 client.py http://10.209.163.35:8000` |

Bước 1 chỉ cần làm lại sau khi khởi động lại máy Windows.

---

# Xử lý sự cố

| Triệu chứng | Nguyên nhân & cách xử lý |
|---|---|
| `Connection refused` từ Pi | Chưa chạy `netsh portproxy`, hoặc IP WSL2 đã đổi sau reboot. Chạy lại Phần B |
| `Connection timed out` từ Pi | Firewall Windows chặn — chạy lại `New-NetFirewallRule` |
| `Address already in use` ở WSL | `pkill -f "[f]ace_rec_flask"` rồi chạy lại |
| `413 Request Entity Too Large` | Payload base64 vượt 500KB (giới hạn `MAX_FORM_MEMORY_SIZE` mà Flask 3.1 mới thêm). Giảm độ phân giải camera hoặc hạ chất lượng JPEG. Khung hình 640×480 chỉ ~48KB nên bình thường không gặp |
| Request đầu mất 15–30 giây | TensorFlow warm-up. Bình thường, các request sau ~300–400 ms |
| `cannot open display` trên Pi | Đang chạy qua PuTTY. Phải dùng VNC, hoặc chạy `test_cam.py` (không mở cửa sổ) |
| `No cameras available` | Cáp ribbon lỏng hoặc lắp ngược. Kiểm tra `rpicam-hello --list-cameras` |
| `picamera2` báo lỗi | `client.py` tự chuyển sang `cv2.VideoCapture`. Kiểm tra camera bằng `rpicam-hello` |
| Nhận diện sai tên | Xem mục "Giới hạn đã biết" bên dưới |
| `ModuleNotFoundError: picamera2` | Cài bằng `apt` chứ không phải `pip`, xem C1 |

---

# Giới hạn đã biết

Ba vấn đề trong mã nguồn gốc đã được ghi nhận nhưng **chưa sửa**, để giữ code gần bản gốc nhất có thể:

**1. Ảnh nhiều khuôn mặt trả về sai người.** Trong vòng lặp xử lý, biến `name` bị ghi đè mỗi lượt, nên server trả về **khuôn mặt cuối cùng** trong danh sách chứ không phải khuôn mặt rõ nhất. Nếu MTCNN bắt nhầm một vùng nền thành mặt, kết quả sẽ sai.

Đây là nguyên nhân đã được kiểm chứng khiến độ chính xác đầu-cuối rớt từ **100% xuống 82.8%** (24/29) trên bộ ảnh thử, trong khi cùng mô hình đó chạy offline lấy khuôn mặt đầu tiên thì đạt 29/29.

**2. Nạp mô hình hai lần.** `debug=True` bật reloader của Flask. Thêm `use_reloader=False` là hết.

**3. Không có bước warm-up.** Request đầu tiên mất 15–30 giây. Chạy một lần suy luận với ảnh giả ngay sau khi nạp mô hình sẽ dời độ trễ này sang lúc khởi động:

```python
sess.run(embeddings, feed_dict={
    images_placeholder: np.zeros((1, 160, 160, 3)),
    phase_train_placeholder: False})
```

---

# Tài liệu liên quan

| File | Nội dung |
|---|---|
| `BAO_CAO.md` | Báo cáo Yêu cầu 1, 2, 3 |
| `PHAN_TICH_MA_NGUON.md` | Báo cáo Yêu cầu 4 — phân tích mã nguồn |
| `HUONG_DAN_CHAY.md` | Tài liệu này |
