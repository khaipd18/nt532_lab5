import requests
import base64
import cv2
import time
import sys

# Dia chi Edge server. Chay tren Raspberry Pi thi truyen IP cua laptop vao:
#   python client.py http://192.168.1.10:8000
server = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8000'
url = server.rstrip('/') + '/recog'


# Function to encode image to Base64
def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        encoded_image = base64.b64encode(image_file.read()).decode('utf-8')
    return encoded_image


# Yeu cau 3: do tong thoi gian nhan dien 1 hinh anh.
# Tinh tu luc Raspberry Pi gui anh cho Edge server cho toi luc nhan ket qua tra ve.
def nhan_dien_va_do_thoi_gian(frame):
    # Nen frame thanh JPEG roi ma hoa base64 (xu ly cuc bo, chua tinh gio)
    ok, buf = cv2.imencode('.jpg', frame)
    encoded_image_data = base64.b64encode(buf.tobytes()).decode('utf-8')
    h, w = frame.shape[:2]

    data = {
        'image': encoded_image_data,
        'w': w,
        'h': h
    }

    # Bat dau tinh gio ngay truoc khi gui
    t_bat_dau = time.perf_counter()
    response = requests.post(url, data=data)
    # Ket thuc khi da nhan duoc ket qua
    thoi_gian_ms = (time.perf_counter() - t_bat_dau) * 1000

    return response.text, thoi_gian_ms


def mo_camera():
    # Raspberry Pi Camera v2.1 tren Raspberry Pi OS moi dung picamera2
    try:
        from picamera2 import Picamera2
        picam = Picamera2()
        picam.configure(picam.create_preview_configuration(
            main={'size': (640, 480), 'format': 'RGB888'}))
        picam.start()
        time.sleep(2)  # cho cam bien on dinh phoi sang
        print('Dang dung picamera2')
        return picam, None
    except Exception as e:
        print('Khong dung duoc picamera2 (%s), chuyen sang OpenCV' % e)
        cap = cv2.VideoCapture(0)
        return None, cap


def main():
    picam, cap = mo_camera()
    danh_sach_thoi_gian = []

    print('Nhan phim q de thoat')
    while True:
        if picam is not None:
            frame = cv2.cvtColor(picam.capture_array(), cv2.COLOR_RGB2BGR)
        else:
            ok, frame = cap.read()
            if not ok:
                continue

        # Gui len Edge server va do thoi gian
        ten, thoi_gian_ms = nhan_dien_va_do_thoi_gian(frame)
        danh_sach_thoi_gian.append(thoi_gian_ms)
        print('Ket qua: %-15s Thoi gian: %.1f ms' % (ten, thoi_gian_ms))

        # Hien thi ket qua nhan dien len man hinh Raspberry Pi
        cv2.putText(frame, 'Ten: %s' % ten, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, 'Thoi gian: %.1f ms' % thoi_gian_ms, (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow('Nhan dien khuon mat - Raspberry Pi', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    if picam is not None:
        picam.stop()
    else:
        cap.release()
    cv2.destroyAllWindows()

    # Thong ke de dua vao bao cao
    if danh_sach_thoi_gian:
        n = len(danh_sach_thoi_gian)
        print('\nDa nhan dien %d anh' % n)
        print('Thoi gian nho nhat   : %.1f ms' % min(danh_sach_thoi_gian))
        print('Thoi gian trung binh : %.1f ms' % (sum(danh_sach_thoi_gian) / n))
        print('Thoi gian lon nhat   : %.1f ms' % max(danh_sach_thoi_gian))


if __name__ == '__main__':
    main()
