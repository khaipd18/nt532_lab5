"""Do do chinh xac dau-cuoi qua Edge server.

Khac voi client.py (doc camera, nhan dien tung khung hinh), script nay duyet
toan bo Dataset/raw, lay ten thu muc lam nhan dung, gui tung anh len server
roi doi chieu ket qua -> tinh ra do chinh xac va thoi gian trung binh.

Duong di xu ly anh mo phong dung nhu client.py: thu nho ve 640px, nen JPEG,
ma hoa base64, POST len /recog.

Vi du:
    python danhgia_endtoend.py
    python danhgia_endtoend.py http://10.209.163.35:8000
"""

import base64
import glob
import os
import sys
import time

import cv2
import requests

server = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8000'
url = server.rstrip('/') + '/recog'


def gui_mot_anh(duong_dan):
    """Gui mot file anh len server, tra ve (ten_nhan_dien, thoi_gian_ms, kich_thuoc_kb)."""
    img = cv2.imread(duong_dan)
    if img is None:
        return None, 0.0, 0.0

    # Thu nho ve chieu rong 640 cho giong khung hinh camera cua Raspberry Pi
    h, w = img.shape[:2]
    img = cv2.resize(img, (640, int(640 * h / w)))

    ok, buf = cv2.imencode('.jpg', img)
    b64 = base64.b64encode(buf.tobytes()).decode('utf-8')

    t0 = time.perf_counter()
    r = requests.post(url, data={'image': b64, 'w': img.shape[1], 'h': img.shape[0]})
    ms = (time.perf_counter() - t0) * 1000

    return r.text.strip(), ms, len(b64) / 1024


def main():
    duong_dan_anh = sorted(glob.glob('Dataset/raw/*/*.jpg'))
    if not duong_dan_anh:
        sys.exit('Khong tim thay anh nao trong Dataset/raw/*/*.jpg')

    print('Edge server: %s' % url)
    print('Tong so anh: %d\n' % len(duong_dan_anh))

    # Request dau tien lam nong do thi TensorFlow, khong tinh vao thong ke
    print('Dang lam nong server (request dau tien co the mat 15-30 giay)...')
    _, ms_warmup, _ = gui_mot_anh(duong_dan_anh[0])
    print('Warm-up: %.1f ms\n' % ms_warmup)

    thong_ke = {}   # ten_that -> [so_dung, tong]
    thoi_gian = []
    payload = []

    for p in duong_dan_anh:
        ten_that = os.path.basename(os.path.dirname(p))
        ten_nhan, ms, kb = gui_mot_anh(p)
        thoi_gian.append(ms)
        payload.append(kb)

        dung = (ten_nhan == ten_that)
        thong_ke.setdefault(ten_that, [0, 0])
        thong_ke[ten_that][0] += dung
        thong_ke[ten_that][1] += 1

        print('%-14s -> %-14s %s %7.1f ms  %5.1f KB'
              % (ten_that, ten_nhan[:14], 'OK ' if dung else 'SAI', ms, kb))

    tong_dung = sum(v[0] for v in thong_ke.values())
    tong = sum(v[1] for v in thong_ke.values())

    print('\n' + '=' * 52)
    print('DO CHINH XAC DAU-CUOI')
    print('=' * 52)
    for ten, (d, t) in sorted(thong_ke.items()):
        print('  %-16s %2d/%-2d = %5.1f%%' % (ten, d, t, 100.0 * d / t))
    print('  %-16s %2d/%-2d = %5.1f%%' % ('TONG', tong_dung, tong, 100.0 * tong_dung / tong))

    n = len(thoi_gian)
    print('\nTHOI GIAN NHAN DIEN')
    print('  Nhanh nhat   : %7.1f ms' % min(thoi_gian))
    print('  Trung binh   : %7.1f ms' % (sum(thoi_gian) / n))
    print('  Cham nhat    : %7.1f ms' % max(thoi_gian))
    print('  Payload t.b. : %7.1f KB' % (sum(payload) / n))


if __name__ == '__main__':
    main()
