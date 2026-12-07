import csv
import sys
import time
from datetime import datetime

import cv2
import numpy as np

from camera import StereoCamera, list_capture_devices
from calibration_loader import pick_best_calibration
from measurement import StereoMeasurer

EXPECTED_BASELINE_CM = 11.0

class FPS:
    def __init__(self):
        self.times = []

    def tick(self):
        self.times.append(time.time())
        if len(self.times) > 10:
            self.times.pop(0)

    @property
    def fps(self):
        if len(self.times) < 2:
            return 0.0
        return (len(self.times) - 1) / (self.times[-1] - self.times[0])

def draw_label(img, text, x, y, color=(0, 255, 0)):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

class PersonDetector:

    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes, weights = self.hog.detectMultiScale(
            gray, winStride=(4, 4), padding=(8, 8), scale=1.04)
        if len(boxes) == 0:
            return None
        h, w = gray.shape
        candidates = []
        for (x, y, bw, bh), score in zip(boxes, weights):
            if bh < h * 0.35 or bw < 25 or bh / max(bw, 1) < 1.25:
                continue
            candidates.append((float(score), int(x), int(y), int(bw), int(bh)))
        if not candidates:
            return None
        _, x, y, bw, bh = max(candidates, key=lambda item: item[0] * item[4])
        return (max(0, x), max(0, y), min(w, x + bw), min(h, y + bh))

def make_view(rect_l, rect_r, disp, show_lines=True):
    view = cv2.hconcat([rect_l, rect_r])
    if show_lines:
        for y in range(60, view.shape[0], 60):
            cv2.line(view, (0, y), (view.shape[1], y), (255, 255, 255), 1)
        cv2.line(view, (rect_l.shape[1], 0),
                 (rect_l.shape[1], view.shape[0]), (0, 255, 255), 2)
    disp_vis = np.nan_to_num(disp, nan=0.0)
    disp_norm = cv2.normalize(disp_vis, None, 0, 255, cv2.NORM_MINMAX)
    disp_color = cv2.applyColorMap(disp_norm.astype(np.uint8), cv2.COLORMAP_JET)
    disp_color = cv2.resize(disp_color, (view.shape[1], view.shape[0]))
    if disp_color.ndim == 2:
        disp_color = cv2.cvtColor(disp_color, cv2.COLOR_GRAY2BGR)
    return cv2.vconcat([view, disp_color])

def save_measurement_csv(rows):
    if not rows:
        print("[i] Tidak ada hal untuk disimpan.")
        return
    path = "results/measurement_{}.csv".format(
        datetime.now().strftime("%Y%m%d_%H%M%S"))
    headers = ["timestamp", "jenis", "jarak_m", "lebar_cm", "tinggi_cm"]
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    print("[i] Disimpan:", path)

def open_video_pair(path_l, path_r):
    cap_l = cv2.VideoCapture(path_l)
    cap_r = cv2.VideoCapture(path_r)
    if not cap_l.isOpened() or not cap_r.isOpened():
        print("[!] Video gagal dibuka:", path_l, path_r)
        return None, None
    return cap_l, cap_r

PANEL_L = (199, 664)
PANEL_R = (710, 1196)
PANEL_TOP = (110, 435)

def crop_video_panels(frame):
    top = frame[PANEL_TOP[0]:PANEL_TOP[1], :]
    left = cv2.resize(top[:, PANEL_L[0]:PANEL_L[1]], (640, 480))
    right = cv2.resize(top[:, PANEL_R[0]:PANEL_R[1]], (640, 480))
    return left, right

def read_video_pair(cap_l, cap_r, resize=(640, 480), crop_single=False):
    ok_l, fl = cap_l.read()
    if not ok_l:
        return None, None
    if crop_single:
        return crop_video_panels(fl)
    ok_r, fr = cap_r.read()
    if not ok_r:
        return None, None
    if resize:
        fl = cv2.resize(fl, resize)
        fr = cv2.resize(fr, resize)
    return fl, fr

def main():
    single_crop = False
    use_video = len(sys.argv) >= 2
    if use_video and len(sys.argv) == 2:
        single_crop = True
    print("Memuat kalibrasi (baseline rig ~{} cm):".format(EXPECTED_BASELINE_CM))
    calib, calib_path = pick_best_calibration(EXPECTED_BASELINE_CM)
    if calib is None:
        print("[!] Kalibrasi ulang.")
        return
    print("[i] Kalibrasi terpilih:", calib_path)
    print("    baseline = {:.2f} cm | f = {:.1f} px".format(
        calib['baseline_m'] * 100, calib['f']))

    cap_l = cap_r = cam = None
    if use_video:
        if single_crop:
            path_l = sys.argv[1]
            print("[i] Mode VIDEO (1 file, crop panel kiri/kanan):", path_l)
            cap_l = cap_r = cv2.VideoCapture(path_l)
            if not cap_l.isOpened():
                print("[!] Video gagal dibuka:", path_l)
                return
        else:
            path_l, path_r = sys.argv[1], sys.argv[2]
            print("[i] Mode VIDEO:", path_l, "|", path_r)
            cap_l, cap_r = open_video_pair(path_l, path_r)
            if cap_l is None:
                return
    else:
        devices = list_capture_devices(usb_only=True)
        print("Kamera USB eksternal:", devices)
        if len(devices) < 2:
            print("[!] Butuh 2 kamera USB atau 2 file video sebagai argumen.")
            return
        cam = StereoCamera(left=devices[1], right=devices[0],
                           width=640, height=480)

    measurer = StereoMeasurer(calib)
    detector = PersonDetector()
    fps = FPS()

    drawing = False
    box = None
    smooth = {'dist': None}
    detect_person = True
    records = []

    def on_mouse(event, x, y, flags, param):
        nonlocal drawing, box
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            box = (x, y, 0, 0)
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            box = (box[0], box[1], x - box[0], y - box[1])
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            box = (min(box[0], x), min(box[1], y),
                   abs(x - box[0]), abs(y - box[1]))

    window = 'Stereo Terpadu - objek: drag | orang: otomatis (q=keluar)'
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)
    print("Klik & drag bbox di video kiri = ukur OBJEK (lebar+tinggi).")
    print("'p'=toggle deteksi orang (TINGGI saja) | 'r'=reset | "
          "'s'=simpan CSV | 'q'=keluar")

    while True:
        if use_video:
            left, right = read_video_pair(cap_l, cap_r, crop_single=single_crop)
        else:
            left, right = cam.read()
        if left is None or right is None:
            if use_video:
                print("[i] Video selesai.")
            else:
                print("[!] Frame tidak terbaca")
            break

        rect_l, rect_r = measurer.rectify(left, right)
        disp = measurer.compute_disparity(rect_l, rect_r)

        if box is not None and box[2] > 5 and box[3] > 5:
            x, y, w, h = box
            cv2.rectangle(rect_l, (x, y), (x + w, y + h), (0, 255, 0), 2)
            m = measurer.measure_bbox(disp, box, smoothing_state=smooth)
            if m is not None:
                draw_label(rect_l, "OBJEK jarak : {:.2f} m".format(m['distance']),
                           x, y - 40)
                draw_label(rect_l, "lebar : {:.1f} cm".format(m['width'] * 100),
                           x, y - 24)
                draw_label(rect_l, "tinggi: {:.1f} cm".format(m['height'] * 100),
                           x, y - 8)
                records.append({
                    'timestamp': datetime.now().strftime("%H:%M:%S"),
                    'jenis': 'objek', 'jarak_m': "{:.3f}".format(m['distance']),
                    'lebar_cm': "{:.1f}".format(m['width'] * 100),
                    'tinggi_cm': "{:.1f}".format(m['height'] * 100),
                })
            else:
                draw_label(rect_l, "disparity tidak valid di area ini",
                           x, y - 8, (0, 0, 255))

        if detect_person:
            person_box = detector.detect(rect_l)
            if person_box is not None:
                x1, y1, x2, y2 = person_box
                cv2.rectangle(rect_l, (x1, y1), (x2, y2), (255, 120, 0), 2)
                points_3d = measurer.to_3d(disp)
                person = measurer.measure_person(points_3d, disp, person_box)
                if person is not None:
                    draw_label(rect_l,
                               "ORANG tinggi: {:.1f} cm".format(person['height_cm']),
                               x1, max(14, y1 - 8), (0, 255, 255))
                    records.append({
                        'timestamp': datetime.now().strftime("%H:%M:%S"),
                        'jenis': 'orang', 'jarak_m': "{:.3f}".format(
                            person['distance_cm'] / 100.0),
                        'lebar_cm': '', 'tinggi_cm': "{:.1f}".format(
                            person['height_cm']),
                    })

        fps.tick()
        draw_label(rect_l, "FPS: {:.1f}".format(fps.fps), 10, 30, (0, 255, 255))
        draw_label(rect_l, "HOG orang: {}".format("" if detect_person else "OFF"),
                   10, 48, (255, 200, 0))

        cv2.imshow(window, make_view(rect_l, rect_r, disp))

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('r'):
            box = None
            smooth = {'dist': None}
            measurer._smooth_dist = None
        elif key == ord('p'):
            detect_person = not detect_person
        elif key == ord('s'):
            save_measurement_csv(records)
            records = []

    save_measurement_csv(records)
    if cam is not None:
        cam.release()
    if cap_l is not None:
        cap_l.release()
    if cap_r is not None and cap_r is not cap_l:
        cap_r.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
