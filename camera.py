
import os
import subprocess

import cv2

def _usb_products():
    out = {}
    try:
        for n in sorted(os.listdir('/dev')):
            if n.startswith('video'):
                r = subprocess.run(
                    ['udevadm', 'info', '-q', 'property', '-n', f'/dev/{n}'],
                    capture_output=True, text=True, timeout=5)
                for line in r.stdout.splitlines():
                    if line.startswith('ID_V4L_PRODUCT='):
                        out[f'/dev/{n}'] = line.split('=', 1)[1]
    except Exception:
        pass
    return out

def list_capture_devices(usb_only=False):
    products = _usb_products()
    devices = []
    for n in sorted(os.listdir('/dev')):
        if not n.startswith('video'):
            continue
        path = f'/dev/{n}'
        cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        if cap.isOpened():
            ok, _ = cap.read()
            cap.release()
            if ok:
                if usb_only and 'EMEET' not in products.get(path, ''):
                    continue
                devices.append(path)
    return devices

class Camera:

    def __init__(self, device=0, width=640, height=480, fps=30):
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        if not self.cap.isOpened():
            raise RuntimeError("Kamera C960 tidak bisa dibuka (cek /dev/video*)")

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        self.cap.release()

class StereoCamera:

    def __init__(self, left=0, right=1, width=640, height=480, fps=30):
        self.left_cam = Camera(left, width, height, fps)
        self.right_cam = Camera(right, width, height, fps)
        for c in (self.left_cam.cap, self.right_cam.cap):
            c.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self):


        self.left_cam.cap.grab()
        self.right_cam.cap.grab()
        ok_l, fl = self.left_cam.cap.retrieve()
        ok_r, fr = self.right_cam.cap.retrieve()
        return (fl if ok_l else None), (fr if ok_r else None)

    def release(self):
        self.left_cam.release()
        self.right_cam.release()

if __name__ == '__main__':
    devices = list_capture_devices(usb_only=True)
    print("Kamera USB eksternal:", devices)
    if len(devices) < 2:
        print("[!] Terdeteksi:", devices)
        raise SystemExit(1)
    cam = StereoCamera(left=devices[0], right=devices[1])
    while True:
        left, right = cam.read()
        if left is None or right is None:
            print("[!] Frame tidak terbaca")
            break
        both = cv2.hconcat([left, right])
        cv2.imshow('Stereo Test (q=keluar)', both)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cam.release()
    cv2.destroyAllWindows()
