from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

from utils import put_status, PROJECT_ROOT

class CameraPair:
    def __init__(self, left_index, right_index, width=None, height=None):
        self.left_index = left_index
        self.right_index = right_index
        self.width = width
        self.height = height
        self.left = None
        self.right = None
        self.resolution_left = None
        self.resolution_right = None
        self._reader_pool = ThreadPoolExecutor(max_workers=2)

    def open(self):
        if self.left_index == self.right_index:
            raise ValueError("Indeks kamera kiri dan kanan harus berbeda.")

        self.left = cv2.VideoCapture(self.left_index)
        self.right = cv2.VideoCapture(self.right_index)
        if not self.left.isOpened() or not self.right.isOpened():
            self.close()
            raise RuntimeError("Kamera kiri atau kanan tidak dapat dibuka.")
        if self.width and self.height:
            self.left.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.left.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.right.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.right.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        future_left = self._reader_pool.submit(self.left.read)
        future_right = self._reader_pool.submit(self.right.read)
        ok_left, frame_left = future_left.result()
        ok_right, frame_right = future_right.result()
        if not ok_left or not ok_right:
            raise RuntimeError("Gagal membaca frame awal dari kedua kamera.")
        self.resolution_left = (frame_left.shape[1], frame_left.shape[0])
        self.resolution_right = (frame_right.shape[1], frame_right.shape[0])
        if self.resolution_left != self.resolution_right:
            raise RuntimeError(
                "Resolusi kamera berbeda: {} dan {}.".format(
                    self.resolution_left, self.resolution_right
                )
            )
        return self.resolution_left

    def read(self):
        if self.left is None or self.right is None:
            return None, None

        future_left = self._reader_pool.submit(self.left.read)
        future_right = self._reader_pool.submit(self.right.read)
        ok_left, frame_left = future_left.result()
        ok_right, frame_right = future_right.result()
        if not ok_left or not ok_right:
            return None, None
        return frame_left, frame_right

    def close(self):
        if self.left is not None:
            self.left.release()
        if self.right is not None:
            self.right.release()
        cv2.destroyAllWindows()
        if self._reader_pool is not None:
            self._reader_pool.shutdown(wait=False)
            self._reader_pool = ThreadPoolExecutor(max_workers=2)

def preview_cameras(left_index, right_index, width, height):
    pair = CameraPair(left_index, right_index, width, height)
    try:
        resolution = pair.open()
        print("Resolusi seragam: {}x{}".format(resolution[0], resolution[1]))
        print("Tekan q untuk keluar preview.")
        while True:
            left, right = pair.read()
            if left is None:
                print("Gagal membaca salah satu kamera.")
                break
            fps_left = pair.left.get(cv2.CAP_PROP_FPS)
            fps_right = pair.right.get(cv2.CAP_PROP_FPS)
            preview = np.hstack((left, right))
            put_status(
                preview,
                [
                    "KIRI OK | {}x{} | {:.1f} FPS".format(
                        resolution[0], resolution[1], fps_left
                    ),
                    "KANAN OK | {}x{} | {:.1f} FPS".format(
                        resolution[0], resolution[1], fps_right
                    ),
                ],
            )
            cv2.imshow("Camera Setup - Kiri | Kanan", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        pair.close()

def countdown_record(
    pair,
    duration_sec,
    left_output,
    right_output,
    title,
    countdown=10,
):
    left_output = Path(left_output)
    right_output = Path(right_output)
    left_output.parent.mkdir(parents=True, exist_ok=True)
    right_output.parent.mkdir(parents=True, exist_ok=True)

    start = time.time()
    while time.time() - start < countdown:
        left, right = pair.read()
        if left is None:
            raise RuntimeError("Gagal membaca kedua kamera saat countdown.")
        remaining = countdown - int(time.time() - start)
        preview = np.hstack((left, right))
        put_status(preview, [title, "Bergerak ke depan kamera", "Mulai dalam {}".format(max(1, remaining))])
        cv2.imshow(title, preview)
        cv2.waitKey(30)

    writer_left = None
    writer_right = None
    frame_count = 0
    started = time.time()
    fps = pair.left.get(cv2.CAP_PROP_FPS)
    if fps <= 1:
        fps = 30.0

    try:
        while time.time() - started < duration_sec:
            left, right = pair.read()
            if left is None:
                raise RuntimeError("Gagal membaca frame saat perekaman.")
            if writer_left is None:
                size = (left.shape[1], left.shape[0])
                fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                writer_left = cv2.VideoWriter(str(left_output), fourcc, fps, size)
                writer_right = cv2.VideoWriter(str(right_output), fourcc, fps, size)
                if not writer_left.isOpened() or not writer_right.isOpened():
                    raise RuntimeError("Gagal membuat file video AVI.")
            writer_left.write(left)
            writer_right.write(right)
            frame_count += 1
            elapsed = time.time() - started
            progress = min(1.0, elapsed / duration_sec)
            preview = np.hstack((left, right))
            put_status(
                preview,
                [
                    "MEREKAM OTOMATIS",
                    "Frame: {} | {:.1f}/{:.1f} detik".format(frame_count, elapsed, duration_sec),
                    "Jangan tekan tombol apa pun",
                ],
            )
            bar_x, bar_y, bar_width = 20, preview.shape[0] - 45, preview.shape[1] - 40
            cv2.rectangle(preview, (bar_x, bar_y), (bar_x + bar_width, bar_y + 16), (60, 60, 60), -1)
            cv2.rectangle(
                preview,
                (bar_x, bar_y),
                (bar_x + int(bar_width * progress), bar_y + 16),
                (0, 255, 0),
                -1,
            )
            cv2.imshow(title, preview)
            cv2.waitKey(1)
    finally:
        if writer_left:
            writer_left.release()
        if writer_right:
            writer_right.release()
        cv2.destroyAllWindows()
    print("Rekaman selesai: {} frame".format(frame_count))
    print("Video kiri : {}".format(left_output.resolve()))
    print("Video kanan: {}".format(right_output.resolve()))
    return frame_count
