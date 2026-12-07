import cv2
import numpy as np

class StereoProcessor:

    def __init__(self, num_disparities=64, block_size=5, min_disparity=0):
        if num_disparities % 16 != 0:
            raise ValueError("num_disparities harus kelipatan 16.")
        if block_size < 3 or block_size % 2 == 0:
            raise ValueError("block_size harus ganjil dan minimal 3.")
        if min_disparity < 0:
            raise ValueError("min_disparity harus >= 0 untuk konfigurasi kamera ini.")

        self.min_disparity = int(min_disparity)
        self.num_disparities = int(num_disparities)

        self.stereo = cv2.StereoSGBM_create(
            minDisparity=self.min_disparity,
            numDisparities=self.num_disparities,
            blockSize=block_size,
            P1=8 * 3 * block_size * block_size,
            P2=32 * 3 * block_size * block_size,
            disp12MaxDiff=1,
            preFilterCap=31,
            uniquenessRatio=8,
            speckleWindowSize=100,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def compute(self, left, right):
        if left is None or right is None or left.shape != right.shape:
            raise ValueError("Frame kiri dan kanan harus tersedia dan berukuran sama.")

        left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

        disparity_int = self.stereo.compute(left_gray, right_gray)
        disparity = disparity_int.astype(np.float32) / 16.0


        valid = (
            (disparity > self.min_disparity)
            & (disparity > 0.5)
        )

        disparity_view = np.zeros(disparity.shape, dtype=np.uint8)
        if np.any(valid):
            magnitude = np.abs(disparity[valid])
            maximum = max(1.0, float(np.percentile(magnitude, 98)))
            scaled = np.clip(np.abs(disparity) / maximum * 255.0, 0, 255)
            disparity_view[valid] = scaled[valid].astype(np.uint8)

        return disparity, disparity_view

def reconstruct(disparity, calibration):
    points_3d = cv2.reprojectImageTo3D(
        np.asarray(disparity, dtype=np.float32),
        calibration["reprojection"],
    ).astype(np.float64)

    points_3d[~np.isfinite(points_3d).all(axis=2)] = np.nan
    points_3d[np.abs(points_3d) > 100000] = np.nan
    return points_3d
