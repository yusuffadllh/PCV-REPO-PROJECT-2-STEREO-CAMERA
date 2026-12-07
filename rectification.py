import cv2
import numpy as np

def rectify_pair(left, right, calibration):
    left_rectified = cv2.remap(
        left,
        calibration["map_left_x"],
        calibration["map_left_y"],
        cv2.INTER_LINEAR,
    )
    right_rectified = cv2.remap(
        right,
        calibration["map_right_x"],
        calibration["map_right_y"],
        cv2.INTER_LINEAR,
    )
    return left_rectified, right_rectified

def draw_epipolar_lines(left_rectified, right_rectified, spacing=40):
    left = left_rectified.copy()
    right = right_rectified.copy()
    height = min(left.shape[0], right.shape[0])
    width = left.shape[1]
    for y in range(0, height, spacing):
        cv2.line(left, (0, y), (width - 1, y), (0, 255, 0), 1)
        cv2.line(right, (0, y), (width - 1, y), (0, 255, 0), 1)
    return left, right

def show_rectification(left_raw, right_raw, calibration, save_path=None):
    left_rectified, right_rectified = rectify_pair(left_raw, right_raw, calibration)
    left_lines, right_lines = draw_epipolar_lines(left_rectified, right_rectified)

    cv2.imshow("1 - Sebelum Rectification", np.hstack((left_raw, right_raw)))
    cv2.imshow("2 - Setelah Rectification", np.hstack((left_rectified, right_rectified)))
    cv2.imshow("3 - Garis Epipolar Hijau", np.hstack((left_lines, right_lines)))
    if save_path is not None:
        cv2.imwrite(str(save_path), np.hstack((left_lines, right_lines)))
