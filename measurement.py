import cv2
import numpy as np

class StereoMeasurer:

    def __init__(self, calib: dict):
        self.calib = calib
        self.Q = calib['Q']
        self.P1 = calib['P1']
        self.f = calib['f']
        self.baseline = calib['baseline_m']

        self._smooth_dist = None

        self.stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=96,
            blockSize=7,
            P1=8 * 3 * 7 ** 2,
            P2=32 * 3 * 7 ** 2,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32)

    def rectify(self, left, right):
        rect_l = cv2.remap(left, self.calib['map_left_x'],
                           self.calib['map_left_y'], cv2.INTER_LINEAR)
        rect_r = cv2.remap(right, self.calib['map_right_x'],
                           self.calib['map_right_y'], cv2.INTER_LINEAR)
        return rect_l, rect_r

    def compute_disparity(self, rect_left, rect_right):
        gray_l = cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(rect_right, cv2.COLOR_BGR2GRAY)
        disp = self.stereo.compute(gray_l, gray_r).astype(np.float32) / 16.0
        disp[disp <= 0] = np.nan
        return disp

    def to_3d(self, disparity):
        disp_filled = np.nan_to_num(disparity, nan=0.0)
        points = cv2.reprojectImageTo3D(disp_filled, self.Q).astype(np.float64)
        valid = (disp_filled > 0) & np.all(np.abs(points) <= 10000, axis=2)
        points[~valid] = np.nan
        return points

    def depth_at(self, disparity, x, y, win=5):
        h, w = disparity.shape
        x0, x1 = max(0, x - win), min(w, x + win + 1)
        y0, y1 = max(0, y - win), min(h, y + win + 1)
        patch = disparity[y0:y1, x0:x1]
        valid = patch[np.isfinite(patch)]
        if valid.size == 0:
            return None
        d = float(np.median(valid))
        if d <= 0:
            return None
        return self.f * self.baseline / d

    def measure_bbox(self, disparity, bbox, smoothing_state=None, alpha=0.3):
        x, y, w, h = bbox
        H, W = disparity.shape
        x, y = max(0, int(x)), max(0, int(y))
        w, h = min(W - x, int(w)), min(H - y, int(h))
        if w <= 0 or h <= 0:
            return None

        patch = disparity[y:y + h, x:x + w]
        valid = patch[np.isfinite(patch)]
        if valid.size < 20:
            return None

        d = float(np.percentile(valid, 75))
        if d <= 0:
            return None
        dist = self.f * self.baseline / d

        if smoothing_state is not None:
            if smoothing_state.get('dist') is None:
                smoothing_state['dist'] = dist
            else:
                smoothing_state['dist'] = alpha * dist + (1 - alpha) * smoothing_state['dist']
            dist = smoothing_state['dist']

        return {
            'distance': dist,
            'width': w * dist / self.f,
            'height': h * dist / self.f,
        }

    def _valid_3d_point(self, points_3d, disparity, x, y, radius=10):
        h, w = disparity.shape
        x0, x1 = max(0, int(x) - radius), min(w, int(x) + radius + 1)
        y0, y1 = max(0, int(y) - radius), min(h, int(y) + radius + 1)
        p = points_3d[y0:y1, x0:x1]
        d = disparity[y0:y1, x0:x1]
        mask = (d > 0) & np.isfinite(p).all(axis=2) & (p[:, :, 2] > 0)
        if np.count_nonzero(mask) < 4:
            return None
        return np.median(p[mask], axis=0)

    def measure_person(self, points_3d, disparity, box):
        x1, y1, x2, y2 = box
        cx = (x1 + x2) // 2
        span = y2 - y1
        top = self._valid_3d_point(points_3d, disparity, cx,
                                   y1 + max(4, int(span * 0.04)), 12)
        bottom = self._valid_3d_point(points_3d, disparity, cx,
                                      y2 - max(5, int(span * 0.04)), 12)
        if top is None or bottom is None:
            for frac in (0.08, 0.12, 0.18):
                top = self._valid_3d_point(points_3d, disparity, cx,
                                           int(y1 + span * frac), 14)
                bottom = self._valid_3d_point(points_3d, disparity, cx,
                                              int(y2 - span * frac), 14)
                if top is not None and bottom is not None:
                    break
        if top is None or bottom is None:
            return None
        return {
            'height_cm': float(np.linalg.norm(top - bottom)) * 100.0,
            'distance_cm': float((top[2] + bottom[2]) / 2.0) * 100.0,
        }

    def measure_chessboard_object(self, rect_left, points_3d, disparity,
                                  board_cols, board_rows, square_cm):
        pattern = (int(board_cols), int(board_rows))
        gray = cv2.cvtColor(rect_left, cv2.COLOR_BGR2GRAY)
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        found, corners = cv2.findChessboardCorners(gray, pattern, flags)
        if not found:
            return None, None
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
        pts = corners.reshape(-1, 2)

        width_nominal = float((board_cols + 1) * square_cm)
        height_nominal = float((board_rows + 1) * square_cm)

        width_measured = height_measured = None
        grid = pts.reshape(int(board_rows), int(board_cols), 2)
        corners_px = [grid[0, 0], grid[0, -1], grid[-1, -1], grid[-1, 0]]
        p3 = [self._valid_3d_point(points_3d, disparity, int(p[0]), int(p[1]), 8)
              for p in corners_px]
        if all(p is not None for p in p3):
            w_top = np.linalg.norm(p3[1] - p3[0])
            w_bot = np.linalg.norm(p3[2] - p3[3])
            h_left = np.linalg.norm(p3[3] - p3[0])
            h_right = np.linalg.norm(p3[2] - p3[1])
            width_measured = float((w_top + w_bot) / 2.0) * 100.0
            height_measured = float((h_left + h_right) / 2.0) * 100.0

        center = np.mean(pts, axis=0)
        pc = self._valid_3d_point(points_3d, disparity,
                                  int(center[0]), int(center[1]), 10)
        if pc is None:
            return None, corners

        obj = {
            'width_cm': width_measured if width_measured else width_nominal,
            'height_cm': height_measured if height_measured else height_nominal,
            'width_nominal_cm': width_nominal,
            'height_nominal_cm': height_nominal,
            'distance_cm': float(pc[2]) * 100.0,
        }
        return obj, corners

def load_calibration(path=None):
    if path is not None:
        from calibration_loader import load_calibration_file
        return load_calibration_file(path)
    from calibration_loader import pick_best_calibration
    calib, used = pick_best_calibration()
    return calib
