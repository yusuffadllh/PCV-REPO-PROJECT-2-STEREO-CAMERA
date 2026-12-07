from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent


def find_corners(image, board_size):
    """Detect chessboard corners consistently for stereo calibration."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found = False
    corners = None
    if hasattr(cv2, "findChessboardCornersSB"):
        # Do not use EXHAUSTIVE here: on this dataset it produced inconsistent
        # corner orderings between the two cameras and unstable rectification.
        found, corners = cv2.findChessboardCornersSB(
            gray, board_size, cv2.CALIB_CB_NORMALIZE_IMAGE
        )
    if not found:
        found, corners = cv2.findChessboardCorners(
            gray,
            board_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
    if not found:
        return None
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


def corner_feature(corners, board_size, image_size):
    points = corners.reshape(-1, 2)
    center = np.mean(points, axis=0)
    min_xy = np.min(points, axis=0)
    max_xy = np.max(points, axis=0)
    area = float((max_xy[0] - min_xy[0]) * (max_xy[1] - min_xy[1]))

    grid = points.reshape(board_size[1], board_size[0], 2)
    x_vector = np.mean(grid[:, -1, :] - grid[:, 0, :], axis=0)
    y_vector = np.mean(grid[-1, :, :] - grid[0, :, :], axis=0)
    angle_x = float(np.degrees(np.arctan2(x_vector[1], x_vector[0])))
    angle_y = float(np.degrees(np.arctan2(y_vector[1], y_vector[0])))
    return np.array(
        [
            center[0] / image_size[0],
            center[1] / image_size[1],
            np.sqrt(area) / np.sqrt(image_size[0] * image_size[1]),
            (angle_x + 180.0) % 360.0 / 360.0,
            (angle_y + 180.0) % 360.0 / 360.0,
        ],
        dtype=np.float64,
    )


def extract_calibration_frames(
    left_video,
    right_video,
    board_size,
    output_left_dir,
    output_right_dir,
    sample_interval=15,
):
    left_video = Path(left_video)
    right_video = Path(right_video)
    left_dir = Path(output_left_dir)
    right_dir = Path(output_right_dir)
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)
    if sample_interval < 1:
        raise ValueError("sample_interval minimal 1.")

    left_capture = cv2.VideoCapture(str(left_video))
    right_capture = cv2.VideoCapture(str(right_video))
    if not left_capture.isOpened() or not right_capture.isOpened():
        left_capture.release()
        right_capture.release()
        raise RuntimeError("Tidak dapat membuka video kalibrasi kiri atau kanan.")

    frame_count = 0
    detected = 0
    rejected = 0
    candidates = []
    try:
        while True:
            ok_left, left = left_capture.read()
            ok_right, right = right_capture.read()
            if not ok_left or not ok_right:
                if ok_left != ok_right:
                    print("Peringatan: jumlah frame video kiri dan kanan berbeda.")
                break
            frame_count += 1
            if frame_count % sample_interval != 0:
                continue
            if left.shape[:2] != right.shape[:2]:
                raise RuntimeError("Resolusi frame video kiri dan kanan berbeda.")

            left_corners = find_corners(left, board_size)
            right_corners = find_corners(right, board_size)
            if left_corners is None or right_corners is None:
                rejected += 1
                continue

            detected += 1
            image_size = (left.shape[1], left.shape[0])
            left_feature = corner_feature(left_corners, board_size, image_size)
            right_feature = corner_feature(right_corners, board_size, image_size)
            feature = (left_feature + right_feature) / 2.0
            candidates.append(
                (feature, frame_count, left.copy(), right.copy())
            )

            preview_left = left.copy()
            preview_right = right.copy()
            cv2.drawChessboardCorners(preview_left, board_size, left_corners, True)
            cv2.drawChessboardCorners(preview_right, board_size, right_corners, True)
            preview = np.hstack((preview_left, preview_right))
            cv2.putText(
                preview,
                "Terdeteksi: {} | ditolak: {}".format(detected, rejected),
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Ekstraksi Chessboard Otomatis", preview)
            cv2.waitKey(1)
    finally:
        left_capture.release()
        right_capture.release()
        cv2.destroyAllWindows()

    selected = []
    for candidate in candidates:
        feature = candidate[0]
        if not selected:
            selected.append(candidate)
            continue
        distances = [
            float(np.linalg.norm(feature - existing[0])) for existing in selected
        ]
        if min(distances) >= 0.10:
            selected.append(candidate)

    # Hapus hanya hasil ekstraksi otomatis sebelumnya agar pasangan lama tidak
    # tercampur dengan sesi kalibrasi yang baru.
    for folder in (left_dir, right_dir):
        for old_file in folder.glob("pair_*.jpg"):
            old_file.unlink()

    saved = 0
    for index, (_, frame_number, left, right) in enumerate(selected, start=1):
        name = "pair_{:03d}.jpg".format(index)
        left_ok = cv2.imwrite(str(left_dir / name), left)
        right_ok = cv2.imwrite(str(right_dir / name), right)
        if left_ok and right_ok:
            saved += 1
        else:
            (left_dir / name).unlink(missing_ok=True)
            (right_dir / name).unlink(missing_ok=True)

    selected_count = saved

    return {
        "frame_count": frame_count,
        "detected": detected,
        "selected": selected_count,
        "rejected": rejected,
        "left_dir": left_dir,
        "right_dir": right_dir,
    }


def calibrate_stereo(
    left_dir,
    right_dir,
    board_cols,
    board_rows,
    square_cm,
    expected_baseline_cm=None,
):
    left_dir = Path(left_dir)
    right_dir = Path(right_dir)
    left_files = sorted(left_dir.glob("pair_*.jpg"))
    right_files = sorted(right_dir.glob("pair_*.jpg"))
    common_names = sorted(
        set(item.name for item in left_files).intersection(
            item.name for item in right_files
        )
    )
    if len(common_names) < 8:
        raise RuntimeError(
            "Pasangan valid hanya {}. Minimal 8, rekam atau ekstraksi ulang.".format(
                len(common_names)
            )
        )

    board_size = (board_cols, board_rows)
    grid = np.zeros((board_rows * board_cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:board_cols, 0:board_rows].T.reshape(-1, 2)
    grid *= square_cm
    object_points = []
    left_points = []
    right_points = []
    image_size = None

    for name in common_names:
        left = cv2.imread(str(left_dir / name))
        right = cv2.imread(str(right_dir / name))
        if left is None or right is None:
            continue
        if left.shape[:2] != right.shape[:2]:
            continue
        current_size = (left.shape[1], left.shape[0])
        if image_size is not None and current_size != image_size:
            raise RuntimeError("Ukuran semua gambar chessboard harus sama.")
        image_size = current_size
        left_corners = find_corners(left, board_size)
        right_corners = find_corners(right, board_size)
        if left_corners is None or right_corners is None:
            continue
        object_points.append(grid.copy())
        left_points.append(left_corners)
        right_points.append(right_corners)

    if len(object_points) < 8:
        raise RuntimeError(
            "Kalibrasi gagal: hanya {} pasangan yang masih valid.".format(
                len(object_points)
            )
        )

    left_error, left_matrix, left_dist, _, _ = cv2.calibrateCamera(
        object_points, left_points, image_size, None, None
    )
    right_error, right_matrix, right_dist, _, _ = cv2.calibrateCamera(
        object_points, right_points, image_size, None, None
    )
    stereo_error, left_matrix, left_dist, right_matrix, right_dist, R, T, E, F = (
        cv2.stereoCalibrate(
            object_points,
            left_points,
            right_points,
            left_matrix,
            left_dist,
            right_matrix,
            right_dist,
            image_size,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5),
            flags=cv2.CALIB_FIX_INTRINSIC,
        )
    )
    baseline_cm = float(np.linalg.norm(T))
    # Jangan menyimpan parameter yang jelas bertentangan dengan jarak fisik rig.
    if expected_baseline_cm is not None:
        expected = float(expected_baseline_cm)
        if expected > 0 and not (0.5 * expected <= baseline_cm <= 1.5 * expected):
            raise RuntimeError(
                "Kalibrasi ditolak: baseline hasil {:.2f} cm, sedangkan jarak fisik "
                "antarkamera sekitar {:.2f} cm. Periksa pasangan frame, pola inner-corner, "
                "dan variasi pose; file kalibrasi lama tidak ditimpa.".format(
                    baseline_cm, expected
                )
            )
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        left_matrix,
        left_dist,
        right_matrix,
        right_dist,
        image_size,
        R,
        T,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )
    map_left_x, map_left_y = cv2.initUndistortRectifyMap(
        left_matrix, left_dist, R1, P1, image_size, cv2.CV_32FC1
    )
    map_right_x, map_right_y = cv2.initUndistortRectifyMap(
        right_matrix, right_dist, R2, P2, image_size, cv2.CV_32FC1
    )

    output = PROJECT_ROOT / "config" / "stereo_calibration.npz"
    np.savez_compressed(
        str(output),
        image_width=image_size[0],
        image_height=image_size[1],
        camera_left=left_matrix,
        distortion_left=left_dist,
        camera_right=right_matrix,
        distortion_right=right_dist,
        rotation=R,
        translation=T,
        rect_left=R1,
        rect_right=R2,
        projection_left=P1,
        projection_right=P2,
        reprojection=Q,
        map_left_x=map_left_x,
        map_left_y=map_left_y,
        map_right_x=map_right_x,
        map_right_y=map_right_y,
    )
    yaml_output = PROJECT_ROOT / "config" / "stereo_calibration.yaml"
    fs = cv2.FileStorage(str(yaml_output), cv2.FILE_STORAGE_WRITE)
    fs.write("camera_left", left_matrix)
    fs.write("distortion_left", left_dist)
    fs.write("camera_right", right_matrix)
    fs.write("distortion_right", right_dist)
    fs.write("rotation", R)
    fs.write("translation", T)
    fs.write("essential", E)
    fs.write("fundamental", F)
    fs.write("rect_left", R1)
    fs.write("rect_right", R2)
    fs.write("projection_left", P1)
    fs.write("projection_right", P2)
    fs.write("reprojection", Q)
    fs.write("image_size", np.array([image_size], dtype=np.float64).T)
    fs.release()

    return {
        "valid_pairs": len(object_points),
        "left_error": float(left_error),
        "right_error": float(right_error),
        "stereo_error": float(stereo_error),
        "baseline_cm": baseline_cm,
        "camera_left": left_matrix,
        "camera_right": right_matrix,
        "distortion_left": left_dist,
        "distortion_right": right_dist,
        "rotation": R,
        "translation": T,
        "npz": output,
        "yaml": yaml_output,
    }


def load_calibration(path=None):
    if path is None:
        path = PROJECT_ROOT / "config" / "stereo_calibration.npz"
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("File kalibrasi tidak ditemukan: {}".format(path))
    if path.suffix.lower() == ".npz":
        with np.load(str(path), allow_pickle=False) as data:
            return {key: data[key].copy() for key in data.files}
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        fs.release()
        raise RuntimeError("Gagal membaca kalibrasi YAML.")
    names = [
        "camera_left",
        "distortion_left",
        "camera_right",
        "distortion_right",
        "rotation",
        "translation",
        "rect_left",
        "rect_right",
        "projection_left",
        "projection_right",
        "reprojection",
        "image_size",
    ]
    result = {}
    for name in names:
        node = fs.getNode(name)
        if not node.empty():
            result[name] = node.mat()
    fs.release()
    if "image_size" in result:
        result["image_width"] = int(result["image_size"][0, 0])
        result["image_height"] = int(result["image_size"][1, 0])
    required = (
        "camera_left",
        "distortion_left",
        "camera_right",
        "distortion_right",
        "rect_left",
        "rect_right",
        "projection_left",
        "projection_right",
        "reprojection",
    )
    if any(name not in result for name in required):
        raise RuntimeError("Parameter wajib pada kalibrasi YAML tidak lengkap.")
    image_size = (
        result["image_width"],
        result["image_height"],
    )
    result["map_left_x"], result["map_left_y"] = cv2.initUndistortRectifyMap(
        result["camera_left"],
        result["distortion_left"],
        result["rect_left"],
        result["projection_left"],
        image_size,
        cv2.CV_32FC1,
    )
    result["map_right_x"], result["map_right_y"] = cv2.initUndistortRectifyMap(
        result["camera_right"],
        result["distortion_right"],
        result["rect_right"],
        result["projection_right"],
        image_size,
        cv2.CV_32FC1,
    )
    return result
