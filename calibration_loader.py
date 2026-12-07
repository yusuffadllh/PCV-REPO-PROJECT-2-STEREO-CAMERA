
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent

CANONICAL_KEYS = (
    "K1", "D1", "K2", "D2", "R", "T", "R1", "R2", "P1", "P2", "Q",
)

def _as_mat(value):
    return np.asarray(value, dtype=np.float64)

def _finalize(calib, image_size=None):
    calib = {key: _as_mat(calib[key]) for key in CANONICAL_KEYS if key in calib}

    baseline = float(np.linalg.norm(calib["T"]))
    if baseline > 1.5:
        scale = 0.01
        calib["T"] = calib["T"] * scale
        calib["Q"] = calib["Q"].copy()
        calib["Q"][3, 2] = calib["Q"][3, 2] / scale
        calib["P2"] = calib["P2"].copy()
        calib["P2"][0, 3] = calib["P2"][0, 3] * scale
        baseline = float(np.linalg.norm(calib["T"]))

    calib["baseline_m"] = baseline
    calib["f"] = float(calib["P1"][0, 0])

    if image_size is None:
        image_size = (640, 480)
    calib["image_width"], calib["image_height"] = int(image_size[0]), int(image_size[1])

    size = (calib["image_width"], calib["image_height"])
    calib["map_left_x"], calib["map_left_y"] = cv2.initUndistortRectifyMap(
        calib["K1"], calib["D1"], calib["R1"], calib["P1"], size, cv2.CV_32FC1)
    calib["map_right_x"], calib["map_right_y"] = cv2.initUndistortRectifyMap(
        calib["K2"], calib["D2"], calib["R2"], calib["P2"], size, cv2.CV_32FC1)
    return calib

def _load_npz_root(path):
    with np.load(str(path), allow_pickle=False) as data:
        calib = {key: data[key].copy() for key in data.files}
    return _finalize(calib)

def _load_npz_config(path):
    with np.load(str(path), allow_pickle=False) as data:
        raw = {key: data[key].copy() for key in data.files}
    calib = {
        "K1": raw["camera_left"], "D1": raw["distortion_left"],
        "K2": raw["camera_right"], "D2": raw["distortion_right"],
        "R": raw["rotation"], "T": raw["translation"],
        "R1": raw["rect_left"], "R2": raw["rect_right"],
        "P1": raw["projection_left"], "P2": raw["projection_right"],
        "Q": raw["reprojection"],
    }
    size = (int(raw.get("image_width", 640)), int(raw.get("image_height", 480)))
    return _finalize(calib, size)

def _load_yaml(path):
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        fs.release()
        raise RuntimeError("Gagal membaca YAML: {}".format(path))
    names = ["mtx_left", "dist_left", "mtx_right", "dist_right",
             "K1", "D1", "K2", "D2",
             "R", "T", "R1", "R2", "P1", "P2", "Q", "image_size"]
    raw = {}
    for name in names:
        node = fs.getNode(name)
        if not node.empty():
            raw[name] = node.mat()
    fs.release()

    size = (640, 480)
    if "image_size" in raw:
        size = (int(raw["image_size"][0, 0]), int(raw["image_size"][1, 0]))
    elif "image_width" in raw and "image_height" in raw:
        w_node = fs.getNode("image_width")
        h_node = fs.getNode("image_height")
        if not w_node.empty() and not h_node.empty():
            size = (int(w_node.real()), int(h_node.real()))

    if "mtx_left" in raw:
        calib = {
            "K1": raw["mtx_left"], "D1": raw["dist_left"],
            "K2": raw["mtx_right"], "D2": raw["dist_right"],
            "R": raw["R"], "T": raw["T"],
            "R1": raw["R1"], "R2": raw["R2"],
            "P1": raw["P1"], "P2": raw["P2"], "Q": raw["Q"],
        }
    elif "K1" in raw:
        calib = {
            "K1": raw["K1"], "D1": raw["D1"],
            "K2": raw["K2"], "D2": raw["D2"],
            "R": raw["R"], "T": raw["T"],
            "R1": raw["R1"], "R2": raw["R2"],
            "P1": raw["P1"], "P2": raw["P2"], "Q": raw["Q"],
        }
    else:
        raise RuntimeError("Format YAML kalibrasi tidak dikenal: {}".format(path))
    return _finalize(calib, size)

def load_calibration_file(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(str(path), allow_pickle=False) as data:
            keys = set(data.files)
        if "camera_left" in keys:
            return _load_npz_config(path)
        return _load_npz_root(path)
    if suffix in (".yaml", ".yml"):
        return _load_yaml(path)
    raise RuntimeError("Format kalibrasi tidak dikenal: {}".format(path))

def score_calibration(calib, expected_baseline_cm=11.0):
    T = calib["T"].ravel()
    baseline = calib["baseline_m"]
    fx = calib["f"]

    tx_p2 = float(calib["P2"][0, 3]) / fx
    tx_t = float(T[0])
    tx_q = -1.0 / float(calib["Q"][3, 2]) if abs(calib["Q"][3, 2]) > 1e-9 else 0.0

    score = 0.0

    signs = [np.sign(tx_p2), np.sign(tx_t), np.sign(tx_q)]
    if not (signs[0] == signs[1] == signs[2] and signs[0] != 0):
        return np.inf, "tanda Tx P2/T/Q tidak konsisten (kamera tertukar)"

    refs = np.array([abs(tx_p2), abs(tx_t), abs(tx_q)])
    spread = (refs.max() - refs.min()) / max(refs.mean(), 1e-9)
    if spread > 0.15:
        return np.inf, "Tx P2/T/Q selisih {:.0f}%".format(spread * 100)
    score += spread * 2.0

    expected = expected_baseline_cm / 100.0
    if not (0.5 * expected <= baseline <= 1.5 * expected):
        return np.inf, "baseline {:.1f} cm di luar rentang rig ~{:.0f} cm".format(
            baseline * 100, expected_baseline_cm)
    score += abs(baseline - expected) / expected

    rot_angle = float(np.degrees(np.arccos(np.clip((np.trace(calib["R"]) - 1) / 2, -1, 1))))
    score += rot_angle / 10.0

    return score, "baseline {:.2f} cm, rotasi {:.1f}°".format(baseline * 100, rot_angle)

def pick_best_calibration(expected_baseline_cm=11.0, verbose=True):
    candidates = [
        PROJECT_ROOT / "calibration.npz",
        PROJECT_ROOT / "config" / "stereo_calibration.npz",
        PROJECT_ROOT / "stereo_calibration.yaml",
    ]
    best = None
    best_path = None
    best_score = np.inf
    for path in candidates:
        if not path.is_file():
            continue
        try:
            calib = load_calibration_file(path)
        except Exception as error:
            if verbose:
                print("  [skip] {}: {}".format(path.name, error))
            continue
        score, reason = score_calibration(calib, expected_baseline_cm)
        status = "DITOLAK ({})".format(reason) if np.isinf(score) else reason
        if verbose:
            print("  {:<35} skor {:>8.3f}  {}".format(path.name, score, status))
        if score < best_score:
            best_score = score
            best = calib
            best_path = path
    return best, best_path
