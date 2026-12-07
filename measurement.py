import csv
from pathlib import Path

import cv2
import numpy as np

from rectification import rectify_pair
from disparity import StereoProcessor, reconstruct


MISSING_SUBJECT_HEIGHT_CM = 20.0


MIN_DEPTH_CM = 70.0
MAX_DEPTH_CM = 1000.0
MIN_DISPARITY = 0.0

def _dominant_depth_cloud(points_3d, disparity, roi, min_points=30):
    x, y, w, h = map(int, roi)
    image_h, image_w = disparity.shape

    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(image_w, x + w)
    y1 = min(image_h, y + h)

    if x1 <= x0 or y1 <= y0:
        return None

    d = disparity[y0:y1, x0:x1]
    p = points_3d[y0:y1, x0:x1]

    valid = (
        (d > MIN_DISPARITY)
        & (d > 0.5)
        & np.isfinite(p).all(axis=2)
        & (p[:, :, 2] > MIN_DEPTH_CM)
        & (p[:, :, 2] < MAX_DEPTH_CM)
    )

    if np.count_nonzero(valid) < min_points:
        return None

    ds = d[valid]
    pts = p[valid]


    bins = np.arange(MIN_DISPARITY - 0.5, 64.5, 1.0)
    counts, edges = np.histogram(ds, bins=bins)

    if counts.size == 0 or int(counts.max()) == 0:
        return None

    mode_index = int(np.argmax(counts))
    dominant_disparity = float(
        (edges[mode_index] + edges[mode_index + 1]) / 2.0
    )


    tolerance_px = max(1.25, abs(dominant_disparity) * 0.06)
    inlier_mask = np.abs(ds - dominant_disparity) <= tolerance_px
    foreground = pts[inlier_mask]
    foreground_disparity = ds[inlier_mask]

    if len(foreground) < min_points:
        return None


    if len(foreground) < 0.10 * len(pts):
        return None






    z = foreground[:, 2]
    z_med = float(np.median(z))
    best_sel = None
    for lo in np.arange(max(z_med - 25, MIN_DEPTH_CM), z_med + 25, 5.0):
        sel = (z >= lo) & (z < lo + 20.0)
        if int(sel.sum()) > (0 if best_sel is None else int(best_sel.sum())):
            best_sel = sel
    if best_sel is not None and int(best_sel.sum()) >= min_points:
        if float(best_sel.mean()) >= 0.20:
            foreground = foreground[best_sel]
            foreground_disparity = foreground_disparity[best_sel]

    return {
        "points": foreground,
        "disparities": foreground_disparity,
        "median_depth_cm": float(np.median(foreground[:, 2])),
        "median_disparity_px": float(np.median(foreground_disparity)),
        "dominant_disparity_px": dominant_disparity,
        "tolerance_px": float(tolerance_px),
        "valid_points": int(len(foreground)),
        "valid_roi_points": int(len(pts)),
    }

def _cluster_mask(disparity, points_3d, roi, z_center, z_tol):
    x, y, w, h = map(int, roi)
    image_h, image_w = disparity.shape

    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(image_w, x + w)
    y1 = min(image_h, y + h)

    if x1 <= x0 or y1 <= y0:
        return None

    d = disparity[y0:y1, x0:x1]
    p = points_3d[y0:y1, x0:x1]

    return (
        (d > 0.5)
        & np.isfinite(p).all(axis=2)
        & (p[:, :, 2] > MIN_DEPTH_CM)
        & (p[:, :, 2] < MAX_DEPTH_CM)
        & (np.abs(p[:, :, 2] - z_center) <= z_tol)
    )

def _measure_object(points_3d, disparity, roi, calibration):
    cluster = _dominant_depth_cloud(
        points_3d, disparity, roi, min_points=30
    )
    if cluster is None:
        return None

    z_med = cluster["median_depth_cm"]
    mask = _cluster_mask(
        disparity, points_3d, roi, z_med,
        max(12.0, 0.15 * z_med),
    )
    if mask is None:
        return None

    rows = np.nonzero(mask.sum(axis=1) >= 2)[0]
    cols = np.nonzero(mask.sum(axis=0) >= 2)[0]
    if len(rows) < 5 or len(cols) < 5:
        return None

    proj = calibration["projection_left"]
    fx = float(proj[0, 0])
    fy = float(proj[1, 1])

    width_cm = (cols[-1] - cols[0] + 1) * z_med / fx
    height_cm = (rows[-1] - rows[0] + 1) * z_med / fy

    return {
        "width_cm": float(width_cm),
        "height_cm": float(height_cm),
        **cluster,
    }

def _measure_person(
    points_3d,
    disparity,
    roi,
    calibration,
    correction_cm=MISSING_SUBJECT_HEIGHT_CM,
):
    cluster = _dominant_depth_cloud(
        points_3d, disparity, roi, min_points=100
    )
    if cluster is None:
        return None

    z_med = cluster["median_depth_cm"]
    mask = _cluster_mask(
        disparity, points_3d, roi, z_med,
        max(15.0, 0.20 * z_med),
    )
    if mask is None:
        return None

    rows = np.nonzero(mask.sum(axis=1) >= 2)[0]
    if len(rows) < 10:
        return None

    proj = calibration["projection_left"]
    fy = float(proj[1, 1])

    visible_height = (rows[-1] - rows[0] + 1) * z_med / fy

    return {
        "visible_height_cm": float(visible_height),
        "height_cm": float(visible_height) + float(correction_cm),
        "correction_cm": float(correction_cm),
        **cluster,
    }

def _choose_roi(title, image):
    print(title)
    print("Tarik kotak pas di objek, tekan ENTER/SPACE untuk konfirmasi.")
    print("Tekan C atau ESC untuk membatalkan.")

    roi = cv2.selectROI(
        title,
        image,
        showCrosshair=True,
        fromCenter=False,
    )
    try:
        cv2.destroyWindow(title)
    except cv2.error:
        pass

    if roi[2] < 3 or roi[3] < 3:
        return None

    return tuple(int(v) for v in roi)

def _choose_frame(left_cap, right_cap, count):
    window = "Pilih Frame (slider / panah | ENTER = pakai | ESC = batal)"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    state = {"index": max(0, count // 2), "left": None, "right": None}

    def _show(pos):
        index = int(pos)
        left_cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        right_cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok_l, frame_l = left_cap.read()
        ok_r, frame_r = right_cap.read()
        if not (ok_l and ok_r):
            return
        state["index"] = index
        state["left"] = frame_l
        state["right"] = frame_r
        view = np.hstack((frame_l, frame_r))
        cv2.putText(
            view,
            "Frame {} / {}".format(index, count - 1),
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
        cv2.imshow(window, view)

    cv2.createTrackbar("frame", window, state["index"], count - 1, _show)
    _show(state["index"])
    print("\nGeser slider / tekan panah kiri-kanan untuk memilih pose")
    print("(diri tegak / diri sambil pegang benda).")
    print("ENTER atau SPACE untuk pakai frame ini, ESC untuk batal.")

    accepted = False
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key in (13, 10, 32):
            accepted = True
            break
        if key == 27:
            break
        if key in (81, 2):
            state["index"] = max(0, state["index"] - 1)
            cv2.setTrackbarPos("frame", window, state["index"])
        elif key in (83, 3):
            state["index"] = min(count - 1, state["index"] + 1)
            cv2.setTrackbarPos("frame", window, state["index"])

    try:
        cv2.destroyWindow(window)
    except cv2.error:
        pass

    if not accepted or state["left"] is None:
        return None
    return state["index"], state["left"], state["right"]

def _ask_correction_cm():
    while True:
        raw = input(
            "Tinggi bagian tubuh yang TERPOTONG di frame (cm, "
            "isi 0 kalau kaki sampai lantai kelihatan): "
        ).strip()
        try:
            value = float(raw)
        except ValueError:
            print("Masukkan angka, mis. 0 atau 45.")
            continue
        if value < 0:
            print("Tidak boleh negatif.")
            continue
        return value

def process_video(
    left_video,
    right_video,
    calibration,
    output_csv,
    actual_subject=None,
    actual_object=None,
    num_disparities=64,
    block_size=5,
    board_cols=9,
    board_rows=6,
    square_cm=2.5,
    missing_subject_height_cm=MISSING_SUBJECT_HEIGHT_CM,
):
    left_cap = cv2.VideoCapture(str(left_video))
    right_cap = cv2.VideoCapture(str(right_video))

    if not left_cap.isOpened() or not right_cap.isOpened():
        left_cap.release()
        right_cap.release()
        raise RuntimeError("Video kiri/kanan tidak dapat dibuka.")

    try:
        count_l = int(left_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        count_r = int(right_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        chosen = _choose_frame(left_cap, right_cap, min(count_l, count_r))
        if chosen is None:
            print("Pengukuran dibatalkan.")
            return
        frame_index, left_raw, right_raw = chosen

        if count_l <= 0 or count_r <= 0:
            raise RuntimeError("Video tidak memiliki frame.")

        expected = (
            int(calibration["image_height"]),
            int(calibration["image_width"]),
        )
        if (
            left_raw.shape[:2] != expected
            or right_raw.shape[:2] != expected
        ):
            raise RuntimeError(
                "Resolusi video tidak sesuai kalibrasi {}x{}.".format(
                    expected[1], expected[0]
                )
            )

        left, right = rectify_pair(left_raw, right_raw, calibration)


        preview = np.hstack((left, right))
        cv2.putText(
            preview,
            "FRAME {} SUDAH DIREKTIFIKASI (KIRI | KANAN)".format(frame_index),
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        cv2.imshow("Pasangan stereo sudah direktifikasi", preview)
        print("\nFrame {} ditampilkan.".format(frame_index))
        print("Pastikan orang dan papan terlihat pada kedua gambar.")
        print("Tekan tombol apa saja untuk lanjut, ESC untuk batal.")
        key = cv2.waitKey(0) & 0xFF
        try:
            cv2.destroyWindow("Pasangan stereo sudah direktifikasi")
        except cv2.error:
            pass
        if key == 27:
            print("Pengukuran dibatalkan.")
            return

        person_roi = _choose_roi(
            "ROI ORANG: tarik dari kepala ke batas tubuh yang terlihat",
            left,
        )
        if person_roi is None:
            print("ROI orang dibatalkan.")
            return

        missing_subject_height_cm = _ask_correction_cm()

        object_roi = _choose_roi(
            "ROI PAPAN/BENDA: batas luar benda saja, jangan ikutkan tangan "
            "(C/ESC = lewati)",
            left,
        )
        if object_roi is None:
            print("Benda dilewati, hanya mengukur orang.")


        processor = StereoProcessor(
            num_disparities=64,
            block_size=block_size,
            min_disparity=0,
        )
        disparity, disparity_view = processor.compute(left, right)


        points_3d = reconstruct(disparity, calibration)

        subject = _measure_person(
            points_3d,
            disparity,
            person_roi,
            calibration,
            correction_cm=missing_subject_height_cm,
        )
        obj = (
            _measure_object(
                points_3d,
                disparity,
                object_roi,
                calibration,
            )
            if object_roi is not None
            else None
        )

        valid_mask = (disparity > MIN_DISPARITY) & (disparity > 0.5)
        valid_ratio = 100.0 * np.count_nonzero(valid_mask) / disparity.size
        print(
            "\nDisparity positif valid seluruh gambar: {:.1f}%".format(
                valid_ratio
            )
        )

        headers = [
            "frame",
            "timestamp_s",
            "subject_visible_height_cm",
            "subject_correction_cm",
            "subject_height_cm",
            "object_width_cm",
            "object_height_cm",
            "subject_median_depth_cm",
            "object_median_depth_cm",
            "subject_median_disparity_px",
            "object_median_disparity_px",
            "subject_valid_points",
            "object_valid_points",
        ]
        row = {key: "" for key in headers}
        row["frame"] = frame_index

        fps = left_cap.get(cv2.CAP_PROP_FPS)
        timestamp = frame_index / fps if fps > 0 else 0.0
        row["timestamp_s"] = "{:.3f}".format(timestamp)

        if subject is not None:
            row.update({
                "subject_visible_height_cm": "{:.2f}".format(
                    subject["visible_height_cm"]
                ),
                "subject_correction_cm": "{:.2f}".format(
                    subject["correction_cm"]
                ),
                "subject_height_cm": "{:.2f}".format(
                    subject["height_cm"]
                ),
                "subject_median_depth_cm": "{:.2f}".format(
                    subject["median_depth_cm"]
                ),
                "subject_median_disparity_px": "{:.2f}".format(
                    subject["median_disparity_px"]
                ),
                "subject_valid_points": subject["valid_points"],
            })

            print("\n===== HASIL ORANG =====")
            print(
                "Tinggi terlihat : {:.2f} cm".format(
                    subject["visible_height_cm"]
                )
            )
            print(
                "Koreksi         : +{:.2f} cm".format(
                    subject["correction_cm"]
                )
            )
            print(
                "Estimasi tinggi : {:.2f} cm".format(
                    subject["height_cm"]
                )
            )
            print(
                "Disparity median: {:.2f} px".format(
                    subject["median_disparity_px"]
                )
            )
            print(
                "Kedalaman median: {:.2f} cm".format(
                    subject["median_depth_cm"]
                )
            )
            print(
                "Titik terpilih  : {}".format(subject["valid_points"])
            )
        else:
            print(
                "\nOrang belum terukur. Pastikan ROI hanya mencakup tubuh "
                "yang terlihat dan tidak terlalu banyak background."
            )

        if obj is not None:
            row.update({
                "object_width_cm": "{:.2f}".format(obj["width_cm"]),
                "object_height_cm": "{:.2f}".format(obj["height_cm"]),
                "object_median_depth_cm": "{:.2f}".format(
                    obj["median_depth_cm"]
                ),
                "object_median_disparity_px": "{:.2f}".format(
                    obj["median_disparity_px"]
                ),
                "object_valid_points": obj["valid_points"],
            })

            print("\n===== HASIL BENDA =====")
            print(
                "Lebar benda  : {:.2f} cm".format(obj["width_cm"])
            )
            print(
                "Tinggi benda : {:.2f} cm".format(obj["height_cm"])
            )
            print(
                "Titik terpilih: {}".format(obj["valid_points"])
            )
        else:
            print(
                "\nBenda belum terukur. Kalau ada benda, pilih benda saja "
                "tanpa tangan dan background."
            )

        csv_path = Path(output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            if subject is not None or obj is not None:
                writer.writerow(row)

        result = left.copy()
        x, y, w, h = person_roi
        cv2.rectangle(result, (x, y), (x + w, y + h), (255, 140, 0), 2)
        if object_roi is not None:
            x, y, w, h = object_roi
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow("ROI terpilih (biru = orang, hijau = benda)", result)
        cv2.imshow("Disparity", disparity_view)
        print("\nCSV:", csv_path.resolve())
        print("Tekan tombol apa saja untuk menutup hasil.")
        cv2.waitKey(0)

    finally:
        left_cap.release()
        right_cap.release()
        cv2.destroyAllWindows()
