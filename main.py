from datetime import datetime
from pathlib import Path
import csv
import sys

import cv2
import numpy as np

from utils import (
    PROJECT_ROOT,
    load_settings,
    save_settings,
    input_nonnegative_int,
    input_positive_int,
    input_positive_float,
    input_optional_float,
)

from camera_manager import CameraPair, preview_cameras, countdown_record
from calibration import (
    extract_calibration_frames,
    calibrate_stereo,
    load_calibration,
)
from rectification import show_rectification
from measurement import process_video
from evaluation import evaluate_manual_values

def print_menu():
    print("\n=== Sistem Ukur Stereo Kamera ===")
    print("1. Camera Setup")
    print("2. Chessboard Calibration")
    print("3. Stereo Rectification")
    print("4. Subject and Object Measurement")
    print("5. Evaluation")
    print("6. Exit")

def camera_setup(settings):
    print("\n[1/6] Camera Setup")


    left = input_nonnegative_int(
        "Indeks kamera kiri",
        settings["left_camera"],
    )

    right = input_nonnegative_int(
        "Indeks kamera kanan",
        settings["right_camera"],
    )

    if left == right:
        print("Indeks kiri dan kanan tidak boleh sama.")
        return

    width = input_positive_int(
        "Resolusi lebar",
        settings["width"],
    )

    height = input_positive_int(
        "Resolusi tinggi",
        settings["height"],
    )

    pair = CameraPair(left, right, width, height)

    try:
        resolution = pair.open()

    except (RuntimeError, ValueError) as error:
        pair.close()
        print("Error:", error)
        return

    pair.close()

    settings.update(
        {
            "left_camera": left,
            "right_camera": right,
            "width": resolution[0],
            "height": resolution[1],
        }
    )

    save_settings(settings)

    print(
        "Kamera siap. Resolusi kiri-kanan: {}x{}".format(
            resolution[0],
            resolution[1],
        )
    )

    preview_cameras(
        left,
        right,
        resolution[0],
        resolution[1],
    )

def chessboard_calibration(settings):
    print("\n[2/6] Chessboard Calibration")

    board_cols = input_positive_int(
        "Inner corners kolom",
        settings["board_cols"],
    )

    board_rows = input_positive_int(
        "Inner corners baris",
        settings["board_rows"],
    )

    square_cm = input_positive_float(
        "Ukuran satu kotak cm",
        settings["square_cm"],
    )

    countdown = input_positive_int(
        "Countdown detik",
        settings["countdown_sec"],
    )

    duration = input_positive_float(
        "Durasi rekaman kalibrasi detik",
        settings["calibration_duration_sec"],
    )

    interval = input_positive_int(
        "Sampling setiap frame ke-",
        settings["sample_interval"],
    )

    settings.update(
        {
            "board_cols": board_cols,
            "board_rows": board_rows,
            "square_cm": square_cm,
            "countdown_sec": countdown,
            "calibration_duration_sec": duration,
            "sample_interval": interval,
        }
    )

    save_settings(settings)

    pair = CameraPair(
        settings["left_camera"],
        settings["right_camera"],
        settings["width"],
        settings["height"],
    )

    stamp = datetime.now().strftime("%H%M") + "K"

    left_video = (
        PROJECT_ROOT
        / "recordings"
        / "calibration"
        / "kalibrasi_kiri_{}.avi".format(stamp)
    )

    right_video = (
        PROJECT_ROOT
        / "recordings"
        / "calibration"
        / "kalibrasi_kanan_{}.avi".format(stamp)
    )

    try:
        pair.open()

        countdown_record(
            pair,
            duration,
            left_video,
            right_video,
            "Rekaman Kalibrasi Otomatis",
            countdown,
        )

    except (RuntimeError, ValueError) as error:
        print("Error:", error)
        pair.close()
        return

    pair.close()

    report = extract_calibration_frames(
        left_video,
        right_video,
        (board_cols, board_rows),
        PROJECT_ROOT / "calibration_data" / "left",
        PROJECT_ROOT / "calibration_data" / "right",
        interval,
    )

    print("\nLaporan ekstraksi:")
    print("Jumlah frame video  :", report["frame_count"])
    print("Pasangan terdeteksi :", report["detected"])
    print("Pasangan dipilih    :", report["selected"])
    print("Pasangan ditolak    :", report["rejected"])

    if report["selected"] < 8:
        print(
            "Status: TIDAK LAYAK. "
            "Minimal 8 pasangan; rekam ulang."
        )
        return

    print(
        "Status ekstraksi: pasangan cukup untuk dicoba; "
        "kualitas kalibrasi tetap harus divalidasi."
    )

    try:
        result = calibrate_stereo(
            report["left_dir"],
            report["right_dir"],
            board_cols,
            board_rows,
            square_cm,
            settings.get("expected_baseline_cm"),
        )

    except (RuntimeError, cv2.error) as error:
        print("Kalibrasi gagal:", error)
        return

    print("\nHasil kalibrasi")
    print("Kamera kiri:\n", result["camera_left"])
    print("Kamera kanan:\n", result["camera_right"])
    print("Distorsi kiri:\n", result["distortion_left"])
    print("Distorsi kanan:\n", result["distortion_right"])
    print("Rotasi:\n", result["rotation"])
    print("Translasi:\n", result["translation"])

    print(
        "Baseline: {:.3f} cm".format(
            result["baseline_cm"]
        )
    )

    print(
        "Reprojection left  : {:.4f}".format(
            result["left_error"]
        )
    )

    print(
        "Reprojection right : {:.4f}".format(
            result["right_error"]
        )
    )

    print(
        "Stereo error       : {:.4f}".format(
            result["stereo_error"]
        )
    )

    print("NPZ  :", result["npz"].resolve())
    print("YAML :", result["yaml"].resolve())

def stereo_rectification(settings):
    print("\n[3/6] Stereo Rectification")

    calibration_path = (
        PROJECT_ROOT
        / "config"
        / "stereo_calibration.npz"
    )

    try:
        calibration = load_calibration(calibration_path)

    except (FileNotFoundError, RuntimeError) as error:
        print("Error:", error)
        return

    print("1. Gunakan frame kamera live")
    print("2. Gunakan dua file video rekaman")
    choice = input("Pilihan [1]: ").strip() or "1"

    if choice == "1":
        pair = CameraPair(
            settings["left_camera"],
            settings["right_camera"],
            settings["width"],
            settings["height"],
        )

        try:
            pair.open()

            left, right = pair.read()

            if left is None or right is None:
                raise RuntimeError(
                    "Gagal membaca salah satu kamera."
                )

            save_path = (
                PROJECT_ROOT
                / "results"
                / "images"
                / "rectification_live.jpg"
            )

            show_rectification(
                left,
                right,
                calibration,
                save_path,
            )

            print(
                "Tekan sembarang tombol untuk keluar. "
                "Screenshot:",
                save_path.resolve(),
            )

            cv2.waitKey(0)

        except (RuntimeError, ValueError) as error:
            print("Error:", error)

        finally:
            pair.close()
            cv2.destroyAllWindows()

    else:
        left_video = input("Path video kiri: ").strip()
        right_video = input("Path video kanan: ").strip()

        left_capture = cv2.VideoCapture(left_video)
        right_capture = cv2.VideoCapture(right_video)

        ok_left, left = left_capture.read()
        ok_right, right = right_capture.read()

        left_capture.release()
        right_capture.release()

        if not ok_left or not ok_right:
            print("Gagal membaca salah satu video.")
            return

        save_path = (
            PROJECT_ROOT
            / "results"
            / "images"
            / "rectification_video.jpg"
        )

        show_rectification(
            left,
            right,
            calibration,
            save_path,
        )

        print(
            "Tekan sembarang tombol untuk keluar. "
            "Screenshot:",
            save_path.resolve(),
        )

        cv2.waitKey(0)
        cv2.destroyAllWindows()

def subject_object_measurement(settings):
    print("\n[4/6] Subject and Object Measurement")

    try:
        calibration = load_calibration(
            PROJECT_ROOT
            / "config"
            / "stereo_calibration.npz"
        )

    except (FileNotFoundError, RuntimeError) as error:
        print("Error:", error)
        return

    print("1. Rekam dua video sekarang")
    print("2. Gunakan dua file video yang sudah direkam")
    choice = input("Pilihan [1]: ").strip() or "1"

    if choice == "1":
        countdown = input_positive_int(
            "Countdown detik",
            settings["countdown_sec"],
        )

        duration = input_positive_float(
            "Durasi rekaman detik",
            settings["measurement_duration_sec"],
        )

        settings["countdown_sec"] = countdown
        settings["measurement_duration_sec"] = duration

        save_settings(settings)

        stamp = datetime.now().strftime("%H%M") + "U"

        left_video = (
            PROJECT_ROOT
            / "recordings"
            / "measurement"
            / "ukur_kiri_{}.avi".format(stamp)
        )

        right_video = (
            PROJECT_ROOT
            / "recordings"
            / "measurement"
            / "ukur_kanan_{}.avi".format(stamp)
        )

        pair = CameraPair(
            settings["left_camera"],
            settings["right_camera"],
            settings["width"],
            settings["height"],
        )

        try:
            pair.open()

            countdown_record(
                pair,
                duration,
                left_video,
                right_video,
                "Rekaman Subjek dan Objek",
                countdown,
            )

        except (RuntimeError, ValueError) as error:
            print("Error:", error)
            pair.close()
            return

        pair.close()

    else:
        left_video = Path(
            input("Path video kiri: ").strip()
        )

        right_video = Path(
            input("Path video kanan: ").strip()
        )

        if not left_video.is_file() or not right_video.is_file():
            print("Salah satu file video tidak ditemukan.")
            return

    output_csv = (
        PROJECT_ROOT
        / "results"
        / "csv"
        / "hasil_{}.csv".format(datetime.now().strftime("%H%M") + "U")
    )

    process_video(
        left_video,
        right_video,
        calibration,
        output_csv,
        actual_subject=None,
        actual_object=None,
        num_disparities=64,
        block_size=5,
        board_cols=settings["board_cols"],
        board_rows=settings["board_rows"],
        square_cm=settings["square_cm"],
    )

def _csv_terbaru():
    folder = PROJECT_ROOT / "results" / "csv"
    kandidat = sorted(folder.glob("hasil_*.csv"))
    return kandidat[-1] if kandidat else None

def evaluation_menu():
    print("\n[5/6] Evaluation")

    subject_actual = input_optional_float(
        "Ukuran aktual tinggi subjek (cm)"
    )

    object_actual = {
        "width": input_optional_float(
            "Ukuran aktual lebar objek (cm)"
        ),
        "height": input_optional_float(
            "Ukuran aktual tinggi objek (cm)"
        ),
    }

    measurement_csv = _csv_terbaru()

    if measurement_csv is None:
        print("Belum ada file hasil_*.csv di results/csv.")
        return

    with measurement_csv.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        rows = list(csv.DictReader(file))

    if not rows:
        print("Measurement CSV tidak berisi pengukuran.")
        return

    print(
        "Terdapat {} baris pengukuran. "
        "Gunakan baris terakhir sebagai ringkasan.".format(
            len(rows)
        )
    )

    evaluate_manual_values(
        subject_actual,
        object_actual,
        rows[-1],
    )

def measure_videos_direct(settings, path_l, path_r):
    left_video = Path(path_l)
    right_video = Path(path_r)

    if not left_video.is_file() or not right_video.is_file():
        print("Salah satu file video tidak ditemukan:")
        print("  kiri :", left_video)
        print("  kanan:", right_video)
        return

    try:
        calibration = load_calibration(
            PROJECT_ROOT
            / "config"
            / "stereo_calibration.npz"
        )
    except (FileNotFoundError, RuntimeError) as error:
        print("Error:", error)
        return

    output_csv = (
        PROJECT_ROOT
        / "results"
        / "csv"
        / "hasil_{}.csv".format(datetime.now().strftime("%H%M") + "U")
    )

    process_video(
        left_video,
        right_video,
        calibration,
        output_csv,
        actual_subject=None,
        actual_object=None,
        num_disparities=64,
        block_size=5,
        board_cols=settings["board_cols"],
        board_rows=settings["board_rows"],
        square_cm=settings["square_cm"],
    )

def main():
    settings = load_settings()


    if len(sys.argv) == 3:
        measure_videos_direct(settings, sys.argv[1], sys.argv[2])
        return

    while True:
        print_menu()

        choice = input("Pilihan: ").strip()

        if choice == "1":
            camera_setup(settings)

        elif choice == "2":
            chessboard_calibration(settings)

        elif choice == "3":
            stereo_rectification(settings)

        elif choice == "4":
            subject_object_measurement(settings)

        elif choice == "5":
            evaluation_menu()

        elif choice == "6":
            print("Program selesai.")
            break

        else:
            print("Pilihan tidak dikenal.")

if __name__ == "__main__":
    main()
