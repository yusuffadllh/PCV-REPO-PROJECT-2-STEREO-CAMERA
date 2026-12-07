
from pathlib import Path
import json
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent

def ensure_layout():
    folders = [
        "calibration_data/left",
        "calibration_data/right",
        "recordings/calibration",
        "recordings/measurement",
        "results/csv",
        "results/images",
        "config",
    ]

    for folder in folders:
        (PROJECT_ROOT / folder).mkdir(parents=True, exist_ok=True)

def settings_path():
    return PROJECT_ROOT / "config" / "settings.json"

def load_settings():
    path = settings_path()

    defaults = {
        "left_camera": 0,
        "right_camera": 1,
        "width": 640,
        "height": 480,
        "board_cols": 9,
        "board_rows": 6,
        "square_cm": 2.5,
        "countdown_sec": 10,
        "calibration_duration_sec": 60,
        "sample_interval": 15,
        "measurement_duration_sec": 30,
    }

    if not path.exists():
        return defaults

    with path.open("r", encoding="utf-8") as file:
        saved = json.load(file)

    defaults.update(saved)
    return defaults

def save_settings(settings):
    ensure_layout()

    with settings_path().open("w", encoding="utf-8") as file:
        json.dump(settings, file, indent=2)

def input_nonnegative_int(prompt, default):
    value = input("{} [{}]: ".format(prompt, default)).strip()

    if not value:
        return default

    try:
        number = int(value)

        if number >= 0:
            return number

    except ValueError:
        pass

    print("Input harus berupa bilangan bulat minimal 0.")
    return input_nonnegative_int(prompt, default)

def input_positive_int(prompt, default):
    value = input("{} [{}]: ".format(prompt, default)).strip()

    if not value:
        return default

    try:
        number = int(value)

        if number > 0:
            return number

    except ValueError:
        pass

    print("Input harus berupa bilangan bulat lebih dari 0.")
    return input_positive_int(prompt, default)

def input_positive_float(prompt, default):
    value = input("{} [{}]: ".format(prompt, default)).strip()

    if not value:
        return float(default)

    try:
        number = float(value)

        if number > 0:
            return number

    except ValueError:
        pass

    print("Input harus berupa bilangan desimal lebih dari 0.")
    return input_positive_float(prompt, default)

def input_optional_float(prompt):
    value = input("{} (kosongkan jika belum tersedia): ".format(prompt)).strip()

    if not value:
        return None

    try:
        number = float(value)

        if number > 0:
            return number

    except ValueError:
        pass

    print("Input dilewati karena bukan nilai positif.")
    return None

def put_status(image, lines, origin=(12, 28), color=(0, 255, 255)):
    x, y = origin

    for index, line in enumerate(lines):
        cv2.putText(
            image,
            line,
            (x, y + index * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )
