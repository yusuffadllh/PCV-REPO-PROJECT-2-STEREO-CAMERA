from pathlib import Path

import csv

from utils import PROJECT_ROOT

def evaluate_manual_values(subject_actual, object_actual, measurement_row):
    output = PROJECT_ROOT / "results" / "csv" / "evaluation.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    checks = [
        ("Tinggi subjek", subject_actual, measurement_row.get("subject_height_cm")),
        ("Lebar objek", object_actual.get("width"), measurement_row.get("object_width_cm")),
        ("Tinggi objek", object_actual.get("height"), measurement_row.get("object_height_cm")),
    ]

    rows = []
    for name, actual, measured_text in checks:
        actual_value = float(actual) if actual is not None else None
        try:
            measured_value = (
                float(measured_text)
                if measured_text not in (None, "")
                else None
            )
        except (TypeError, ValueError):
            measured_value = None

        absolute = None
        percentage = None
        if (
            actual_value is not None
            and measured_value is not None
            and actual_value != 0
        ):
            absolute = abs(measured_value - actual_value)
            percentage = absolute / abs(actual_value) * 100.0

        rows.append({
            "measurement": name,
            "actual_cm": "" if actual_value is None else "{:.2f}".format(actual_value),
            "measured_cm": "" if measured_value is None else "{:.2f}".format(measured_value),
            "absolute_error_cm": "" if absolute is None else "{:.2f}".format(absolute),
            "percentage_error": "" if percentage is None else "{:.2f}".format(percentage),
        })

    headers = [
        "measurement",
        "actual_cm",
        "measured_cm",
        "absolute_error_cm",
        "percentage_error",
    ]

    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    print("\nTabel evaluasi:")
    print("{:<20} {:>12} {:>12} {:>12} {:>12}".format(
        "Pengukuran", "Aktual cm", "Hasil cm", "Error cm", "Error %"
    ))
    for row in rows:
        print("{:<20} {:>12} {:>12} {:>12} {:>12}".format(
            row["measurement"],
            row["actual_cm"] or "-",
            row["measured_cm"] or "-",
            row["absolute_error_cm"] or "-",
            row["percentage_error"] or "-",
        ))

    print("Evaluasi tersimpan: {}".format(output.resolve()))
    return rows
