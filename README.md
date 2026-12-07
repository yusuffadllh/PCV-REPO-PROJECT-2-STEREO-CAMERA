# PCV StereoCam

Pengukuran stereo: objek (lebar + tinggi), orang (tinggi badan saja).

## Struktur
- `main.py` aplikasi utama
- `measurement.py`  disparity SGBM + pengukuran
- `calibration_loader.py`  muat kalibrasi 
- `camera.py`  2 kamera USB
- `stereo_calibration.yaml`  kalibrasi aktif

## Jalankan
```bash
python3 main.py
```

Kontrol: klik-drag = ukur objek | `p` = deteksi orang | `r` = reset | `s` = simpan CSV | `q` = keluar.
