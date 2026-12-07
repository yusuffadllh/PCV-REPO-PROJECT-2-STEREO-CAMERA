# PCV - REPO PROJECT 2 - STEREO CAMERA

Proyek pengukuran dimensi menggunakan kamera stereo. Sistem memperkirakan jarak kamera ke objek beserta dimensi objek dalam centimeter dari pasangan citra kiri-kanan. Objek yang diukur berupa benda (lebar dan tinggi) atau orang (tinggi badan saja).

## Metode

1. Kalibrasi stereo. Dua kamera dikalibrasi menggunakan papan catur untuk mendapatkan matriks intrinsik, koefisien distorsi, serta posisi relatif kedua kamera (baseline 10.36 cm). Hasil kalibrasi disimpan pada `stereo_calibration.yaml`.
2. Rektifikasi. Kedua citra diluruskan agar titik yang sama pada objek berada pada baris yang sama di citra kiri dan kanan. Garis horizontal pada tampilan program menunjukkan kecocokan epipolar ini.
3. Disparity. Peta disparitas dihitung dengan SGBM. Jarak dihitung dari rumus $Z = \frac{f \cdot B}{d}$ dengan $f$ panjang fokus dalam piksel, $B$ baseline, dan $d$ disparitas.
4. Pengukuran dimensi. Lebar dan tinggi objek dihitung dari jumlah piksel pada bounding box dikali rasio $Z / f$. Tinggi orang dihitung dari deteksi HOG lalu dikonversi ke dimensi nyata melalui titik 3D.

## Struktur

- `main.py` aplikasi utama, mode kamera langsung atau video
- `measurement.py` perhitungan disparity, rektifikasi, dan pengukuran
- `calibration.py` kalibrasi papan catur
- `calibration_loader.py` pemilihan file kalibrasi terbaik secara otomatis
- `camera.py` pengambilan gambar dari dua kamera USB
- `stereo_calibration.yaml` hasil kalibrasi yang digunakan
- `calibration.npz` hasil kalibrasi alternatif
- `video/record.mp4` rekaman pengujian yang dipakai sebagai input

## Cara Menjalankan

Dengan video rekaman:

```bash
python3 main.py video/record.mp4
```

Dengan dua kamera USB:

```bash
python3 main.py
```

Kontrol:
- klik dan tarik pada citra kiri untuk mengukur objek
- `p` untuk menyalakan atau mematikan deteksi orang
- `r` untuk menghapus hasil pengukuran
- `s` untuk menyimpan hasil ke CSV
- `q` untuk keluar

## Input Video

Video pada folder `video` berisi tampilan perekaman kedua kamera sekaligus. Program memotong panel kiri dan panel kanan dari video tersebut lalu memprosesnya sebagai pasangan stereo. Cara ini dipakai karena perekaman dilakukan dari satu layar yang menampilkan kedua kamera.

## Demo

Rekaman pengujian tersimpan pada folder `video` dan bisa diputar langsung:

[video/record.mp4](video/record.mp4)

## Hasil

Pengukuran yang tersimpan melalui tombol `s` menghasilkan file CSV pada folder `results` berisi waktu, jenis pengukuran, jarak dalam meter, lebar dan tinggi dalam centimeter. Nilai hasil dibandingkan dengan pengukuran manual menggunakan mistar untuk menilai akurasi.

