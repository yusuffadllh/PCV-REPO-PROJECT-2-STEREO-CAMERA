# PCV - REPO PROJECT 2 - STEREO CAMERA

Proyek pengukuran dimensi menggunakan kamera stereo. Sistem memperkirakan jarak kamera ke objek beserta dimensi objek dalam centimeter dari pasangan citra kiri-kanan. Objek yang diukur berupa orang (tinggi badan) dan benda/papan (lebar dan tinggi).

## Metode

1. Kalibrasi stereo. Dua kamera dikalibrasi menggunakan papan catur untuk mendapatkan matriks intrinsik, koefisien distorsi, serta posisi relatif kedua kamera (baseline ~10.4 cm). Hasil kalibrasi disimpan pada `config/stereo_calibration.npz`.
2. Rektifikasi. Kedua citra diluruskan agar titik yang sama pada objek berada pada baris yang sama di citra kiri dan kanan. Garis epipolar ditampilkan untuk memastikan kecocokan horizontal.
3. Disparity. Peta disparitas dihitung dengan SGBM. Jarak dihitung dari rumus $Z = \frac{f \cdot B}{d}$ dengan $f$ panjang fokus dalam piksel, $B$ baseline, dan $d$ disparitas.
4. Pengukuran dimensi. Tinggi orang dihitung dari rentang piksel pada klaster kedalaman terdominan dikali rasio $Z / f$, ditambah koreksi untuk bagian tubuh yang terpotong di frame. Lebar dan tinggi benda dihitung dari rentang piksel pada ROI dikali rasio yang sama.

## Struktur

- `main.py` aplikasi utama, menu kalibrasi / rektifikasi / pengukuran / evaluasi
- `measurement.py` pemilihan frame, ROI, dan pengukuran orang serta benda
- `calibration.py` kalibrasi papan catur stereo
- `calibration_loader.py` pemilihan file kalibrasi terbaik secara otomatis
- `rectification.py` rektifikasi pasangan citra dan garis epipolar
- `disparity.py` perhitungan peta disparitas dan rekonstruksi 3D
- `camera.py` pengambilan gambar dari dua kamera USB
- `camera_manager.py` perekaman video stereo dari dua kamera
- `utils.py` konfigurasi dan helper input
- `evaluation.py` perbandingan hasil ukur dengan nilai manual
- `calibration_capture/` hasil ekstraksi frame kalibrasi
- `results/test_kiri.mp4`, `results/test_kanan.mp4` rekaman pengujian yang dipakai sebagai input

## Cara Menjalankan

Dengan video rekaman stereo:

```bash
python3 main.py results/test_kiri.mp4 results/test_kanan.mp4
```

Dengan dua kamera USB: jalankan `python3 main.py`, pilih menu 4 (Subject and Object Measurement), lalu rekam langsung.

Kontrol saat memilih frame:
- slider atau tombol panah untuk geser frame
- `ENTER` / `SPASI` untuk memakai frame
- `ESC` untuk batal

Kontrol saat memilih ROI:
- klik dan tarik kotak pada objek
- `ENTER` / `SPASI` untuk konfirmasi
- `C` / `ESC` untuk melewati pemilihan benda (opsional)

## Hasil

Pengukuran menghasilkan file CSV pada folder `results/csv` berisi tinggi orang, koreksi bagian terpotong, lebar dan tinggi benda, serta jarak kamera. Nilai hasil dibandingkan dengan pengukuran manual menggunakan mistar melalui menu Evaluation untuk menilai akurasi.

<img width="572" height="301" alt="image" src="https://github.com/user-attachments/assets/6cc740cd-b0ea-40e9-9ba3-e3b40c268016" />


https://github.com/user-attachments/assets/f1523c27-03a8-4bb0-bbf2-be950adcaceb


Pada pengujian, tinggi orang pada pasangan video frame memberikan hasil sekitar 167 cm pada jarak sekitar 260 cm.
