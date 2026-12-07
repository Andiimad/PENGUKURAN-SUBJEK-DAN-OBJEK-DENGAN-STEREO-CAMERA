
# Pengukuran Ukuran Nyata Orang dan Objek dengan Stereo Camera

Program Python (hanya **OpenCV + NumPy**) yang mengukur **tinggi orang** dan **ukuran objek yang dipegangnya** dalam
sentimeter dari **video** stereo, memakai kalibrasi chessboard yang dibuat sendiri.

Alur: kalibrasi kamera tunggal dan stereo, rectification, disparity (`StereoSGBM`), jarak (`Z = f·B/d`), pengukuran,
lalu evaluasi terhadap ukuran manual.

```
pip install opencv-python numpy
```

Kamera yang dipakai: dua webcam EMEET SmartCam C960 4K (dua perangkat USB terpisah, tanpa sinkronisasi perangkat keras).

## Isi repositori

| Berkas | Fungsi |
|---|---|
| `0_rekam_video.py` | Merekam video kiri\|kanan (side-by-side) |
| `1_ambil_chessboard.py` | Mengambil pasangan gambar chessboard untuk kalibrasi |
| `2_kalibrasi.py` | Kalibrasi tunggal + stereo + rectification, menulis `calib_stereo.npz` dan `kalibrasi_laporan.txt` |
| `3_cek_rectification.py` | Bukti titik yang sama berada pada baris yang sama di gambar kiri dan kanan |
| `4_ukur.py` | Mengukur orang dan objek, menulis `evaluasi.txt/.csv`, `per_frame.csv`, `anotasi.mp4`, `contoh_frame.png` |
| `5_tampilan_2kamera.py` | Pratinjau dua kamera berdampingan |
| `common.py` | Pembaca sumber video/kamera dan kalibrasi |
| `uji_sintetis.py` | Membuat data sintetis berukuran diketahui untuk menguji program tanpa kamera |

## Cara pakai

### 1. Kalibrasi
```
python 1_ambil_chessboard.py --left 0 --right 1 --width 1280 --height 720 --mjpg --pattern 9x6
python 2_kalibrasi.py --images calib_images --pattern 9x6 --square 2.5
```
- `--pattern` adalah jumlah **sudut dalam** (papan 10x7 kotak menjadi `9x6`); `--square` adalah ukuran satu kotak (cm).
- Kumpulkan minimal 20 pasangan: dekat-jauh, di pojok gambar, miring sekitar ±30°. Papan harus datar.
- Matikan autofocus dan **kunci fokus** sebelum kalibrasi. Rekam video uji dengan fokus yang sama.
- Bila kamera kiri/kanan tertukar, kalibrasi membaliknya otomatis dan mencatatnya di file hasil.

### 2. Bukti rectification
```
python 3_cek_rectification.py --source video_uji.mp4 --calib calib_stereo.npz --frame 60 --out hasil
```
Menghasilkan `rectify_sebelum_sesudah.png`, `rectify_titik_pasangan.png`, dan `rectify_statistik.txt`
(selisih baris `|y_kiri − y_kanan|` sebelum dan sesudah).

### 3. Ukur
Ukur dulu manual: tinggi badan (tanpa alas kaki), panjang/lebar/tinggi objek, dan jarak kamera ke orang.

Mode interaktif (pilih orang dan objek dengan klik di jendela, ada pratinjau langsung):
```
python 4_ukur.py --source video_uji.mp4 --calib calib_stereo.npz --gt-tinggi-orang 171
```
Mode tanpa jendela (titik benih, cocok untuk mengulang):
```
python 4_ukur.py --source video_uji.mp4 --calib calib_stereo.npz --no-show \
  --seed-orang 700,300 --seed-objek 688,228 --start 1 --end 9 --step 3 --gt-tinggi-orang 171
```
Program mencetak argumen `--seed-*` yang setara setelah pemilihan interaktif.

#### Opsi utama
| Opsi | Keterangan |
|---|---|
| `--roi-orang/--roi-objek x,y,w,h` | Kotak pencarian (mode klasik) |
| `--seed-orang/--seed-objek u,v` | Titik benih pada badan/benda yang dimaksud |
| `--excl-objek u,v,r` | Lingkaran yang dikecualikan dari objek (mis. jari) |
| `--track` | Kotak dan titik benih mengikuti hasil tiap frame |
| `--zmin/--zmax` | Rentang jarak (cm), bawaan 80–600 |
| `--axes pca` | Objek miring (sumbu utama, bukan searah gravitasi) |
| `--no-floor` | Lantai tidak terlihat/tidak terdeteksi |
| `--scale 0.5` | Disparity lebih cepat (resolusi setengah) |
| `--start/--end/--step` | Rentang detik dan lompatan frame |
| `--gt-*` | Ukuran manual untuk tabel evaluasi |

#### Untuk video nyata yang kalibrasinya tidak persis cocok
| Opsi | Keterangan |
|---|---|
| (otomatis) | Urutan kiri/kanan diuji terhadap kalibrasi dan ditukar bila terbalik (`--no-auto-swap` untuk mematikan) |
| (otomatis) | Sisa selisih baris (skala vertikal, rotasi, geser) diukur dari video dan dikoreksi hanya ke arah vertikal (`--no-koreksi` untuk mematikan). Hasil dicetak dan disimpan di `penyelaras.txt` |
| `--alpha 1` | Rectification ulang dengan bidang pandang penuh agar kepala/kaki tidak terpotong |
| `--isi-objek` | Mengisi siluet benda polos tanpa tekstur (kotak putih) lewat cangkang cembung dan bidang kedalaman |
| `--siluet-objek` | Ukuran benda dari siluet gambar × jarak, untuk benda kecil dan jauh (kasar) |

Penyelaras dilewati untuk kamera langsung; untuk itu rekam dulu lalu jalankan pada file video.

## Cara kerja pengukuran
1. Rectification dengan hasil kalibrasi, lalu koreksi sisa baris (bila perlu).
2. Disparity `StereoSGBM` menjadi titik 3D `(X, Y, Z)` dalam cm.
3. Orang dan objek dipilih lewat titik benih: piksel dengan kedalaman dalam toleransi, terhubung ke titik benih.
   Filter luas siluet menolak frame yang menyimpang jauh dari acuan.
4. Tinggi orang: jarak titik puncak kepala ke bidang lantai (RANSAC), atau ke ujung kaki bila lantai tidak terdeteksi.
5. Objek: tinggi searah gravitasi, panjang/lebar dari persegi terkecil pada bidang horizontal (atau sumbu PCA).
6. Median seluruh frame dibandingkan dengan ukuran manual.

## Hasil

### Data sintetis (ukuran diketahui persis)
Membuktikan alur program benar, bukan akurasi kamera.

| Besaran | Program | Sebenarnya |
|---|---|---|
| Tinggi orang | 170,3 cm | 170 cm |
| Objek panjang | 20,0 cm | 20 cm |
| Objek tinggi | 29,2 cm | 30 cm |

### Video nyata (dua webcam C960, 1280x720)
Ukuran manual: tinggi badan 171 cm; benda 9,5 × 6 × 7 cm.

| Besaran | Program | Manual | Selisih |
|---|---|---|---|
| Tinggi badan (detik 1–9, 68 frame) | 169,3 ± 2,0 cm | 171 cm | −1,0% |
| Benda, sisi 1 (close-up, detik 18,2–18,9) | 9,5 ± 0,7 cm | 9,5 cm | −0,2% |
| Benda, sisi 2 (close-up) | 6,9 ± 0,5 cm | 7 cm | −1,1% |
| Benda, sisi 3 (tebal) | tidak terukur | 6 cm | – |

### Hasil Video



https://github.com/user-attachments/assets/0dcb3990-dbce-4590-9b54-94b644cbe67b



https://github.com/user-attachments/assets/cbacd21f-da4d-4920-bd7f-c57e2346a244
