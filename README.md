# Pengukuran Ukuran Nyata Orang & Objek dengan Stereo Camera (OpenCV + NumPy)

Program mengukur **tinggi orang** dan **panjang / lebar / tinggi objek yang dipegang** (cm) dari
**video** stereo, memakai kalibrasi chessboard yang Anda lakukan sendiri. Hanya `opencv-python` dan `numpy`.

```
pip install opencv-python numpy
```

## Kamera yang dipakai: dua unit EMEET SmartCam C960 4K
C960 4K adalah webcam **satu lensa** (sensor Sony, sudut pandang 73 derajat diagonal, UVC, MJPEG/YUY2, 4K s.d. 720p
pada 30 fps, autofocus PDAF; halaman produk menyebut jangkauan 20-300 cm). Rig stereo di lab berarti **dua perangkat
USB terpisah**, jadi pakai `--left` dan `--right` (bukan `--source`), dan `--width/--height` berlaku untuk SATU kamera:
```
python 5_tampilan_2kamera.py --left 0 --right 1 --width 1280 --height 720 --mjpg
python 1_ambil_chessboard.py --left 0 --right 1 --width 1280 --height 720 --mjpg --pattern 9x6
python 0_rekam_video.py      --left 0 --right 1 --width 1280 --height 720 --mjpg --out video_uji.mp4
```
(Contoh `--source 0 --width 2560` di bagian bawah untuk kamera stereo satu perangkat; untuk rig ini ganti dengan perintah di atas.
Skrip 2, 3, 4 membaca file video/gambar hasil rekaman sehingga tidak perlu `--left/--right`.)

- **Mana kiri, mana kanan?** Nomor perangkat (0/1) tidak menjamin urutan. Lihat di `5_tampilan_2kamera.py` (tombol `X` menukar).
  Bila kalibrasi melaporkan kamera tertukar (T_x > 0): ambil ulang dengan `--swap`, atau jalankan `2_kalibrasi.py --swap`
  dan beri `--swap` pada skrip 3/4/5.
- **Resolusi sama persis di kedua kamera.** Program mencetak resolusi aktual, memberi PERINGATAN bila kamera tidak menerima
  mode yang diminta, dan menolak bila kiri/kanan berbeda. Pakai 1280x720 (aman) atau 1920x1080 (lebih teliti, bila USB kuat).
  Hindari 4K: dua aliran 4K membebani USB dan disparity menjadi sangat lambat (kalau terpaksa, pakai `--scale 0.5` di `4_ukur.py`).
  Setiap kali resolusi/mode diubah, kalibrasi harus diulang. Perkiraan kasar fokus: ~990 px (720p) dan ~1490 px (1080p);
  hasil kalibrasi yang jauh berbeda (> ~15%) patut dicurigai (mode terpotong/zoom digital).
- **Autofocus harus mati dan fokusnya sama di kedua kamera.** Program mencoba mematikannya, tetapi efeknya bergantung pada
  OS/driver; bila gambar masih "berburu fokus", matikan lewat pengaturan kamera di OS Anda. Fokus tidak boleh berubah
  setelah kalibrasi. Karena fokus tetap, gunakan chessboard besar (mis. A3) dan letakkan pada jarak yang mirip dengan
  jarak pengukuran (1-2,5 m), bukan hanya dekat.
- **Tidak ada sinkronisasi perangkat keras.** Program menangkap kedua frame hampir bersamaan (selisih bisa sampai ~1 frame,
  ~33 ms), jadi saat mengambil chessboard tahan papan DIAM sebelum menekan SPASI (jangan pakai `--auto` pada kamera
  langsung), dan saat merekam video uji berdiri serta memegang objek diam.
- **Eksposur/white balance otomatis** yang berbeda antara dua kamera menurunkan kualitas pencocokan. Pakai cahaya merata
  dan, bila bisa, kunci eksposur/white balance kedua kamera ke nilai yang sama.
- **Pemasangan kaku.** Pasang kedua kamera pada satu batang/penggaris, sejajar dan setinggi sama. Kepala C960 bisa diputar
  360 derajat dan dudukannya bisa diubah sudutnya: kunci/lakban setelah kalibrasi. Jika kamera bergeser sedikit pun,
  kalibrasi tidak berlaku lagi. Jarak antar kamera (baseline) dihitung otomatis oleh kalibrasi; baseline lebih besar
  = kedalaman lebih akurat (untuk subjek 2-3 m, sekitar 10-15 cm masuk akal) asalkan kedua kamera masih melihat objek yang sama.
- Pasang kedua kamera ke port USB yang berbeda (idealnya bukan satu hub yang sama) agar bandwidth cukup.

## Urutan kerja

| Langkah | Skrip | Keluaran |
|---|---|---|
| 0 | `0_rekam_video.py` | `video_uji.mp4` (kiri\|kanan side-by-side) |
| 1 | `1_ambil_chessboard.py` | folder `calib_images/` (left_XXX.png, right_XXX.png) |
| 2 | `2_kalibrasi.py` | `calib_stereo.npz`, `kalibrasi_laporan.txt` |
| 3 | `3_cek_rectification.py` | bukti rectification di `hasil/` |
| 4 | `4_ukur.py` | `evaluasi.txt/.csv`, `per_frame.csv`, `anotasi.mp4`, `contoh_frame.png` |
| (alat bantu) | `5_tampilan_2kamera.py` | jendela pratinjau kamera kiri dan kanan berdampingan |

### 1. Ambil gambar chessboard (kalibrasi)
```
python 1_ambil_chessboard.py --source 0 --width 2560 --height 720 --mjpg --pattern 9x6
```
- `--pattern` = jumlah **sudut dalam** (papan 10x7 kotak -> `9x6`).
- Kamera UVC stereo biasanya satu perangkat dengan frame kiri|kanan (2 x 1280x720 = 2560x720). Jika kiri dan kanan
  dua perangkat terpisah, pakai `--left 0 --right 1`. Jika video tersimpan kiri/kanan terbalik, tambahkan `--swap`.
- Kumpulkan **>= 20 pasangan**: dekat-jauh, pojok-pojok gambar, miring +-30 derajat. Papan harus utuh di kiri DAN kanan.
- **Jangan ubah fokus, zoom, atau resolusi** sesudah kalibrasi. Rekam video uji dengan pengaturan yang sama persis.
- Papan harus **datar** (tempel di papan keras) dan **ukur satu kotak dengan penggaris**.

### 2. Kalibrasi
```
python 2_kalibrasi.py --images calib_images --pattern 9x6 --square 2.5
```
`--square` = ukuran satu kotak (cm). Skrip melakukan kalibrasi kamera kiri, kanan, lalu stereo (R, T), rectification
(`stereoRectify`), dan melaporkan: RMS reproyeksi, baseline, cakupan gambar (sel kosong = tambah foto di area itu),
selisih baris pasca-rectification, serta **validasi skala** (ukuran kotak hasil triangulasi vs penggaris).
Baik bila RMS < ~0,5 px dan galat skala < ~2%.

### 3. Bukti rectification
```
python 3_cek_rectification.py --source video_uji.mp4 --frame 60 --out hasil
```
- `rectify_sebelum_sesudah.png`: garis horizontal hijau pada gambar sebelum dan sesudah.
- `rectify_titik_pasangan.png`: titik yang sama di kiri/kanan dihubungkan garis; harus **horizontal**.
- `rectify_statistik.txt`: selisih baris |y_kiri - y_kanan| sebelum vs sesudah (angka bukti untuk laporan).

### 4. Ukur dan evaluasi
Ukur dulu secara manual: tinggi badan (tanpa alas kaki, dekat dinding), panjang/lebar/tinggi objek (penggaris),
dan jarak kamera ke orang/objek (meteran, **tegak lurus bidang kamera**, bukan miring).
```
python 4_ukur.py --source video_uji.mp4 --calib calib_stereo.npz --track --skin-filter ^
  --gt-tinggi-orang 172 --gt-jarak-orang 250 --gt-obj-panjang 20 --gt-obj-lebar 8 --gt-obj-tinggi 12 --gt-jarak-objek 200
```
Di frame pertama, gambar kotak **orang** (kepala sampai kaki) lalu kotak **objek**, tekan ENTER. Kotak objek harus
melingkupi **seluruh** objek; bila siluet menyentuh tepi kotak, program memberi PERINGATAN (ukuran akan terpotong).
Salin nilai `--roi-orang/--roi-objek` yang dicetak agar run berikutnya tanpa jendela (`--no-show`).

Cara kerja: rectification -> disparity `StereoSGBM` -> `Z = f*B/d` (dan X, Y) -> segmentasi berbasis kedalaman ->
tinggi orang = jarak titik puncak kepala ke **bidang lantai** (RANSAC) -> objek: tinggi searah gravitasi dan
panjang/lebar dari persegi terkecil pada bidang horizontal -> **median** seluruh frame dibandingkan dengan nilai manual.

Opsi berguna: `--zmin/--zmax` (rentang jarak), `--objek-tol` (ketebalan objek yang diterima, +-cm),
`--scale 0.5` (4x lebih cepat), `--axes pca` (objek miring), `--no-floor` (lantai tak terlihat), `--step N`.

## Tampilan 2 kamera (pratinjau kiri dan kanan)
Dipakai sebelum kalibrasi/merekam untuk memastikan kedua kamera hidup, tidak tertukar, fokusnya sama, dan posisinya benar.
```
python 5_tampilan_2kamera.py --source 0 --width 2560 --height 720 --mjpg
python 5_tampilan_2kamera.py --source video_uji.mp4 --calib calib_stereo.npz
```
Tombol: `R` asli/rectified (butuh `--calib`), `G` garis horizontal bantu (setelah rectification, titik yang sama harus
menyentuh garis yang sama di kiri dan kanan), `D` peta disparity pratinjau, `X` tukar kiri/kanan,
`S` simpan pasangan gambar asli ke folder `snapshot/` (`--out` untuk mengganti), `SPASI` jeda, `Q`/`ESC` keluar.
Tanpa jendela: tambahkan `--demo hasil/tampilan.png` (opsi `--rect --grid --disp` menentukan isinya).
Peta disparity di sini hanya pratinjau cepat (setengah resolusi); pengukuran sebenarnya tetap di `4_ukur.py`.

## Hasil uji pada data SINTETIS (bukan kamera nyata)
Kamera lab tidak dapat diakses saat pengembangan, jadi alur lengkap diuji pada adegan sintetis dengan ukuran
diketahui persis (lensa berdistorsi, kamera kanan terotasi). Angka ini membuktikan **program benar**, bukan
akurasi kamera Anda; evaluasi sebenarnya adalah dari video Anda sendiri.

| Besaran | Program | Sebenarnya | Galat |
|---|---|---|---|
| Baseline hasil kalibrasi | 5,997 cm | 6,0 cm | -0,05% |
| Skala kotak chessboard | 2,502 cm | 2,500 cm | +0,07% |
| Selisih baris titik sama (rata-rata) | 3,01 -> 0,43 px | -> 0 | pasangan <= 1 px: 23% -> 99% |
| Tinggi orang | 170,2 cm | 170,0 cm | +0,1% |
| Jarak orang (Z) | 295,8 cm | 300 cm | -1,4% |
| Objek: panjang | 20,0 cm | 20,0 cm | +0,1% |
| Objek: tinggi | 29,2 cm | 30,0 cm | -2,7% |
| Jarak objek (Z) | 242,7 cm | 240 cm | +1,1% |

## Batasan yang perlu dicantumkan di laporan
- **Ukuran searah kedalaman paling lemah.** Galat kedalaman tumbuh dengan kuadrat jarak. Pada uji sintetis,
  pelat tipis (tebal ~0) pada 2,4 m terbaca 8-15 cm di sumbu kedalaman (tidak stabil antar-frame), sedangkan
  panjang/tinggi stabil (+-0,3 cm). Dekatkan objek (~1-1,5 m) agar ukuran kedalaman lebih akurat. Kamera hanya
  melihat sisi depan objek, jadi "sejauh yang terlihat kamera" memang bukan dimensi penuh.
- Orang harus **utuh** di gambar (kepala dan kaki) dan lantai sebagian terlihat; bila tidak, tinggi ditandai `n/a`/terpotong.
- Dinding/pakaian polos tanpa tekstur menyulitkan disparity; gunakan pencahayaan merata dan latar bertekstur.
- Hindari blur gerak: berdiri relatif diam, objek dipegang stabil.
- `--objek-tol` (default +-10 cm) membatasi ketebalan objek yang terukur; naikkan untuk objek tebal.

## Berkas
`common.py` (fungsi bersama), `5_tampilan_2kamera.py`, `uji_sintetis.py` (generator data uji + perintah uji), `contoh_hasil_sintetis/` (keluaran uji).
