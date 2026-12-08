# StokPintar versi FreshRetailNet-50K (produk segar, data nyata)

Versi ini memindahkan seluruh proyek dari dataset FMCG sintetis ke **FreshRetailNet-50K** (Wang dkk., 2025,
arXiv:2505.16319): 50.000 deret penjualan harian produk segar dari 898 toko di 18 kota, dengan anotasi stok habis per jam.
Bingkainya: **paper FreshRetailNet = penelitian sebelumnya**, dan model kami adalah **optimasinya** pada data, pembagian
waktu, dan fungsi evaluasi yang sama persis.

## Hasil utama (minggu uji 26 Jun – 2 Jul 2024, metrik resmi paper)

| Model | WAPE | Low sale | High sale | WPE (bias) |
|---|---|---|---|---|
| **Ensemble 0,8 LightGBM + 0,2 CatBoost (kami)** | **27,55%** | **34,81%** | **22,32%** | −5,93% |
| Paper terbaik: TFT + TimesNet (de-censoring) | 29,02% | 37,33% | 23,03% | +2,60% |
| Paper: DLinear / TFT (penjualan mentah) | 31,56% / 31,75% | 39,78% / 37,04% | 25,68% / 27,95% | −4,9% / −7,4% |
| SSA kode resmi paper (kami jalankan ulang, identik dengan Tabel 3) | 31,97% | 38,33% | 27,40% | −10,50% |

- Bobot ensemble dipilih di minggu **validasi** 19–25 Jun (WAPE validasi 28,65%), minggu uji hanya dipakai sekali.
- Model kami lebih baik 1,47 poin WAPE dari hasil terbaik paper, tetapi masih meramal terlalu rendah (WPE −5,9%).
- Akurasi (100 − WAPE): 72,45% harian per toko-produk (metrik resmi), 83,31% total 7 hari per toko-produk,
  89,69% harian per toko, 93,13% total 7 hari per toko. Detail dan pembanding di `PERUBAHAN.md`.
- Simulasi pesanan harian (margin 30%): Model ML + safety stock 95% lebih murah 15,1% dari rata-rata 28 hari + safety stock
  95% (IK 95%: 14,5–15,6%); dengan kebijakan newsvendor 23,3% lebih murah dari pembanding newsvendor yang sama.

Semua angka di atas dibuat oleh `pipeline_model/` dan tersimpan di `hasil_model/` (lihat juga menu **Model ML** di aplikasi).

## Isi folder

| Bagian | Isi |
|---|---|
| `pipeline_model/konfig.py` | konstanta bersama: tanggal asal uji (25 Jun) dan validasi (18 Jun), horizon 7, kolom yang dilarang jadi fitur, angka Tabel 3 paper |
| `pipeline_model/bersihkan_data.py` | cek kolom, duplikat, nilai negatif/kosong, panel lengkap; data per jam diringkas jadi `jam_stockout_sore`; `--contoh N` membuat data contoh |
| `pipeline_model/buat_fitur.py` | fitur *direct multi-horizon*: model hari ke-h hanya memakai penjualan berumur ≥ h hari |
| `pipeline_model/latih_model.py` | minggu validasi (pilih bobot ensemble) lalu minggu uji; XGBoost, LightGBM, CatBoost per horizon, Seasonal Naive, rata-rata 28 hari, SSA resmi paper, dan XGBoost satu model (cara lama) |
| `pipeline_model/akurasi_agregat.py` | akurasi (100 − WAPE) di level keputusan stok: total 7 hari per toko-produk, harian per toko, total 7 hari per toko |
| `pipeline_model/shap_analisis.py` | SHAP untuk model XGBoost hari ke-1 |
| `pipeline_model/optimasi_stok.py` | simulasi pesanan harian produk segar (safety stock 95% dan *newsvendor*), sensitivitas margin, bootstrap |
| `pipeline_model/jalankan_semua.py` | menjalankan semuanya lalu menyalin hasil ke `hasil_model/` |
| `tests/test_gates.py` | 19 test: anti-bocoran data, metrik resmi, hasil, aplikasi |
| `data_contoh/frn_contoh.parquet` | 2.000 seri acak (seed 42) dari FreshRetailNet, untuk mencoba pipeline dengan cepat |
| `arsip_versi_fmcg/` | pipeline, test, dan hasil versi FMCG sintetis sebelumnya (tidak dipakai lagi) |
| `arsip_versi_lama/` | versi Online Retail II (tidak dipakai lagi) |

## Cara menjalankan

1. Siapkan lingkungan (sekali saja, Python 3.12):
   ```
   python -m venv venv
   venv\Scripts\activate            (Mac/Linux: source venv/bin/activate)
   pip install -r requirements-train.txt
   ```
2. (Opsional) Jalankan ulang pipeline model.
   - Cepat, data contoh 2.000 seri (±10 menit): `cd pipeline_model` lalu `python jalankan_semua.py ../data_contoh/frn_contoh.parquet`
     (angkanya berbeda dari data penuh karena hanya 4% seri; dipakai untuk mencoba saja).
   - Data penuh, angka resmi: unduh `train.parquet` dan `eval.parquet` dari
     https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K lalu
     `python jalankan_semua.py path\train.parquet path\eval.parquet` (±2,5 jam dengan 4 core dan RAM 16 GB;
     tambah `--tanpa-catboost` supaya jauh lebih cepat).
3. Jalankan test: `python -m unittest tests.test_gates -v` (dari folder ini).
4. Jalankan aplikasi: Windows klik dua kali `jalankan.bat`, atau `python app.py` lalu buka http://127.0.0.1:5000.
   Tidak perlu login atau password. Buka menu Input Data → upload CSV kamu sendiri (format `tanggal,produk,jumlah,harga`; contoh: `static/contoh_format.csv`). Hasil model offline ada di menu **Model ML**.

## Catatan jujur

- `sale_amount` di FreshRetailNet sudah dinormalisasi oleh penyedia data (bukan unit asli) dan harga tidak tersedia,
  jadi biaya di simulasi stok bersifat **relatif** (per 1 unit harga jual).
- 44% hari memiliki stockout. Penjualan di hari itu tersensor, jadi tidak dipakai sebagai target latih dan tidak dinilai
  (sama dengan aturan evaluasi paper).
- Halaman **Prediksi & Stok** dan **Alert** memakai model web v2 (akurasi diuji dengan ramal 1 hari ke depan; hasil rolling di menu Model ML dan `uji_rolling/`): model global LightGBM yang dilatih ulang dari data
  semua produk di database aplikasi (cukup tanggal, produk, jumlah). Di M5 (30.490 deret) WRMSSE-nya 0,648, lebih baik
  dari semua benchmark resmi M5 dan dari model web lama (0,946); rincian di `uji_m5/HASIL_M5_model_web_v2.md`.
  Model terbaik untuk FreshRetailNet (ensemble per horizon dengan fitur promo/stockout) tetap dijalankan *offline* di
  `pipeline_model` dan hasilnya ditampilkan di menu **Model ML**.
- **Aplikasi tidak menyimpan data pengguna.** Tidak ada tombol data contoh dan tidak ada data bawaan: aplikasi mulai kosong,
  data hanya masuk lewat input manual atau upload CSV. Setiap pengunjung punya ruang kerja sementara sendiri (database SQLite di
  folder sementara sistem, di luar folder aplikasi, tidak bisa dilihat sesi lain). Data dihapus saat: tombol **Hapus semua data**
  (di Input Data; menghapus penjualan, stok, alert, dan cache model), tombol **Akhiri sesi & hapus data** (navbar), tab ditutup
  (jeda 40 detik, batal kalau halaman dimuat ulang), atau sesi menganggur 10 menit. Sisa sesi lama dibersihkan lagi saat server menyala.
  File CSV yang di-upload hanya dibaca di memori, tidak disimpan ke disk. Cache model per sesi, tidak ada cache global.
  Konsekuensinya: server harus 1 proses (`--workers 1`, sudah di `render.yaml`) dan tidak ada pengecekan alert berkala di latar
  belakang (alert dicek per sesi saat ada data/stok baru atau saat tombol *Cek Sekarang* ditekan). Tetap ada token CSRF dan batas upload 5 MB.
- Halaman **Model ML** adalah hasil percobaan offline di FreshRetailNet-50K (file statis di `hasil_model/`), tidak berubah mengikuti CSV
  yang di-upload. Yang mengikuti CSV: halaman Prediksi & Stok, Tren, dan Alert (model dilatih ulang dari CSV milik sesi itu).

## Validasi internal tambahan dari `frn_semua.csv`

Selain benchmark resmi 26 Juni–2 Juli 2024, proyek kini menyertakan validasi internal dari file CSV 90 hari yang berisi 50.000 seri. Model dilatih sampai 7 Juni 2024 pada sampel tetap 2.000 seri, lalu diuji rolling satu hari ke depan pada semua seri selama 8–25 Juni 2024. Hasilnya ditampilkan terpisah di menu **Model ML**.

Pada validasi tambahan ini, akurasi per toko-hari mencapai **89,892%** (WAPE 10,108%) pada 898 toko selama 18 hari holdout, melewati ambang 85% untuk ringkasan perencanaan permintaan toko. Akurasi agregat seluruh produk per hari mencapai 92,998%. Namun, akurasi per produk-hari masih **67,449%** (WAPE 32,551%). Karena itu, angka 89,892% adalah akurasi total permintaan pada tingkat toko-hari, bukan akurasi masing-masing SKU atau jaminan bahwa setiap rekomendasi stok produk sudah 85% akurat. Rinciannya ada di `README_VALIDASI_INTERNAL.md`.

CSV hanya memuat tanggal, label seri produk (dengan ID toko tertanam), dan jumlah; tidak memiliki label stockout, promo, maupun cuaca. Maka hasil internal ini bukan pengukuran latent demand yang mengeluarkan hari stockout dan tidak dapat dibandingkan langsung dengan metrik resmi per toko-produk pada paper. Untuk mereplikasi evaluasi resmi dan menguji minggu 26 Jun–2 Jul, gunakan `train.parquet` dan `eval.parquet` asli.
