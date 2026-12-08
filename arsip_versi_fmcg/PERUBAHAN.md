# Catatan perbaikan (Desember 2026)

Semua angka di bawah diukur ulang dengan menjalankan pipeline sungguhan
(`cd pipeline_model && python jalankan_semua.py ../data_contoh/fmcg_sku_harian.csv`) dan dicek oleh
`python -m unittest tests.test_gates -v` (22 test, semua lulus).

## Sebelum vs sesudah

| Ukuran | Sebelum | Sesudah |
|---|---|---|
| CatBoost WAPE (walk-forward Jul–Des 2024) | 11,96% (bocor) | **14,76%** |
| CatBoost bias | −0,05% | +0,29% |
| LightGBM bias | −1,12% (efek log) | +0,22% |
| Rata-rata 28 hari WAPE | 19,91% | 19,91% |
| Jumlah model dibandingkan | 10 | 7 |
| Biaya stok C (CatBoost + SS dinamis) vs A | −35,4% (baseline tidak adil, 1 seed) | **−1,10%** (48.383 ± 704 vs 48.920 ± 1.027, 10 seed): tidak signifikan |
| Sensitivitas biaya C vs A (margin 10% / 30% / 50%) | tidak ada | −2,5% / −1,1% / +0,2% |

## Perubahan per file

- `pipeline_model/konfig.py` (baru): satu tempat untuk konstanta (tanggal mulai uji, panjang blok, lead time rata-rata) dan daftar kolom yang dilarang jadi fitur.
- `pipeline_model/bersihkan_data.py`: agregasi per SKU per hari dipindah ke satu fungsi `agregasi_harian`. Promo, harga, dan lead time dihitung dari semua baris (dulu hanya baris yang tidak stockout, sehingga ikut membocorkan jumlah transaksi). Batas outlier hanya dihitung dari periode latih.
- `pipeline_model/buat_fitur.py`: input sekarang data per SKU per hari. Fitur bocor `harapan_baris`, `promo_x_baris`, `rolling_mean_per_baris_28` dihapus. Fitur tidak berguna (libur Polandia, `promo_lag7`, `promo_lift_hist`) dihapus. `harga_relatif` memakai median harga masa lalu saja.
- `pipeline_model/latih_model.py`: Croston, Random Forest, Two-Stage XGBoost, dan Ensemble XGBoost+CatBoost dihapus; SES ditambahkan sebagai baseline. LightGBM dilatih tanpa log. Kode kategori konsisten antara data latih dan uji. Model tiap blok juga menghitung prediksi total 3 hari ke depan (`<model>_lt3`) untuk simulasi stok. Opsi `--cepat` untuk uji coba.
- `pipeline_model/shap_analisis.py`: memakai daftar fitur dari `konfig.py` (dulu masih memakai fitur bocor).
- `pipeline_model/optimasi_stok.py`: baseline A sekarang adil (safety stock statis juga memperhitungkan variasi lead time); rumus lama disimpan sebagai A0. Bug "clamp" di batas blok dihapus. 10 seed dengan lead time yang sama untuk semua kebijakan. Tabel sensitivitas margin stockout baru. Harga untuk biaya diambil dari periode latih.
- `pipeline_model/jalankan_semua.py`: bisa langsung menerima `data_contoh` (data per SKU per hari).
- `app.py`: tanggal CSV ISO (2025-01-05) tidak lagi salah dibaca jadi 1 Mei; tidak ada password admin bawaan `admin123` (login ditolak kalau `ADMIN_PASSWORD` kosong); pengecekan alert tidak bisa berjalan dobel; safety stock memperhitungkan variasi lead time; tabel sensitivitas di menu Model ML.
- `model.py`: model yang sudah dilatih disimpan (cache) selama data produk tidak berubah, jadi alert dan halaman prediksi jauh lebih cepat; rumus safety stock disamakan dengan simulasi.
- `jalankan.bat`: menanyakan password admin kalau belum diatur.
- `templates/model_ml.html`, `templates/laporan_ekspor.html`, `templates/prediksi.html`: catatan data sintetis, biaya ± simpangan baku, tabel sensitivitas, label model aplikasi.
- `data_contoh/fmcg_sku_harian.csv`: dibuat ulang dengan `bersihkan_data.py` versi baru.
- `README.md`: angka baru, cara menjalankan, wajib `ADMIN_PASSWORD`.
- `tests/test_gates.py` (baru): 22 test penjaga.

## Keterbatasan

- Data FMCG sintetis; di data toko sungguhan error biasanya lebih tinggi.
- Promo dianggap sudah direncanakan. Tanpa informasi promo, CatBoost hanya setara rata-rata 28 hari (WAPE ±19%).
- Keuntungan biaya dari ML di simulasi stok kecil dan tidak signifikan; yang paling berpengaruh adalah memasukkan variasi lead time ke safety stock.
- Aplikasi web tetap memakai model sederhana (Linear Regression + Random Forest) karena database aplikasi tidak menyimpan data promo.
