# Perbaikan: app macet (loading terus) saat data 50.000 seri (7 Desember 2026)

**Gejala:** setelah import 50.000 seri (~4,5 juta baris), app seperti hang. **Penyebab:** model global dilatih di dalam request
/prediksi, dari SEMUA seri sekaligus (pipeline offline untuk data sebesar ini saja ±2,3 jam), plus sidik jari 50.000 seri
dihitung ulang tiap pemanggilan (lambat, dan kuadratik di pengecekan alert). Di server, request yang menggantung dimatikan
gunicorn (`--timeout`), jadi halaman tidak pernah selesai.

**Perbaikan**
- `model.py`: model global dilatih dari contoh acak maksimal `MAX_SERI_LATIH` seri (default 2000, bisa diubah lewat env).
  Produk di luar contoh tetap memakai model yang sama dan metrik ujinya tetap jujur (`_eval_sendiri`, model uji dilatih sebelum titik potong).
- `model.py`: kunci cache dihitung sekali per versi data (bukan per produk) dan memakai sidik jari numpy yang jauh lebih cepat.
- `app.py`: pelatihan jalan di thread latar (`status_model`); `/prediksi` langsung menjawab "model sedang dilatih" dan halaman
  mengulang sendiri begitu siap lewat `/api/model/status`. Kalau pelatihan gagal (mis. kehabisan memori), pesannya tampil.
- `render.yaml`: `--timeout 120` -> `600`. Pesan "maks 5 MB" disesuaikan dengan batas sebenarnya.
- `tests/test_gates.py`: 3 tes baru (`TestDataBesar`).

**Terukur (50.000 seri x 90 hari, 1 core):** upload ±15 dtk; `/prediksi` pertama langsung menjawab (±3 dtk), model siap ±30 dtk di
latar; prediksi produk apa pun sesudahnya ±0,1 dtk. Sebelumnya: tidak selesai dalam batas waktu server.
**Hemat memori (file asli frn_semua.csv, 4,5 juta baris):** puncak 905 MB -> ±670-710 MB (sudah termasuk ±180 MB dasar Python+library),
setelah selesai ±500 MB. Caranya: DataFrame hasil upload disusun per kolom (bukan disalin utuh berkali-kali), deret per produk dihitung
dengan urutan kunci integer (bukan groupby 2 level), dan memori bekas salinan sementara dikembalikan ke sistem (`lepas_memori`, Linux).
Hasil hitungan identik dengan sebelumnya. Server 1 GB cukup untuk satu sesi; plan gratis Render 512 MB tetap tidak cukup.

---

# Versi 8: evaluasi ramal 1 hari ke depan (rolling) (7 Desember 2026)

Masalah: prediksi vs aktual di minggu uji (26 Jun - 2 Jul 2024) meleset jauh (di demo 30 seri, 2 Juli −20,8%), karena semua hari diramal
sekali dari 25 Jun (hari ke-7 tidak tahu penjualan hari-hari sebelumnya) dan sampel demo kecil.

- `model.py`: tambah model hari ke-1 (`BUCKETS` jadi 4: 1, 7, 14, 28). Hari uji kini diramal **1 hari ke depan dari data aktual sampai kemarin**
  (rolling, sesuai lead time 1 hari). Model tetap dilatih hanya sampai titik potong; fitur hanya memakai data <= t-1 (ada test anti-bocoran).
  `fitted()` (garis "dugaan" di grafik) juga memakai model hari ke-1. Konsekuensi: latih ±35% lebih lama (2.000 seri: 17,5 s → 23,6 s per model global).
- `uji_rolling/uji_rolling_frn.py` (baru): uji sekali-ramal-7-hari vs rolling pada 2.000 seri FreshRetailNet, minggu uji sama dengan paper.
  Hasil di `hasil_model/rolling_per_hari.csv` dan `rolling_ringkasan.csv`, tampil di menu **Model ML**.
- `templates/prediksi.html`: teks cara uji disesuaikan.
- `tests/test_gates.py`: 31 test lulus (+1 test rolling tidak bocor, test fitur L=1, halaman Model ML memuat hasil rolling).

## Hasil (2.000 seri, model web, 26 Jun - 2 Jul 2024, aturan paper: hari stockout tidak dinilai)

| Cara | WAPE per toko-produk per hari | WAPE total per hari | Selisih total 7 hari | Hari terburuk (total) |
|---|---|---|---|---|
| **Model web: rolling 1 hari ke depan** | **30,46%** | 5,25% | −1,84% | −10,6% |
| Model web: sekali ramal 7 hari | 33,94% | 6,79% | +0,31% | −11,6% |
| Seasonal Naive | 40,58% | **3,83%** | −1,63% | −8,1% |
| Rata-rata 28 hari | 36,25% | 11,94% | −11,94% | −29,5% |

Selisih rolling per hari (total, tanpa stockout): +4,7 / +3,4 / −0,9 / −10,1 / −10,6 / +4,3 / +0,7 (%), 2 Juli +0,7%.
(Versi awal catatan ini menghitung hari stockout sebagai aktual; itu bertentangan dengan aturan paper dan membuat error tampak lebih besar, jadi dikoreksi.)

## Keterbatasan (jujur)

- Selisih total per hari belum ≤5% setiap hari (29 Jun −10,1%, 30 Jun −10,6%); selisih total 7 hari −1,84%.
- Model unggul jelas di level toko-produk per hari (30,46% vs Seasonal Naive 40,58%), tetapi di level total per hari Seasonal Naive (3,83%) lebih baik dari model (5,25%).
- Error per toko-produk per hari tetap ±30%: penjualan satu produk per hari acak. Itu sifat data, bukan kesalahan jurnal.
- Ramal 1 hari lebih mudah daripada ramal 7 hari ala paper, jadi angka rolling TIDAK boleh dibandingkan langsung dengan angka paper (29,02%).
  Perbandingan yang adil dengan paper tetap tabel ensemble offline: 27,55% vs 29,02% (data penuh 50.000 seri, ramal 7 hari, metrik resmi).
- Koreksi bias dari minggu validasi dicoba dan **tidak dipakai**: faktor 1,049 malah memperburuk selisih total 7 hari.
- `prediksi_contoh.csv` (30 seri, ensemble offline, sekali ramal 7 hari) tidak diubah.

# Versi 3: tanpa data tersimpan, tanpa data contoh (5 Desember 2026)

Dibuat dari `aplikasi_freshretail_v2_tanpa_login` (model web v2 LightGBM global tetap) dengan penyimpanan data per sesi dari `aplikasi_final_v3`.

- **Tombol "Muat Data Contoh" dan `AUTO_SAMPLE` dihapus** (route `/input/sample`, `seed_sample`, `frn_sample`, `data_contoh/frn_web_contoh.csv`).
  Aplikasi mulai kosong; data hanya dari input manual / upload CSV pengguna.
- **Database global `data/penjualan.db` diganti ruang kerja sementara per sesi** (`Workspace`, `sesi.db` di folder sementara sistem,
  semua tabel punya `session_id`). Sebelumnya semua pengunjung berbagi satu database yang sama dan datanya menetap di server.
- **Penghapusan data:** `Hapus semua data` kini menghapus penjualan + stok + alert + cache model sesi; `Akhiri sesi & hapus data`
  di navbar; auto-hapus 40 detik setelah tab ditutup; sesi menganggur 10 menit dihapus; sapuan berkala tiap 60 detik.
- **`model.py`:** `train_and_evaluate(..., cache=)` memakai cache milik sesi (model per produk dan model global), dibuang bersama sesinya.
  Tanpa argumen `cache` tetap memakai cache global (hanya untuk skrip/tes); `app.py` selalu mengirim cache sesi.
- **Dihapus:** pekerja alert latar belakang (`alert_worker`, `RUN_ALERT_WORKER`), `localStorage` di browser, `data/` di folder aplikasi.
- `render.yaml`: tanpa `AUTO_SAMPLE`/`RUN_ALERT_WORKER`; `SESSION_COOKIE_SECURE=1`; tetap `--workers 1` (wajib).
- `tests/test_gates.py`: 30 test lulus (22 lama + 8 baru: isolasi dua sesi, semua tabel punya session_id, tidak ada cache global,
  tidak ada SQL tanpa filter sesi, sesi berakhir menghapus ruang kerja, hapus tuntas, cookie tanpa masa berlaku, tidak ada data contoh).
- Tidak diubah: `pipeline_model/`, `hasil_model/` (hasil statis halaman Model ML), `uji_m5/`.

## Keterbatasan versi ini

- Halaman **Model ML** menampilkan hasil percobaan offline pada FreshRetailNet-50K, bukan hasil dari CSV yang kamu upload.
- Data hanya hidup selama sesi: tutup tab / menganggur 10 menit = hilang. Alert tidak muncul kalau tidak ada yang membuka aplikasi.
- Satu proses server: sesi hilang kalau server restart (memang itu tujuannya), dan tidak bisa dijalankan dengan banyak worker.
- Data di memori proses selama sesi aktif dan sempat ada di folder sementara server (bukan terenkripsi): untuk hosting publik, pakai HTTPS.

# Versi 2 model web (5 Desember 2026)

Dibuat dari `aplikasi_freshretail_tanpa_login` (asli tidak diubah). Yang diganti hanya model prediksi di website
(`model.py`) dan teks penjelasnya; tanpa login, antarmuka, input 3 kolom, dan logika rekomendasi stok tetap sama.

- Model lama (Linear Regression tren + Random Forest kalender, satu per produk) diganti **model global LightGBM**
  berbasis riwayat penjualan semua produk: lag ≥ horizon, rata-rata bergulir, rata-rata hari yang sama, kalender.
- Data pendek: < 56 hari pakai exponential smoothing + faktor hari; < 180 hari rata-rata model global dan ES.
- M5 (30.490 deret): WRMSSE 0,946 → **0,648** (lebih baik dari semua benchmark resmi, ES_bu 0,671), MASE 1,139 → 1,097.
- `app.py`: prediksi dan alert mengirim data semua produk ke model (`all_series()`), supaya model global bisa dipakai.
- `requirements.txt`: + `lightgbm` (kalau tidak terpasang, otomatis pakai HistGradientBoosting dari scikit-learn).
- Test: 22 test lulus (`python -m unittest tests.test_gates -v`), termasuk 3 test baru: fitur tidak memakai data masa
  depan, model global + ramalan > 28 hari, fallback data pendek.
- Rincian dan skrip uji: `uji_m5/HASIL_M5_model_web_v2.md`.

# Catatan perubahan: FMCG sintetis → FreshRetailNet-50K (2 Desember 2026)

Versi ini dibuat dari `aplikasi_teman_fix/aplikasi` (folder asli tidak diubah). Semua angka di bawah diukur dengan
menjalankan pipeline sungguhan pada data penuh 50.000 seri (`pipeline_model/hasil_model/log_latih_penuh.txt`, ±2,3 jam dengan
4 core) dan dicek oleh `python -m unittest tests.test_gates -v` (19 test, semua lulus).

## Kenapa ganti dataset

Arahan dosen: *optimalkan penelitian sebelumnya dengan model yang kita tentukan*. Dataset FMCG lama sintetis dan tidak
punya penelitian pembanding. FreshRetailNet-50K (Wang dkk., 2025) adalah data nyata, publik, dan paper-nya melaporkan
hasil SSA, DLinear, TFT, serta TFT + de-censoring dengan kode evaluasi resmi, jadi hasil kami bisa dibandingkan langsung.

## Hasil (minggu uji 26 Jun – 2 Jul 2024, metrik resmi paper)

| Model | WAPE | Low sale | High sale | WPE |
|---|---|---|---|---|
| **Ensemble 0,8 LightGBM + 0,2 CatBoost (kami)** | **27,55%** | **34,81%** | **22,32%** | −5,93% |
| LightGBM per horizon (kami) | 27,62% | 34,85% | 22,41% | −5,76% |
| CatBoost per horizon (kami) | 28,38% | 35,78% | 23,05% | −6,57% |
| XGBoost per horizon (kami) | 28,45% | 35,58% | 23,31% | −7,29% |
| Paper: TFT + TimesNet (terbaik paper) | 29,02% | 37,33% | 23,03% | +2,60% |
| XGBoost satu model, fitur ≥ 7 hari (cara lama kami) | 29,43% | 36,61% | 24,27% | −9,41% |
| Paper: DLinear / TFT (penjualan mentah) | 31,56% / 31,75% | 39,78% / 37,04% | 25,68% / 27,95% | −4,9% / −7,4% |
| SSA kode resmi (dijalankan ulang = Tabel 3 paper) | 31,97% | 38,33% | 27,40% | −10,50% |
| Rata-rata 28 hari / Seasonal Naive | 35,57% / 38,95% | | | |

- Bobot ensemble dipilih di **minggu validasi 19–25 Jun** (bukan minggu uji): validasi 28,65%, bobot XGBoost = 0.
- Optimasi dibanding paper terbaik: −1,47 poin WAPE (5,1% relatif), lebih baik di Low sale dan High sale.
  Kelemahan: masih meramal terlalu rendah (WPE −5,9%), sedangkan TFT + TimesNet hampir tidak bias (+2,6%).
- Sumber perbaikan (diukur): satu model → per horizon (XGBoost 29,43% → 28,45% di uji); fitur lama → fitur baru
  (XGBoost validasi 29,84% → 29,52%); XGBoost → LightGBM 1.000 pohon (validasi 29,52% → 28,69%); ensemble (28,65%).

## Akurasi (100 − WAPE) per level keputusan stok (`akurasi_agregat.py`)

| Level | Ensemble kami | SSA paper | Seasonal Naive |
|---|---|---|---|
| Harian per toko-produk (metrik resmi) | 72,45% | 68,03% | 61,05% |
| Total 7 hari per toko-produk | 83,31% | 77,07% | 77,29% |
| Harian per toko | 89,69% | 87,54% | 89,65% |
| Total 7 hari per toko | 93,13% | 88,95% | **95,16%** |

Syarat rubrik ≥ 85% hanya tercapai di level per toko. Di level itu keunggulan model kecil (harian per toko setara
Seasonal Naive) atau hilang (total 7 hari per toko: Seasonal Naive lebih baik), karena error acak antar produk saling
menutupi tetapi bias −5,9% model kami tidak. Level per toko-produk (dasar pesanan tiap barang) tetap di bawah 85%.

## Simulasi pesanan harian produk segar (`optimasi_stok.py`, margin 30%)

| Kebijakan | Fill rate | Waste | Biaya vs A |
|---|---|---|---|
| A. Rata-rata 28 hari + safety stock 95% | 96,77% | 60,48% | 0 |
| C. Model ML + safety stock 95% | 97,58% | 51,52% | −15,1% (IK 95%: −15,6 s/d −14,5) |
| A*. Rata-rata 28 hari + newsvendor | 63,67% | 5,33% | −66,2% |
| D. Model ML + newsvendor | 73,14% | 4,52% | −74,1% (vs A*: −23,7 s/d −22,8%) |

Model ML menurunkan biaya di semua margin (10/30/50%) dan kedua jenis kebijakan, dan selisihnya signifikan (bootstrap).
Pelajaran terbesar: untuk produk segar, target layanan 95% membuang separuh barang; kebijakan newsvendor jauh lebih murah.

## Perubahan per file

- `pipeline_model/konfig.py`: konstanta FreshRetailNet (tanggal asal validasi/uji, horizon 7, kolom terlarang, angka Tabel 3 paper).
- `pipeline_model/bersihkan_data.py`: baru untuk FreshRetailNet (cek panel lengkap, ringkas data per jam, `--contoh`).
- `pipeline_model/buat_fitur.py`: fitur *direct multi-horizon* berbasis array numpy (50 fitur).
- `pipeline_model/latih_model.py`: validasi → bobot ensemble → uji; XGBoost, LightGBM, CatBoost per horizon; SSA resmi; metrik resmi paper; `N_JOBS`, `--tanpa-catboost`.
- `pipeline_model/akurasi_agregat.py` (baru): akurasi per level keputusan stok.
- `pipeline_model/shap_analisis.py`: SHAP model XGBoost hari ke-1 (sampel 5.000 baris uji).
- `pipeline_model/optimasi_stok.py`: simulasi pesanan harian produk segar (lead time 1 hari, umur simpan 1 hari), newsvendor, bootstrap, sensitivitas.
- `pipeline_model/jalankan_semua.py`: menerima `train.parquet eval.parquet` atau data contoh.
- `app.py`: data contoh FreshRetailNet (30 seri, lead time 1 hari), angka desimal tidak dibulatkan, halaman Model ML membaca hasil baru (perbandingan dengan paper, akurasi per level).
- `templates/model_ml.html`, `templates/laporan_ekspor.html`, `templates/input.html`: isi baru.
- `tests/test_gates.py`: 19 test baru (anti-bocoran, metrik resmi, hasil, aplikasi). Tes anti-bocoran sudah diuji: kalau fitur sengaja dibuat bocor 1 hari, test gagal.
- `data_contoh/`: `frn_contoh.parquet` (2.000 seri) dan `frn_web_contoh.csv` (30 seri untuk aplikasi).
- `arsip_versi_fmcg/`: pipeline, test, hasil, dan catatan versi FMCG lama.

## Keterbatasan

- Satu minggu uji (setup resmi paper), satu seed. Selisih 1,47 poin dengan TFT + TimesNet cukup besar dibanding beda antar
  algoritma kami, tetapi belum diuji di minggu lain.
- Angka DLinear, TFT, dan TFT + de-censoring diambil dari Tabel 3 paper; hanya SSA yang dijalankan ulang (hasil identik).
- Model kami tidak memulihkan permintaan tersensor sepenuhnya, sehingga masih bias ke bawah (WPE −5,9%).
- `sale_amount` dinormalisasi dan harga tidak ada, jadi biaya simulasi relatif; lead time dan umur simpan 1 hari adalah asumsi.
- Halaman Prediksi/Tren/Alert aplikasi tetap memakai model ringan LR + RF.

## Versi tanpa login (5 Desember 2026)

- Login/password admin dihapus: route `/login` dan `/logout`, `ADMIN_PASSWORD`, tombol Login/Logout, dan `templates/login.html`.
- Semua aksi (input data, upload CSV, muat data contoh, hapus data/alert) langsung bisa dipakai tanpa login.
- `jalankan.bat` tidak lagi menanyakan password; memakai `venv\Scripts\python.exe` kalau ada, kalau tidak `python`.
- Token CSRF dan batas upload 5 MB tetap ada. `model.py` dan `pipeline_model` tidak diubah.
