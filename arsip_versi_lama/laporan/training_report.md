# Laporan Training Model — StokPintar (versi 2, maksimal)

Dilatih: **2026-11-29 23:48**  
Dataset: **Online Retail II — UCI Machine Learning Repository (CC BY 4.0)** — https://archive.ics.uci.edu/dataset/502/online+retail+ii  
Data asli toko online (Inggris), 01-12-2009 s/d 09-12-2011 (2 tahun, ±1 juta transaksi).

## Strategi

1. **Pisahkan eceran & grosir.** Baris pesanan ≤ 48 unit = eceran (pola bisa dipelajari) → diprediksi model ML. Pesanan > 48 unit = grosir (mendadak) → cadangan stok; cara perkiraannya dipilih per produk di periode validasi.
2. **Kandidat model**: LR + RF (scikit-learn, 2 setelan), AutoETS (Nixtla statsforecast), Chronos-Bolt-Small (Amazon, ML pre-trained), dan semua ensemble-nya.
3. **Seleksi model per produk** dengan backtest bergulir di periode validasi (41 titik asal, prediksi 14 hari).
4. **Evaluasi jujur** model terpilih di periode uji terpisah (9 titik asal) — periode ini tidak dipakai saat memilih model.
5. **Model final** dilatih dengan seluruh data; prediksi 60 hari ke depan disimpan untuk website.

## Hasil di periode uji

| Produk | Model terpilih | Eceran: akurasi harian | Eceran: akurasi 7 hari | Baseline eceran 7 hari | Total (eceran + cadangan grosir): akurasi 7 hari | Baseline total 7 hari |
|---|---|---|---|---|---|---|
| Tempat Lilin Hati Putih | Chronos-Bolt | 44.5% | 73.5% | 70.6% | 47.1% | 54.4% |
| Tas Jumbo Merah Retrospot | Chronos-Bolt | 56.2% | 86.8% | 83.6% | 55.5% | 52.3% |
| Hiasan Burung Warna-warni | Chronos-Bolt | 56.8% | 92.8% | 84.2% | 76.6% | 60.3% |
| Rak Kue 3 Tingkat | Ensemble: AutoETS + Chronos-Bolt + Rata-rata 4 minggu | 57.4% | 80.3% | 81.7% | 69.7% | 75.4% |

Akurasi = 1 − total error absolut / total penjualan aktual. Baseline = rata-rata hari yang sama 4 minggu terakhir.

## Cek overfitting

Pemilihan model memberi hukuman pada kandidat LR+RF yang akurasi latihnya > 5 poin di atas akurasi validasi.

| Produk | Model terpilih: validasi → uji | Komponen LR+RF (leaf) | LR+RF: akurasi latih → uji | Selisih | Status model yang dipakai |
|---|---|---|---|---|---|
| Tempat Lilin Hati Putih | 40.8% → 44.5% | tidak dipakai | – | – | ✅ tidak overfitting (model terpilih tidak memakai LR+RF) |
| Tas Jumbo Merah Retrospot | 43.7% → 56.2% | tidak dipakai | – | – | ✅ tidak overfitting (model terpilih tidak memakai LR+RF) |
| Hiasan Burung Warna-warni | 41.6% → 56.8% | tidak dipakai | – | – | ✅ tidak overfitting (model terpilih tidak memakai LR+RF) |
| Rak Kue 3 Tingkat | 35.6% → 57.4% | tidak dipakai | – | – | ✅ tidak overfitting (model terpilih tidak memakai LR+RF) |

## Perkiraan grosir

Cara perkiraan cadangan grosir dipilih per produk di periode validasi, lalu diuji di periode uji.

| Produk | Cara terpilih | Total 7 hari (cara baru) | Total 7 hari (cara lama: rata-rata 12 minggu) |
|---|---|---|---|
| Tempat Lilin Hati Putih | Rata-rata terpangkas 12 minggu | 47.1% | 54.7% |
| Tas Jumbo Merah Retrospot | Rata-rata terpangkas 12 minggu | 55.5% | 52.4% |
| Hiasan Burung Warna-warni | Median mingguan 12 minggu | 76.6% | 64.4% |
| Rak Kue 3 Tingkat | Rata-rata terpangkas 12 minggu | 69.7% | 75.5% |

## Detail per produk

### Tempat Lilin Hati Putih

- Nama asli: `WHITE HANGING HEART T-LIGHT HOLDER` · porsi eceran 55.3% dari volume
- **Model terpilih: Chronos-Bolt**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| Chronos-Bolt | 40.8% | 67.8% | 44.5% | 73.5% |
| Ensemble: Chronos-Bolt + Rata-rata 4 minggu | 38.9% | 67.9% | 45.0% | 73.1% |
| Ensemble: AutoETS + Chronos-Bolt + Rata-rata 4 minggu | 38.5% | 66.8% | 46.5% | 75.7% |
| Ensemble: LR+RF (leaf 8) + Chronos-Bolt + Rata-rata 4 minggu | 38.6% | 66.6% | 45.8% | 76.1% |
| Ensemble: LR+RF (leaf 40) + Chronos-Bolt + Rata-rata 4 minggu | 37.9% | 67.1% | 44.2% | 75.1% |

- Eceran (uji): MAE 27.83, RMSE 36.81, R² 0.181
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 47.1% vs baseline 54.4%

![Tempat Lilin Hati Putih](85123A.png)

### Tas Jumbo Merah Retrospot

- Nama asli: `JUMBO BAG RED RETROSPOT` · porsi eceran 33.2% dari volume
- **Model terpilih: Chronos-Bolt**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| Chronos-Bolt | 43.7% | 71.9% | 56.2% | 86.8% |
| Ensemble: Chronos-Bolt + Rata-rata 4 minggu | 42.9% | 72.2% | 53.1% | 85.7% |
| Ensemble: AutoETS + Chronos-Bolt | 43.6% | 71.3% | 54.9% | 85.7% |
| Ensemble: AutoETS + Chronos-Bolt + Rata-rata 4 minggu | 43.1% | 71.6% | 53.8% | 85.2% |
| Ensemble: LR+RF (leaf 40) + Chronos-Bolt + Rata-rata 4 minggu | 41.6% | 71.4% | 54.2% | 86.6% |

- Eceran (uji): MAE 25.51, RMSE 32.62, R² 0.426
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 55.5% vs baseline 52.3%

![Tas Jumbo Merah Retrospot](85099B.png)

### Hiasan Burung Warna-warni

- Nama asli: `ASSORTED COLOUR BIRD ORNAMENT` · porsi eceran 49.4% dari volume
- **Model terpilih: Chronos-Bolt**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| Chronos-Bolt | 41.6% | 71.4% | 56.8% | 92.8% |
| Ensemble: LR+RF (leaf 8) + Chronos-Bolt | 37.2% | 71.0% | 57.0% | 91.0% |
| Ensemble: AutoETS + Chronos-Bolt | 39.3% | 68.9% | 57.2% | 90.8% |
| Ensemble: Chronos-Bolt + Rata-rata 4 minggu | 39.0% | 68.7% | 59.0% | 89.7% |
| Ensemble: LR+RF (leaf 8) + AutoETS + Chronos-Bolt | 37.2% | 69.4% | 57.7% | 93.7% |

- Eceran (uji): MAE 34.89, RMSE 45.47, R² 0.349
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 76.6% vs baseline 60.3%

![Hiasan Burung Warna-warni](84879.png)

### Rak Kue 3 Tingkat

- Nama asli: `REGENCY CAKESTAND 3 TIER` · porsi eceran 76.6% dari volume
- **Model terpilih: Ensemble: AutoETS + Chronos-Bolt + Rata-rata 4 minggu**

| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |
|---|---|---|---|---|
| Ensemble: AutoETS + Chronos-Bolt + Rata-rata 4 minggu | 35.6% | 64.1% | 57.4% | 80.3% |
| Ensemble: Chronos-Bolt + Rata-rata 4 minggu | 35.9% | 63.6% | 56.4% | 80.8% |
| Ensemble: AutoETS + Chronos-Bolt | 34.3% | 64.3% | 56.9% | 79.3% |
| Ensemble: AutoETS + Rata-rata 4 minggu | 35.0% | 63.4% | 57.4% | 80.5% |
| Chronos-Bolt | 33.9% | 63.3% | 55.2% | 79.4% |

- Eceran (uji): MAE 11.81, RMSE 14.96, R² 0.450
- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari 69.7% vs baseline 75.4%

![Rak Kue 3 Tingkat](22423.png)
