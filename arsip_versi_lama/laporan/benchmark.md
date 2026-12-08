# Benchmark Model Forecasting — StokPintar

Data: penjualan harian asli 4 produk (UCI Online Retail, Des 2010 – Des 2011).  
Metode: backtest bergulir — 9 titik asal (2011-09-26 s/d 2011-11-21), setiap titik memprediksi 14 hari ke depan hanya dari data sebelum titik itu.

| Model | Sumber | Akurasi total 7 hari | Akurasi harian | MAE harian | R² |
|---|---|---|---|---|---|
| LR + RF (awal) | scikit-learn (model StokPintar) | 65.2% | 30.7% | 75.59 | 0.244 |
| Ensemble (LR + RF (awal) + AutoETS) | rata-rata 2 model | 65.1% | 31.7% | 74.50 | 0.242 |
| AutoETS | Nixtla statsforecast (GitHub) | 63.6% | 31.6% | 74.59 | 0.223 |
| Ensemble (LR + RF (awal) + Chronos-Bolt) | rata-rata 2 model | 63.2% | 34.2% | 71.77 | 0.206 |
| Ensemble (LR + RF (awal) + LightGBM) | rata-rata 2 model | 62.9% | 29.7% | 76.70 | 0.238 |
| Ensemble (AutoETS + LightGBM) | rata-rata 2 model | 62.1% | 30.3% | 76.04 | 0.236 |
| Ensemble (AutoETS + Chronos-Bolt) | rata-rata 2 model | 60.7% | 34.4% | 71.55 | 0.181 |
| Ensemble (LightGBM + Chronos-Bolt) | rata-rata 2 model | 60.6% | 33.5% | 72.47 | 0.210 |
| Baseline | rata-rata hari yang sama 4 minggu terakhir | 60.2% | 24.2% | 82.63 | 0.052 |
| LightGBM | Microsoft LightGBM (GitHub), fitur lag, gaya Kaggle M5 | 59.4% | 25.9% | 80.76 | 0.172 |
| Chronos-Bolt | Amazon Chronos-Bolt-Small, ML pre-trained (GitHub/Hugging Face) | 52.7% | 33.8% | 72.22 | 0.101 |

Akurasi = 1 − total error absolut / total penjualan aktual. Akurasi total 7 hari = ketepatan jumlah penjualan seminggu (dipakai untuk rekomendasi stok).

## Kesimpulan

- Semua model ML mengalahkan baseline pada akurasi harian, tetapi selisih antar model kecil (MAE 71,6 – 80,8).
- Untuk rekomendasi stok (akurasi total 7 hari), model awal **LR + RF** dan **ensemble LR + RF + AutoETS** adalah yang terbaik (±65%).
- Chronos-Bolt (ML pre-trained) paling baik untuk prediksi per hari, tetapi cenderung memprediksi terlalu rendah untuk total mingguan pada data yang banyak lonjakan.
- LightGBM kurang optimal karena data hanya 4 produk × ±1 tahun; model ini biasanya unggul pada data ribuan produk.
- Faktor pembatas utama adalah sifat data (pesanan grosir besar yang mendadak), bukan pilihan algoritma.
