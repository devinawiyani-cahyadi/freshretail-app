# Uji model WEB v2 di M5 (Walmart) dan uji gaya web

Dijalankan 5 Desember 2026. Semua angka dari skrip di folder ini, model = `model.py` aplikasi v2 tanpa diubah.

## Yang berubah di model web

| | Model web lama | Model web v2 |
|---|---|---|
| Input | tanggal, produk, jumlah | **sama** (harga tetap opsional, tidak dipakai model) |
| Model | 1 model per produk: Linear Regression tren + Random Forest kalender | **1 model global LightGBM untuk semua produk** (belajar lintas produk) |
| Fitur | kalender saja | lag penjualan berumur ≥ horizon, rata-rata hari yang sama 4/8 minggu, rata-rata bergulir 7–364 hari, std, porsi hari nol, hari sejak terakhir laku, tren pendek, umur produk + kalender |
| Horizon | satu model | 3 model: hari 1–7 (fitur ≥ 7 hari), 8–14 (≥ 14), 15–28 (≥ 28); > 28 hari rekursif per 28 hari |
| Skala | unit mentah | fitur dan target dibagi rata-rata 28 hari tiap produk (pola relatif bisa dipakai lintas produk) |
| Data pendek | sama | riwayat < 56 hari: exponential smoothing + faktor hari; < 180 hari: rata-rata model global dan ES |
| Evaluasi di app | 20% hari terakhir | sama, model uji hanya melihat data sebelum titik potong tiap produk |

Setelan (LightGBM Tweedie, jumlah pohon, normalisasi) dipilih di **jendela validasi M5** (d_1914–d_1941, WRMSSE 0,734),
bukan di jendela uji. Jendela uji d_1942–d_1969 dijalankan sekali dengan model final.

## Tabel 1. WRMSSE resmi M5, 30.490 deret penuh (makin kecil makin baik)

| Model | WRMSSE | Level 1 (total) | Level 12 (produk-toko) |
|---|---|---|---|
| Juara 1 M5 (ensemble LightGBM, pakai harga & event) | 0,520 | 0,199 | 0,884 |
| Model riset kita (CatBoost + XGBoost, pakai harga & event) | 0,635 | 0,336 | 0,910 |
| **Model web v2 (hanya tanggal, produk, jumlah)** | **0,648** | **0,324** | **0,894** |
| ES_bu (benchmark resmi terbaik) | 0,671 | 0,426 | 0,915 |
| ESX / Com_tb / ARIMAX | 0,679 / 0,682 / 0,691 | | |
| Seasonal Naive | 0,847 | 0,560 | 1,176 |
| Model web lama | 0,946 | 0,875 | 1,031 |
| Naive | 1,752 | 1,967 | 1,253 |

- Lebih baik dari **semua 24 benchmark resmi M5** (terbaik ES_bu 0,671) dan 31% lebih baik dari model web lama.
- Masih sedikit di bawah model riset (0,635), yang memakai harga, SNAP, dan event yang tidak ada di input web.
- Bias hilang: total ramalan 28 hari = 100,2% dari aktual (lama 89%).
- Waktu di M5 (4 core): latih 282 detik, ramal 18 detik untuk 30.490 deret. Data web biasa (30–50 produk) 1–5 detik.

## Tabel 2. Metrik ala paper Chronos (MASE, makin kecil makin baik)

| Model | MASE | WAPE |
|---|---|---|
| Chronos-Bolt Base (zero-shot, angka resmi) | 0,915 | 0,562 (WQL) |
| **Model web v2** | **1,097** | 0,762 |
| Model web lama | 1,139 | 0,859 |
| Seasonal Naive | 1,261 | 0,916 |

MASE membaik sedikit (−3,6%). MASE berbasis galat absolut per deret, sedangkan model dilatih untuk rata-rata (Tweedie),
yang cocok untuk WRMSSE dan stok, tapi kurang optimal untuk MASE pada deret yang sering nol. Chronos tetap lebih baik di MASE.

## Tabel 3. Uji gaya web: kelompok acak 30 produk = satu upload, holdout 20% hari terakhir (WAPE, makin kecil makin baik)

| Data | Model web v2 | Model web lama | ES mingguan | Seasonal Naive |
|---|---|---|---|---|
| FreshRetailNet, 15 kelompok × 30 produk × 97 hari | **41,0%** | 44,4% | 41,7% | 47,5% |
| M5, 10 kelompok × 30 produk × 2 tahun (holdout 146 hari) | **79,8%** | 87,3% | 82,9% | 93,7% |

Di data pendek (97 hari) keunggulan atas ES mingguan kecil (41,0% vs 41,7%), karena itu riwayat < 180 hari memakai rata-rata
model global dan ES. Uji 146 hari di M5 punya bias −28% untuk semua model kecuali model lama (−10%); model lama tetap jauh
lebih buruk dalam WAPE.

## Cara menjalankan

```
python uji_m5/uji_m5_model_web_v2.py folder_data_m5 folder_output
python uji_m5/metrik_chronos_v2.py folder_data_m5 folder_output prediksi_model_web_lama.npy
python uji_m5/uji_gaya_web_freshretail.py 15 folder_aplikasi_lama train.parquet
python uji_m5/uji_gaya_web_m5_30produk.py 10 folder_aplikasi_lama folder_data_m5
```
Data M5 dari mirror `Nixtla/m5-forecasts` (file resmi, termasuk `sales_test_evaluation.csv` dan `weights_evaluation.csv`).
Kolom "combo" di `hasil_uji_gaya_web.txt` adalah eksperimen tambahan (v2 dicampur lagi dengan ES), bukan model aplikasi.
