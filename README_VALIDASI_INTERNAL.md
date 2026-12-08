# Validasi internal FreshRetail dari `frn_semua.csv`

File CSV memiliki 50.000 seri produk, 90 tanggal (28 Maret–25 Juni 2024), 898 toko, dan 4.500.000 baris. Kolom yang tersedia hanya `tanggal`, `produk`, dan `jumlah`. ID toko berada di label seri dengan pola `T{store_id}-P{product_id}`.

## Prosedur pengujian

- Target training terakhir: 7 Juni 2024.
- Periode evaluasi: 8–25 Juni 2024 (18 hari).
- Model: Global LightGBM dari aplikasi, dilatih pada sampel deterministik 2.000 seri (seed 42), kemudian dievaluasi pada seluruh 50.000 seri.
- Prediksi: rolling satu hari ke depan. Prediksi tanggal t hanya memakai penjualan sampai tanggal t−1; model tidak melihat target di periode evaluasi saat training.
- Evaluasi mencakup 16.164 sel toko-hari (898 toko × 18 hari).

## Hasil

| Model | Akurasi produk-hari | Akurasi toko-hari | Akurasi semua produk-hari | Akurasi total periode per toko |
|---|---:|---:|---:|---:|
| **Global LightGBM (aplikasi)** | 67,449% | **89,892%** | 92,998% | 93,943% |
| Seasonal Naive 7 hari | 57,607% | 86,175% | 88,859% | 93,208% |
| Rata-rata bergerak 7 hari | 65,976% | 86,642% | 88,766% | 94,932% |
| Rata-rata bergerak 28 hari | 63,435% | 85,885% | 88,405% | 92,502% |

Akurasi dihitung sebagai `100% − WAPE`. WAPE toko-hari dihitung setelah penjualan aktual dan prediksi semua produk dalam setiap toko dijumlahkan per tanggal evaluasi, lalu total galat absolut dibagi total aktual. Pada ukuran ini, Global LightGBM mencapai 89,892%, melewati ambang 85% dan lebih baik daripada tiga baseline yang diuji.

## Batas interpretasi yang wajib disampaikan

- **Target 85% tercapai pada tingkat toko-hari**, yaitu akurasi total permintaan toko per hari. Ini relevan untuk ringkasan perencanaan kebutuhan harian toko.
- **Target 85% belum tercapai pada tingkat produk-hari**: akurasinya 67,449% (WAPE 32,551%). Karena itu, hasil toko-hari tidak boleh disebut akurasi setiap SKU atau bukti bahwa semua rekomendasi stok per produk sudah 85% akurat.
- Akurasi agregat semua produk per hari (92,998%) adalah tingkat agregasi yang berbeda lagi; jangan campur dengan metrik toko-hari.
- Hasil ini bukan replikasi benchmark resmi paper: CSV tidak memiliki label stockout, promo, cuaca, maupun file evaluasi resmi 26 Juni–2 Juli 2024. Paper memakai aturan evaluasi dan tingkat pengukuran per seri toko-produk. Jadi hasil internal ini juga tidak boleh dibandingkan langsung dengan angka WAPE paper.

## Cara menjalankan ulang

Dari folder `aplikasi_freshretail`:

```bash
python uji_csv_internal.py frn_semua.csv
```

Script akan menghasilkan `hasil_model/validasi_csv_internal.csv` yang berisi metrik pada semua tingkat di atas.
