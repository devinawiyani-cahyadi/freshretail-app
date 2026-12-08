# FreshRetail v10 — validasi target rubrik 85%

## Perubahan

1. `uji_csv_internal.py` sekarang menghitung metrik pada tiga tingkat: produk-hari, toko-hari, dan agregat seluruh toko-hari.
2. `hasil_model/validasi_csv_internal.csv` diperbarui dengan hasil re-run LightGBM dan tiga baseline pada holdout kronologis yang sama.
3. Halaman `Model ML` menampilkan dengan jelas target 85% yang terlampaui pada tingkat toko-hari, serta memberi peringatan bahwa akurasi produk-hari belum 85%.
4. Dokumentasi menambahkan definisi metrik, periode, jumlah toko, pembanding, dan batasan dataset.

## Hasil re-run

- Dataset: 50.000 seri produk, 898 toko, 90 hari, 4.500.000 baris.
- Training target sampai 7 Juni 2024; evaluasi rolling 1 hari ke depan pada 8–25 Juni 2024.
- Global LightGBM: WAPE produk-hari 32,551% (akurasi 67,449%); WAPE toko-hari 10,108% (akurasi **89,892%**); WAPE agregat seluruh produk per hari 7,002% (akurasi 92,998%).
- Baseline terbaik pada tingkat toko-hari: rata-rata bergerak 7 hari, akurasi 86,642%. Global LightGBM lebih baik 3,250 poin persentase.

## Batasan interpretasi

Angka 89,892% adalah akurasi pada tingkat **toko-hari**, bukan tingkat produk-hari. Nilai ini layak dipakai untuk ringkasan perencanaan permintaan total harian toko. Untuk rekomendasi stok per SKU, akurasi produk-hari 67,449% tetap harus dilaporkan. CSV tidak memiliki label stockout atau fitur promo/cuaca; hasil internal ini tidak setara dengan evaluasi resmi 7-hari FreshRetailNet-50K dan tidak boleh dibandingkan langsung dengan angka paper.

## Menjalankan ulang

```bash
python uji_csv_internal.py frn_semua.csv
```

File CSV harus memiliki `tanggal`, `produk`, `jumlah`; label `produk` menggunakan pola `T{store_id}-P{product_id}` untuk penghitungan toko-hari.
