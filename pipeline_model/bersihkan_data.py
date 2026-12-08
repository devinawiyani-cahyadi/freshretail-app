"""
bersihkan_data.py - Pemeriksaan dan pembersihan dataset FreshRetailNet-50K (Wang dkk., 2025).

Cara pakai:
    python bersihkan_data.py train.parquet eval.parquet              # data lengkap 50.000 seri (unduh dari HuggingFace)
    python bersihkan_data.py ../data_contoh/frn_contoh.parquet       # data contoh (sudah digabung, 2.000 seri)
    python bersihkan_data.py train.parquet eval.parquet --contoh 2000  # membuat ulang data contoh

Dataset: https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K
    train.parquet: 4,5 juta baris = 50.000 seri toko-produk x 90 hari (28 Mar - 25 Jun 2024)
    eval.parquet : 350.000 baris = 50.000 seri x 7 hari (26 Jun - 2 Jul 2024)

Langkah:
    1. Baca data dan cek kolom wajib
    2. Hapus duplikat (store_id, product_id, dt), cek nilai negatif / kosong
    3. Cek panel lengkap: setiap seri punya semua tanggal (wajib untuk fitur per-horizon)
    4. Ringkas data per jam menjadi 1 angka: jam_stockout_sore = jumlah jam stok habis pukul 18-21
       (kolom per jam yang asli dibuang supaya file kecil)
    5. Catat ringkasan: porsi hari stockout, porsi penjualan nol, dsb.

Catatan penting (data tersensor): kalau stok habis, sale_amount hanya mencatat yang sempat terjual,
bukan permintaan sebenarnya. Karena itu hari dengan stockout (stock_hour6_22_cnt > 0) TIDAK dipakai sebagai target
latih dan TIDAK dinilai (sama dengan evaluasi resmi paper). sale_amount di dataset sudah dinormalisasi
oleh penyedia data (bukan unit asli).
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KOLOM_WAJIB = ["city_id", "store_id", "management_group_id", "first_category_id", "second_category_id",
               "third_category_id", "product_id", "dt", "sale_amount", "stock_hour6_22_cnt", "discount",
               "holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
K = ["store_id", "product_id"]


def baca(paths):
    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    kurang = [c for c in KOLOM_WAJIB if c not in df.columns]
    if kurang:
        sys.exit(f"Kolom wajib tidak ada: {kurang}")
    df["dt"] = df["dt"].astype(str).str[:10]
    return df


def bersihkan(df):
    catatan = [f"Baris awal: {len(df):,}"]
    n0 = len(df)
    df = df.drop_duplicates(subset=K + ["dt"]).copy()
    catatan.append(f"Duplikat (toko, produk, tanggal) dihapus: {n0 - len(df):,}")
    neg = (df["sale_amount"] < 0) | (df["stock_hour6_22_cnt"] < 0)
    catatan.append(f"Baris bernilai negatif dihapus: {int(neg.sum()):,}")
    df = df[~neg]
    kosong = df[["sale_amount", "stock_hour6_22_cnt", "discount"]].isna().any(axis=1)
    catatan.append(f"Baris kosong pada penjualan/stockout/diskon dihapus: {int(kosong.sum()):,}")
    df = df[~kosong]
    cuaca = ["precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
    n_cuaca = int(df[cuaca].isna().sum().sum())
    df[cuaca] = df.groupby(["city_id", "dt"])[cuaca].transform(lambda s: s.fillna(s.mean()))
    catatan.append(f"Nilai cuaca kosong diisi rata-rata kota-hari: {n_cuaca:,}")
    if "hours_stock_status" in df.columns:
        jam = np.stack(df["hours_stock_status"].to_numpy())
        df["jam_stockout_sore"] = jam[:, 18:22].sum(axis=1).astype("int8")
    elif "jam_stockout_sore" not in df.columns:
        df["jam_stockout_sore"] = 0
    df = df.drop(columns=[c for c in ("hours_sale", "hours_stock_status") if c in df.columns])
    df = df.sort_values(K + ["dt"]).reset_index(drop=True)
    # panel lengkap?
    n_tgl = df["dt"].nunique()
    ukuran = df.groupby(K).size()
    tidak_lengkap = ukuran[ukuran != n_tgl]
    if len(tidak_lengkap):
        catatan.append(f"Seri tidak lengkap dibuang: {len(tidak_lengkap):,}")
        buang = set(tidak_lengkap.index)
        df = df[[k not in buang for k in zip(df["store_id"], df["product_id"])]].reset_index(drop=True)
    catatan += [
        f"Baris akhir: {len(df):,} = {df.groupby(K).ngroups:,} seri x {n_tgl} hari ({df['dt'].min()} s/d {df['dt'].max()})",
        f"Toko: {df['store_id'].nunique()}, produk: {df['product_id'].nunique()}, kota: {df['city_id'].nunique()}",
        f"Hari dengan stockout (stock_hour6_22_cnt > 0): {(df['stock_hour6_22_cnt'] > 0).mean() * 100:.1f}%",
        f"Hari dengan penjualan 0: {(df['sale_amount'] == 0).mean() * 100:.1f}%",
        f"Hari promo (activity_flag = 1): {df['activity_flag'].mean() * 100:.1f}%",
    ]
    return df, catatan


def main(args):
    contoh = None
    if "--contoh" in args:
        i = args.index("--contoh"); contoh = int(args[i + 1]); args = args[:i] + args[i + 2:]
    df, catatan = bersihkan(baca(args))
    out = os.path.join(HERE, "hasil"); os.makedirs(out, exist_ok=True)
    if contoh:
        seri = df[K].drop_duplicates().sample(contoh, random_state=42)
        df = df.merge(seri, on=K).sort_values(K + ["dt"]).reset_index(drop=True)
        tujuan = os.path.join(HERE, "..", "data_contoh", "frn_contoh.parquet")
        df.to_parquet(tujuan, index=False)
        catatan.append(f"Data contoh: {contoh} seri acak (seed 42) disimpan ke {os.path.abspath(tujuan)}")
    df.to_parquet(os.path.join(out, "panel_bersih.parquet"), index=False)
    with open(os.path.join(out, "ringkasan_pembersihan.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(catatan) + "\n")
    print("\n".join(catatan))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Cara pakai: python bersihkan_data.py train.parquet eval.parquet [--contoh 2000]")
    main(sys.argv[1:])
