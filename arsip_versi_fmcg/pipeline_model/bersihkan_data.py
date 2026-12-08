"""
bersihkan_data.py - Pembersihan dataset FMCG_2022_2024.csv untuk proyek prediksi stok.

Cara pakai:
    python bersihkan_data.py FMCG_2022_2024.csv

Hasil (dibuat di folder yang sama dengan skrip ini, di dalam folder "hasil"):
    hasil/fmcg_bersih_baris.csv        -> data per baris yang sudah bersih + kolom penanda
    hasil/fmcg_bersih_sku_harian.csv   -> data per SKU per hari (siap dipakai model)
    hasil/ringkasan_pembersihan.txt    -> ringkasan sebelum vs sesudah

Langkah:
    1. Baca data & cek kolom
    2. Hapus baris duplikat dan baris kosong (kalau ada)
    3. Hapus baris dengan angka negatif (tidak masuk akal)
    4. Tandai stockout (stok 0 dan terjual 0) -> itu bukan "tidak ada permintaan"
    5. Batasi (capping) outlier, tapi lonjakan karena promo tetap dipertahankan
    6. Gabungkan (agregasi) menjadi 1 baris per SKU per hari
    7. Cek tanggal bolong per SKU, lalu simpan hasil
"""
import os
import sys

import pandas as pd

from konfig import MULAI_UJI

KOLOM_WAJIB = ["date", "sku", "brand", "category", "channel", "region", "pack_type", "price_unit",
               "promotion_flag", "delivery_days", "stock_available", "delivered_qty", "units_sold"]
KOLOM_ANGKA = ["price_unit", "promotion_flag", "delivery_days", "stock_available", "delivered_qty", "units_sold"]
IQR_KALI = 3.0  # batas outlier = Q3 + 3 x IQR (cukup longgar, hanya memotong nilai yang benar-benar ekstrem)


KOLOM_HARIAN = ["date", "sku", "brand", "category", "units_sold", "jumlah_baris", "rata_terjual_per_baris",
                "harga_rata", "porsi_promo", "rata_lead_time", "stok_tersedia", "barang_dikirim",
                "jumlah_stockout", "tanggal_bolong"]


def agregasi_harian(df):
    """Baris bersih (wajib ada kolom 'stockout') -> 1 baris per SKU per hari, kalender lengkap."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    # units_sold = permintaan yang benar-benar terlayani, jadi hanya dari baris yang tidak stockout
    ada = df[df["stockout"] == 0]
    harian = (ada.groupby(["sku", "date"])
              .agg(units_sold=("units_sold", "sum"),
                   jumlah_baris=("units_sold", "size"),
                   stok_tersedia=("stock_available", "sum"),
                   barang_dikirim=("delivered_qty", "sum")))
    # promo, harga, lead time & jumlah stockout: dari SEMUA baris (termasuk yang stockout)
    semua = (df.groupby(["sku", "date"])
             .agg(porsi_promo=("promotion_flag", "mean"),
                  harga_rata=("price_unit", "mean"),
                  rata_lead_time=("delivery_days", "mean"),
                  jumlah_stockout=("stockout", "sum")))
    harian = semua.join(harian, how="left").reset_index()
    harian["rata_terjual_per_baris"] = (harian["units_sold"] / harian["jumlah_baris"]).round(2)
    harian["harga_rata"] = harian["harga_rata"].round(2)
    info = df.groupby("sku")[["brand", "category"]].first()

    # lengkapi kalender per SKU; hari tanpa data dibiarkan kosong (BUKAN diisi 0)
    potongan = []
    for sku, g in harian.groupby("sku"):
        rentang = pd.date_range(g["date"].min(), g["date"].max(), freq="D")
        g = g.set_index("date").reindex(rentang)
        g.index.name = "date"
        g["sku"] = sku
        g["tanggal_bolong"] = g["jumlah_baris"].isna().astype(int)
        potongan.append(g.reset_index())
    harian = pd.concat(potongan, ignore_index=True)
    harian["jumlah_stockout"] = harian["jumlah_stockout"].fillna(0).astype(int)
    harian = harian.drop(columns=[k for k in ["brand", "category"] if k in harian.columns])
    harian = harian.merge(info, left_on="sku", right_index=True, how="left")
    harian = harian[KOLOM_HARIAN].sort_values(["sku", "date"]).reset_index(drop=True)
    for k in ["porsi_promo", "rata_lead_time"]:
        harian[k] = harian[k].round(3)
    return harian


def main(path_csv):
    folder_hasil = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hasil")
    os.makedirs(folder_hasil, exist_ok=True)
    log = []

    def catat(teks):
        print(teks)
        log.append(teks)

    # ---------------------------------------------------------------- 1. baca data
    df = pd.read_csv(path_csv)
    kurang = [k for k in KOLOM_WAJIB if k not in df.columns]
    if kurang:
        sys.exit(f"Kolom berikut tidak ditemukan di CSV: {kurang}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for k in KOLOM_ANGKA:
        df[k] = pd.to_numeric(df[k], errors="coerce")
    awal = len(df)
    catat("=== RINGKASAN PEMBERSIHAN DATA FMCG ===")
    catat(f"[1] Data awal: {awal:,} baris, {df['sku'].nunique()} SKU, "
          f"{df['date'].min().date()} s/d {df['date'].max().date()}")
    catat(f"    Rata-rata units_sold awal: {df['units_sold'].mean():.2f}, maksimum: {df['units_sold'].max():.0f}")

    # ---------------------------------------------------------------- 2. duplikat & kosong
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates()
    n_kosong = int(df[KOLOM_WAJIB].isna().any(axis=1).sum())
    df = df.dropna(subset=KOLOM_WAJIB)
    catat(f"[2] Baris duplikat dihapus: {n_dup} | baris dengan nilai kosong dihapus: {n_kosong}")

    # ---------------------------------------------------------------- 3. angka negatif
    negatif = (df["units_sold"] < 0) | (df["stock_available"] < 0) | (df["delivered_qty"] < 0) | (df["price_unit"] <= 0)
    catat(f"[3] Baris dengan angka negatif / harga <= 0 dihapus: {int(negatif.sum())}")
    df = df[~negatif].copy()

    # ---------------------------------------------------------------- 4. stockout
    df["stockout"] = ((df["stock_available"] <= 0) & (df["units_sold"] == 0)).astype(int)
    catat(f"[4] Baris stockout ditandai (stok 0 & terjual 0): {int(df['stockout'].sum()):,} "
          f"-> tidak dihitung sebagai permintaan 0")

    # ---------------------------------------------------------------- 5. outlier
    # Batas dihitung terpisah per SKU dan per status promo. Jadi lonjakan saat promo
    # dibandingkan dengan sesama hari promo (tidak dianggap outlier hanya karena promo).
    # Kuartil hanya dihitung dari periode latih (sebelum MULAI_UJI) supaya data uji tidak ikut menentukan batas.
    df["units_sold_asli"] = df["units_sold"]
    normal = df[(df["stockout"] == 0) & (df["date"] < pd.Timestamp(MULAI_UJI))]
    batas = (normal.groupby(["sku", "promotion_flag"])["units_sold"]
             .agg(q1=lambda s: s.quantile(0.25), q3=lambda s: s.quantile(0.75)))
    batas["batas_atas"] = batas["q3"] + IQR_KALI * (batas["q3"] - batas["q1"])
    df = df.merge(batas[["batas_atas"]], left_on=["sku", "promotion_flag"], right_index=True, how="left")
    df["outlier_dicapping"] = (df["units_sold"] > df["batas_atas"]).astype(int)
    df["units_sold"] = df["units_sold"].clip(upper=df["batas_atas"]).round().astype(int)  # tanpa batas -> tidak dipotong
    n_out = int(df["outlier_dicapping"].sum())
    n_out_promo = int(df.loc[df["outlier_dicapping"] == 1, "promotion_flag"].sum())
    catat(f"[5] Outlier di-capping (Q3 + {IQR_KALI:g} x IQR per SKU & status promo): {n_out} baris "
          f"({n_out_promo} di antaranya hari promo)")
    df = df.drop(columns="batas_atas")

    # ---------------------------------------------------------------- 6-7. agregasi + cek tanggal bolong
    harian = agregasi_harian(df)
    bolong_total = int(harian["tanggal_bolong"].sum())
    catat(f"[6] Agregasi: {len(harian):,} baris SKU-harian dari {harian['sku'].nunique()} SKU")
    catat(f"[7] Tanggal bolong per SKU: {bolong_total} (dibiarkan kosong, tidak diisi 0)")

    # ---------------------------------------------------------------- simpan
    baris = df.sort_values(["date", "sku"])
    baris["date"] = baris["date"].dt.strftime("%Y-%m-%d")
    harian["date"] = harian["date"].dt.strftime("%Y-%m-%d")
    p_baris = os.path.join(folder_hasil, "fmcg_bersih_baris.csv")
    p_harian = os.path.join(folder_hasil, "fmcg_bersih_sku_harian.csv")
    baris.to_csv(p_baris, index=False)
    harian.to_csv(p_harian, index=False)

    catat("")
    catat("=== SEBELUM vs SESUDAH ===")
    catat(f"Jumlah baris            : {awal:,} -> {len(baris):,} (per baris) / {len(harian):,} (per SKU-hari)")
    catat(f"Nilai negatif           : {int(negatif.sum())} -> 0")
    catat(f"Stockout bertanda       : 0 -> {int(df['stockout'].sum()):,}")
    catat(f"Maksimum units_sold     : {df['units_sold_asli'].max():.0f} -> {baris['units_sold'].max():.0f}")
    catat(f"Rata-rata per SKU-hari  : {harian['units_sold'].mean():.1f} unit")
    catat("")
    catat(f"File tersimpan:\n  {p_baris}\n  {p_harian}")
    with open(os.path.join(folder_hasil, "ringkasan_pembersihan.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print(f"  {os.path.join(folder_hasil, 'ringkasan_pembersihan.txt')}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Cara pakai: python bersihkan_data.py FMCG_2022_2024.csv")
    main(sys.argv[1])
