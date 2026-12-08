"""
buat_fitur.py - Tahap 1b: fitur historis untuk model prediksi.

Input : CSV per SKU per hari, yaitu hasil/fmcg_bersih_sku_harian.csv (output bersihkan_data.py)
        atau data_contoh/fmcg_sku_harian.csv (formatnya sama).
Cara pakai:
    python buat_fitur.py data_contoh/fmcg_sku_harian.csv

Output (folder "hasil"):
    fitur_sku_harian.csv          -> 1 baris per SKU per hari + fitur (siap dipakai melatih model)
    ringkasan_fitur.txt

PENTING (anti kebocoran data / data leakage):
    Semua fitur penjualan masa lalu hanya memakai data yang umurnya >= 7 hari.
    Jadi model bisa memprediksi 7 hari ke depan tanpa "mengintip" jawaban.
    Promo dan harga dianggap sudah diketahui sebelumnya (kalender promo direncanakan).
    harga_relatif dibandingkan dengan median harga MASA LALU saja.
    jumlah_baris, lead time, stok, dsb. baru diketahui setelah hari berjalan -> tidak dipakai (lihat konfig.py).
"""
import os
import sys

import numpy as np
import pandas as pd

from konfig import JEDA, pilih_fitur


def tambah_fitur(g, kunci):
    g = g.sort_values(kunci + ["date"]).reset_index(drop=True)
    grp = g.groupby(kunci, sort=False)["units_sold"]
    # 1) lag: penjualan 7, 14, 28 hari yang lalu
    for L in (7, 14, 28):
        g[f"lag_{L}"] = grp.shift(L)
    # 2) rolling: rata-rata & variasi penjualan dalam 7 / 28 hari, dihitung s/d 7 hari yang lalu
    geser = grp.shift(JEDA)
    for w in (7, 28):
        r = geser.groupby([g[k] for k in kunci]).rolling(w, min_periods=max(3, w // 2))
        g[f"rolling_mean_{w}"] = r.mean().reset_index(level=list(range(len(kunci))), drop=True)
        g[f"rolling_std_{w}"] = r.std().reset_index(level=list(range(len(kunci))), drop=True)
    g["lag_7_stockout"] = g.groupby(kunci, sort=False)["jumlah_stockout"].shift(JEDA)
    # 3) promo & harga (direncanakan, jadi boleh pakai nilai hari itu)
    g["ada_promo"] = (g["porsi_promo"] > 0).astype(int)
    # harga hari ini dibanding median harga masa lalu (s/d 7 hari lalu), bukan median seluruh periode
    hist = g.groupby(kunci, sort=False)["harga_rata"].transform(lambda s: s.shift(JEDA).expanding(min_periods=7).median())
    g["harga_relatif"] = g["harga_rata"] / hist
    # 4) kalender
    d = g["date"]
    g["hari_dalam_minggu"] = d.dt.day_of_week
    g["akhir_pekan"] = (d.dt.day_of_week >= 5).astype(int)
    g["tanggal"] = d.dt.day
    g["bulan"] = d.dt.month
    g["minggu_ke"] = d.dt.isocalendar().week.astype(int)
    g["musim_sin"] = np.sin(2 * np.pi * d.dt.day_of_year / 365.25)
    g["musim_cos"] = np.cos(2 * np.pi * d.dt.day_of_year / 365.25)
    g["hari_ke"] = (d - d.min()).dt.days   # tren waktu (day count)
    # 5) fitur tambahan: semuanya memakai data >= 7 hari lalu
    g["lag_21"] = grp.shift(21)
    g["mean_hari_sama"] = g[["lag_7", "lag_14", "lag_21", "lag_28"]].mean(axis=1)      # rata-rata hari yang sama 1-4 minggu lalu
    g = g.drop(columns="lag_21")
    g["rasio_lag7"] = g["lag_7"] / (g["rolling_mean_28"] + 1)
    return g


def main(path):
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hasil")
    os.makedirs(folder, exist_ok=True)
    df = pd.read_csv(path, parse_dates=["date"])
    log = ["=== RINGKASAN FITUR ==="]
    nama, kunci = "fitur_sku_harian.csv", ["sku"]
    g = tambah_fitur(df, kunci)
    n_total = len(g)
    siap = g.dropna(subset=["units_sold", "lag_28", "rolling_mean_28", "harga_relatif"]).copy()
    siap["date"] = siap["date"].dt.strftime("%Y-%m-%d")
    for c in siap.select_dtypes("float").columns:
        siap[c] = siap[c].round(4)
    siap.to_csv(os.path.join(folder, nama), index=False)
    log.append(f"{nama}: {len(siap):,} baris siap latih (dari {n_total:,}; "
               f"{n_total - len(siap):,} baris awal/bolong dibuang karena fiturnya belum lengkap), "
               f"{g.groupby(kunci).ngroups} seri, {int(g['tanggal_bolong'].sum())} tanggal bolong")
    log.append("Kolom target: units_sold")
    log.append("Kolom fitur: " + ", ".join(pilih_fitur(siap)))
    print("\n".join(log))
    with open(os.path.join(folder, "ringkasan_fitur.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Cara pakai: python buat_fitur.py data_contoh/fmcg_sku_harian.csv")
    main(sys.argv[1])
