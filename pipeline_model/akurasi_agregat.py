"""
akurasi_agregat.py - Akurasi (100% - WAPE) di level yang dipakai untuk keputusan stok.

Cara pakai (setelah latih_model.py):
    python akurasi_agregat.py hasil_model

Metrik resmi paper menilai prediksi HARIAN per TOKO-PRODUK. Keputusan stok sering dibuat di level yang lebih
kasar (total seminggu per produk, atau total per toko), di mana error acak antar hari/produk saling menutupi.
Skrip ini menghitung WAPE di 4 level, untuk minggu uji 26 Jun - 2 Jul 2024:
    1. Harian per toko-produk  (= metrik resmi paper)
    2. Total 7 hari per toko-produk
    3. Harian per toko          (semua produk di toko itu dijumlah)
    4. Total 7 hari per toko

Baris stockout: sama seperti evaluasi resmi, baris dengan stockout (stock_hour6_22_cnt > 0) DIBUANG SEBELUM
dijumlahkan, baik aktual maupun prediksinya. Alasannya: di hari stockout penjualan tersensor (lebih kecil dari
permintaan sebenarnya), jadi kalau ikut dijumlah, model yang meramal permintaan akan tampak "salah" padahal
yang salah datanya. Akibatnya total 7 hari = total hari-hari tanpa stockout saja (bukan permintaan seminggu penuh).
Level harian: WAPE dihitung per hari lalu dirata-rata 7 hari (seperti paper). Level 7 hari: satu WAPE.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

TARGET = "sale_amount"
LEVEL = ["Harian per toko-produk (metrik resmi)", "Total 7 hari per toko-produk", "Harian per toko",
         "Total 7 hari per toko"]


def wape(akt, pred):
    return np.abs(pred - akt).sum() / akt.sum() * 100


def hitung(u, kolom):
    u = u[u["stock_hour6_22_cnt"] == 0]
    hasil = {}
    hasil["Harian per toko-produk (metrik resmi)"] = np.mean([wape(s[TARGET], s[kolom]) for _, s in u.groupby("dt")])
    g = u.groupby(["store_id", "product_id"])[[TARGET, kolom]].sum()
    hasil["Total 7 hari per toko-produk"] = wape(g[TARGET], g[kolom])
    g = u.groupby(["dt", "store_id"])[[TARGET, kolom]].sum()
    hasil["Harian per toko"] = np.mean([wape(s[TARGET], s[kolom]) for _, s in g.groupby(level="dt")])
    g = u.groupby("store_id")[[TARGET, kolom]].sum()
    hasil["Total 7 hari per toko"] = wape(g[TARGET], g[kolom])
    return hasil


def main(folder_model):
    u = pd.read_parquet(os.path.join(folder_model, "prediksi_uji.parquet"))
    ens = json.load(open(os.path.join(folder_model, "ensemble.json"), encoding="utf-8"))["nama_ensemble"]
    model = [ens, "XGBoost", "SSA (kode resmi paper)", "Rata-rata 28 hari", "Seasonal Naive"]
    baris = []
    for m in [m for m in model if m in u.columns]:
        for level, w in hitung(u, m).items():
            baris.append({"Model": m, "Level": level, "WAPE (%)": w, "Akurasi (%)": 100 - w})
    t = pd.DataFrame(baris).round(2)
    t["Lolos >= 85%"] = np.where(t["Akurasi (%)"] >= 85, "ya", "tidak")
    t.to_csv(os.path.join(folder_model, "akurasi_agregat.csv"), index=False)
    tabel = t.pivot(index="Level", columns="Model", values="Akurasi (%)").loc[LEVEL]
    print("Akurasi (100 - WAPE, %) per level, minggu uji, baris tanpa stockout:")
    print(tabel.to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "hasil_model"))
