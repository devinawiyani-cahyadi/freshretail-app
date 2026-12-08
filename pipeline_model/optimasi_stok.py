"""
optimasi_stok.py - Tahap 5: dari prediksi ke keputusan pesan stok produk segar (simulasi).

Input : hasil_model/prediksi_harian_h1.csv   (prediksi 1 hari ke depan, digulir harian, dari latih_model.py)
Cara pakai:
    python optimasi_stok.py hasil_model/prediksi_harian_h1.csv

Asumsi (produk segar, disederhanakan):
    - Pesanan dibuat sore hari t-1 dan datang pagi hari t (lead time 1 hari), jadi yang dibutuhkan
      adalah prediksi 1 hari ke depan. Prediksi memakai model hari ke-1 (latih s/d 25 Jun 2024) yang
      digulir: untuk hari t hanya dipakai penjualan s/d hari t-1.
    - Umur simpan 1 hari: sisa stok di akhir hari dibuang (waste).
    - Permintaan = sale_amount pada hari TANPA stockout. Hari dengan stockout tidak disimulasikan karena
      permintaan sebenarnya tidak diketahui (data tersensor), sama dengan aturan evaluasi paper.
    - Harga tidak ada di dataset (sale_amount dinormalisasi), jadi biaya dihitung RELATIF per 1 unit harga jual:
      kerugian kekurangan per unit = margin (keuntungan hilang), kerugian sisa per unit = 1 - margin (harga beli
      yang terbuang). Margin dasar 30%; tabel sensitivitas memakai 10%, 30%, 50%.
    - Safety stock = z x sigma, sigma = RMSE error 1-hari-ke-depan metode itu sendiri di minggu VALIDASI
      (19-25 Jun) per seri, jadi tidak memakai data minggu uji.

Kebijakan yang dibandingkan (minggu uji 26 Jun - 2 Jul 2024):
    A. Rata-rata 28 hari + safety stock (target layanan 95%)          -> baseline
    A*. Rata-rata 28 hari + jumlah optimal newsvendor (kuantil = margin)
    B. Model ML tanpa safety stock (pesan = prediksi)
    C. Model ML + safety stock (target layanan 95%)                     -> usulan (layanan)
    D. Model ML + jumlah optimal newsvendor (kuantil = margin)          -> usulan (biaya)
Signifikansi: interval kepercayaan 95% selisih biaya C vs A dan D vs A* dengan bootstrap per seri.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MARGIN = 0.30
LAYANAN = 0.95
K = ["store_id", "product_id"]


def sigma_validasi(val, kolom):
    """RMSE error per seri di minggu validasi (hari tanpa stockout); seri dengan < 3 hari pakai rasio global."""
    v = val[val["stock_hour6_22_cnt"] == 0].copy()
    v["e2"] = (v[kolom] - v["sale_amount"]) ** 2
    g = v.groupby(K).agg(n=("e2", "size"), mse=("e2", "mean"), rata=("sale_amount", "mean"))
    g["sigma"] = np.sqrt(g["mse"])
    rasio = float(np.median(g.loc[g["n"] >= 3, "sigma"] / (g.loc[g["n"] >= 3, "rata"] + 0.05)))
    g.loc[g["n"] < 3, "sigma"] = rasio * (g.loc[g["n"] < 3, "rata"] + 0.05)
    return g["sigma"].rename(f"sigma_{kolom}"), rasio


def simulasi(df, q, margin):
    d = df["sale_amount"].to_numpy(); q = np.clip(q, 0, None)
    kurang = np.clip(d - q, 0, None); sisa = np.clip(q - d, 0, None)
    return kurang, sisa, margin * kurang + (1 - margin) * sisa


def ringkas(df, q, margin, nama):
    kurang, sisa, biaya = simulasi(df, q, margin)
    d = df["sale_amount"].to_numpy()
    return {"Kebijakan": nama,
            "Fill rate (%)": 100 * (1 - kurang.sum() / d.sum()),
            "Hari kekurangan (%)": 100 * (kurang > 1e-9).mean(),
            "Waste (% permintaan)": 100 * sisa.sum() / d.sum(),
            "Rata-rata pesanan per seri-hari": float(np.mean(q)),
            "Total biaya (relatif)": float(biaya.sum())}, biaya


def kebijakan(df, margin):
    z95, zopt = norm.ppf(LAYANAN), norm.ppf(margin)
    return {
        "A. Rata-rata 28 hari + safety stock 95%": df["Rata-rata 28 hari"] + z95 * df["sigma_Rata-rata 28 hari"],
        "A*. Rata-rata 28 hari + newsvendor": df["Rata-rata 28 hari"] + zopt * df["sigma_Rata-rata 28 hari"],
        "B. Model ML tanpa safety stock": df["Model ML"],
        "C. Model ML + safety stock 95% (usulan layanan)": df["Model ML"] + z95 * df["sigma_Model ML"],
        "D. Model ML + newsvendor (usulan biaya)": df["Model ML"] + zopt * df["sigma_Model ML"],
    }


def bootstrap_selisih(df, b1, b0, n=1000, seed=42):
    """IK 95% selisih total biaya (b1 - b0) dalam % dari b0, resampling seri."""
    t = pd.DataFrame({"s": df["seri"].to_numpy(), "b1": b1, "b0": b0}).groupby("s")[["b1", "b0"]].sum().to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(t), size=(n, len(t)))
    pct = (t[idx, 0].sum(1) - t[idx, 1].sum(1)) / t[idx, 1].sum(1) * 100
    return np.percentile(pct, [2.5, 97.5])


def main(path):
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hasil_stok")
    os.makedirs(folder, exist_ok=True)
    p = pd.read_csv(path)
    val, uji = p[p["periode"] == "validasi"].copy(), p[p["periode"] == "uji"].copy()
    info = []
    for kol in ("Model ML", "Rata-rata 28 hari"):
        s, rasio = sigma_validasi(val, kol)
        uji = uji.merge(s, left_on=K, right_index=True, how="left")
        uji[f"sigma_{kol}"] = uji[f"sigma_{kol}"].fillna(rasio * (uji[kol] + 0.05))
        info.append(f"sigma {kol}: median {uji[f'sigma_{kol}'].median():.3f}")
    df = uji[uji["stock_hour6_22_cnt"] == 0].reset_index(drop=True)   # permintaan teramati
    df["seri"] = df["store_id"].astype(str) + "-" + df["product_id"].astype(str)

    # ---- ringkasan pada margin dasar
    baris, biaya = [], {}
    for nama, q in kebijakan(df, MARGIN).items():
        r, b = ringkas(df, q.to_numpy(), MARGIN, nama); baris.append(r); biaya[nama[:2].strip(". ")] = b
    t = pd.DataFrame(baris)
    a = t.loc[t["Kebijakan"].str.startswith("A."), "Total biaya (relatif)"].iloc[0]
    t["Perubahan biaya vs A (%)"] = (t["Total biaya (relatif)"] / a - 1) * 100
    ik_c = bootstrap_selisih(df, biaya["C"], biaya["A"]); ik_d = bootstrap_selisih(df, biaya["D"], biaya["A*"])
    t["IK 95% selisih biaya"] = ""
    t.loc[t["Kebijakan"].str.startswith("C."), "IK 95% selisih biaya"] = f"vs A: {ik_c[0]:+.1f}% s/d {ik_c[1]:+.1f}%"
    t.loc[t["Kebijakan"].str.startswith("D."), "IK 95% selisih biaya"] = f"vs A*: {ik_d[0]:+.1f}% s/d {ik_d[1]:+.1f}%"
    t.round(2).to_csv(os.path.join(folder, "ringkasan_kebijakan_stok.csv"), index=False)

    # ---- sensitivitas margin
    sens = []
    for m in (0.10, 0.30, 0.50):
        kb = kebijakan(df, m); hasil = {}
        for nama in ("A. Rata-rata 28 hari + safety stock 95%", "A*. Rata-rata 28 hari + newsvendor",
                     "C. Model ML + safety stock 95% (usulan layanan)", "D. Model ML + newsvendor (usulan biaya)"):
            r, _ = ringkas(df, kb[nama].to_numpy(), m, nama); hasil[nama] = r
        a = hasil["A. Rata-rata 28 hari + safety stock 95%"]["Total biaya (relatif)"]
        for nama, r in hasil.items():
            sens.append({"Margin (%)": int(m * 100), "Kebijakan": nama, "Fill rate (%)": r["Fill rate (%)"],
                         "Waste (% permintaan)": r["Waste (% permintaan)"], "Total biaya (relatif)": r["Total biaya (relatif)"],
                         "Biaya vs A (%)": (r["Total biaya (relatif)"] / a - 1) * 100})
    sens = pd.DataFrame(sens).round(2)
    sens.to_csv(os.path.join(folder, "sensitivitas_biaya.csv"), index=False)

    # ---- per seri (20 seri terlaris) untuk tabel aplikasi
    kb = kebijakan(df, MARGIN)
    for kode, nama in (("A", "A. Rata-rata 28 hari + safety stock 95%"), ("C", "C. Model ML + safety stock 95% (usulan layanan)"),
                       ("D", "D. Model ML + newsvendor (usulan biaya)")):
        df[f"pesan_{kode}"] = np.clip(kb[nama].to_numpy(), 0, None)
        df[f"biaya_{kode}"] = simulasi(df, df[f"pesan_{kode}"].to_numpy(), MARGIN)[2]
    per = df.groupby("seri").agg(permintaan=("sale_amount", "sum"), biaya_A=("biaya_A", "sum"), biaya_C=("biaya_C", "sum"),
                                 biaya_D=("biaya_D", "sum")).sort_values("permintaan", ascending=False)
    per.head(200).round(3).reset_index().to_csv(os.path.join(folder, "simulasi_per_sku.csv"), index=False)

    # ---- grafik contoh: seri terlaris
    s = per.index[0]; g = df[df["seri"] == s].sort_values("dt")
    plt.figure(figsize=(9, 4))
    plt.plot(g["dt"], g["sale_amount"], "k-o", label="Permintaan (penjualan, hari tanpa stockout)")
    plt.plot(g["dt"], g["pesan_A"], "--s", label="Pesanan A (rata-rata 28 hari + SS 95%)")
    plt.plot(g["dt"], g["pesan_C"], "-^", label="Pesanan C (Model ML + SS 95%)")
    plt.plot(g["dt"], g["pesan_D"], ":d", label="Pesanan D (Model ML newsvendor)")
    plt.title(f"Simulasi pesanan harian seri {s} (toko-produk), minggu uji")
    plt.ylabel("sale_amount (dinormalisasi)"); plt.xticks(rotation=30); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(folder, "simulasi_stok_contoh.png"), dpi=130); plt.close("all")

    teks = [f"Simulasi pesanan harian produk segar, minggu uji, {df['seri'].nunique():,} seri, {len(df):,} seri-hari tanpa stockout",
            f"Margin dasar {MARGIN:.0%}: kekurangan = {MARGIN} per unit, sisa (waste) = {1 - MARGIN} per unit"] + info + [
            t.round(2).to_string(index=False), "", "Sensitivitas margin:", sens.to_string(index=False)]
    print("\n".join(teks))
    open(os.path.join(folder, "ringkasan_stok.txt"), "w", encoding="utf-8").write("\n".join(teks) + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Cara pakai: python optimasi_stok.py hasil_model/prediksi_harian_h1.csv")
    main(sys.argv[1])
