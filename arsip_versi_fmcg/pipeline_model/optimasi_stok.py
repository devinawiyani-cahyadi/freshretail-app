"""
optimasi_stok.py - Tahap 4: optimasi stok + simulasi stockout & overstock.

Input :
    hasil_model/prediksi_walkforward.csv   (output latih_model.py: aktual + prediksi tiap model, Jul-Des 2024,
                                            termasuk kolom <model>_lt3 = prediksi total 3 hari ke depan)
    hasil/fitur_sku_harian.csv             (untuk harga & data latih sebelum Juli 2024)
Cara pakai:
    python optimasi_stok.py hasil_model/prediksi_walkforward.csv hasil/fitur_sku_harian.csv

Kebijakan yang dibandingkan (semua memakai Reorder Point + EOQ, review harian):
    A0. Aturan lama : rata-rata 28 hari + SS statis TANPA variasi lead time (rumus lama, hanya pembanding)
    A.  Baseline adil: rata-rata 28 hari + SS statis + variasi lead time   <- dasar perbandingan
    A3. Rata-rata 28 hari + SS dinamis
    B.  CatBoost + SS statis (adil, sama seperti A)
    C.  CatBoost + SS dinamis dari error prediksi 28 hari terakhir + variasi lead time   <- usulan proyek

Rumus:
    SS statis lama        SS = z * sigma_latih * sqrt(L)
    SS statis (adil)      SS = z * sqrt( L * sigma_latih^2 + d_latih^2 * sigma_L^2 )
    SS dinamis            SS_t = z * sqrt( L * sigma_error_t^2 + d_t^2 * sigma_L^2 )
    Reorder point         ROP_t = prediksi permintaan selama lead time (<model>_lt3) + SS_t
    EOQ                   Q* = sqrt( 2 * D * S / H )
Lead time acak 1-5 hari, diulang dengan 10 seed. Dalam satu seed, semua kebijakan memakai urutan lead time
yang sama (common random numbers), jadi selisih biaya berasal dari kebijakan, bukan dari keberuntungan.
Asumsi biaya (bisa diubah di bawah): biaya pesan S, biaya simpan 25%/tahun dari harga, kehilangan margin saat stockout.
Karena margin stockout hanya tebakan, sensitivitas_biaya.csv mengulang perbandingan untuk margin 10%, 30%, 50%.
"""
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from konfig import L_RATA

Z = 1.645                 # target service level 95%
BIAYA_PESAN = 50.0        # S: biaya sekali pesan (satuan mata uang data)
BIAYA_SIMPAN_TAHUN = 0.25 # H: 25% dari harga per unit per tahun
MARGIN_HILANG = 0.30      # kerugian per unit yang tidak terlayani = 30% dari harga
MARGIN_SENSITIVITAS = (0.10, 0.30, 0.50)
LEAD_TIMES = [1, 2, 3, 4, 5]  # lead time pengiriman (hari) di data: delivery_days 1-5, merata
JENDELA_ERROR = 28
SEED = 42
N_SEED = 10
L = L_RATA
SIGMA_L = float(np.std(LEAD_TIMES))
assert L == np.mean(LEAD_TIMES), "konfig.L_RATA harus sama dengan rata-rata LEAD_TIMES"

BASE_KEY = "A. Baseline adil (MA-28 + SS statis + variasi lead time)"
KEBIJAKAN = {"A0. Aturan lama (MA-28 + SS statis tanpa variasi lead time)": ("Rata-rata 28 hari", "statis_lama"),
             BASE_KEY: ("Rata-rata 28 hari", "statis"),
             "A3. MA-28 + SS dinamis": ("Rata-rata 28 hari", "dinamis"),
             "B. CatBoost + SS statis (adil)": ("CatBoost", "statis"),
             "C. CatBoost + SS dinamis (usulan)": ("CatBoost", "dinamis")}
KEBIJAKAN_SENSITIVITAS = [BASE_KEY, "A3. MA-28 + SS dinamis", "C. CatBoost + SS dinamis (usulan)"]


def simulasi(df_sku, prediksi, ss_mode, harga, std_latih, d_latih, lt_seq, z=Z, margin=MARGIN_HILANG):
    y = df_sku["units_sold"].to_numpy(float)
    f = df_sku[prediksi].to_numpy(float)
    kol_lt = f"{prediksi}_lt3"
    if kol_lt not in df_sku.columns:
        raise KeyError(f"Kolom '{kol_lt}' tidak ada di file prediksi. Jalankan ulang latih_model.py "
                       f"(versi baru menyimpan prediksi total {L} hari ke depan per blok).")
    f_lt = df_sku[kol_lt].to_numpy(float)   # prediksi total L hari ke depan dari model blok yang sama
    n = len(y)
    H_hari = BIAYA_SIMPAN_TAHUN * harga / 365
    eoq = np.sqrt(2 * d_latih * 365 * BIAYA_PESAN / (BIAYA_SIMPAN_TAHUN * harga))
    if ss_mode == "statis_lama":
        ss_statis = z * std_latih * np.sqrt(L)
    elif ss_mode == "statis":
        ss_statis = z * np.sqrt(L * std_latih ** 2 + d_latih ** 2 * SIGMA_L ** 2)
    elif ss_mode != "dinamis":
        raise ValueError(f"ss_mode tidak dikenal: {ss_mode}")

    stok = d_latih * 7.0           # stok awal = 1 minggu permintaan, sama untuk semua kebijakan
    pesanan = []                   # (hari_tiba, jumlah)
    rec = {"stok_awal_hari": [], "hilang": [], "ss": [], "rop": []}
    n_pesan = 0
    for t in range(n):
        tiba = sum(q for h, q in pesanan if h == t)
        pesanan = [(h, q) for h, q in pesanan if h != t]
        stok += tiba
        rec["stok_awal_hari"].append(stok)
        terjual = min(stok, y[t])
        rec["hilang"].append(y[t] - terjual)
        stok -= terjual
        # ---- keputusan pesan di akhir hari t (hanya pakai info s/d hari t)
        d_lt = float(f_lt[t])
        if ss_mode == "dinamis":
            err = (y[max(0, t - JENDELA_ERROR + 1):t + 1] - f[max(0, t - JENDELA_ERROR + 1):t + 1])
            sig_e = np.std(err, ddof=1) if len(err) >= 7 else std_latih
            d_hari = d_lt / L
            ss = z * np.sqrt(L * sig_e ** 2 + d_hari ** 2 * SIGMA_L ** 2)
        else:
            ss = ss_statis
        rop = d_lt + ss
        rec["ss"].append(ss)
        rec["rop"].append(rop)
        posisi = stok + sum(q for _, q in pesanan)
        if posisi <= rop:
            q = max(eoq, rop - posisi + f[t])
            pesanan.append((t + 1 + int(lt_seq[t]), q))
            n_pesan += 1
    stok_awal = np.array(rec["stok_awal_hari"])
    hilang = np.array(rec["hilang"])
    biaya_simpan = float(np.sum(np.maximum(stok_awal - (y - hilang), 0) * H_hari))
    return {
        "Service level / fill rate (%)": (1 - hilang.sum() / y.sum()) * 100,
        "Hari stockout": int((hilang > 0).sum()),
        "Unit hilang (tak terlayani)": float(hilang.sum()),
        "Rata-rata stok (unit)": float(stok_awal.mean()),
        "Hari persediaan (overstock)": float(stok_awal.mean() / max(y.mean(), 1e-9)),
        "Jumlah pesanan": n_pesan,
        "EOQ (unit)": float(eoq),
        "Rata-rata safety stock": float(np.mean(rec["ss"])),
        "Biaya simpan": biaya_simpan,
        "Biaya pesan": n_pesan * BIAYA_PESAN,
        "Biaya stockout": float(hilang.sum() * margin * harga),
    }, rec


def main(path_pred, path_fitur):
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hasil_stok")
    os.makedirs(folder, exist_ok=True)
    pred = pd.read_csv(path_pred, parse_dates=["date"]).sort_values(["sku", "date"])
    fit = pd.read_csv(path_fitur, parse_dates=["date"])
    latih = fit[fit["date"] < pred["date"].min()]
    harga = latih.groupby("sku")["harga_rata"].median()   # harga dari periode latih saja
    std_latih = latih[latih["date"] >= latih["date"].max() - pd.Timedelta(days=90)].groupby("sku")["units_sold"].std()
    d_latih = latih[latih["date"] >= latih["date"].max() - pd.Timedelta(days=90)].groupby("sku")["units_sold"].mean()

    grup = [(sku, g.reset_index(drop=True)) for sku, g in pred.groupby("sku")]

    def jalankan(daftar, margin):
        """Semua (seed, SKU, kebijakan); lead time memakai common random numbers per (seed, SKU)."""
        baris, contoh = [], {}
        for s in range(N_SEED):
            for i, (sku, g) in enumerate(grup):
                lt_seq = np.random.default_rng(SEED + 1000 * s + i).choice(LEAD_TIMES, size=len(g))
                for nama in daftar:
                    kol, mode = KEBIJAKAN[nama]
                    r, rec = simulasi(g, kol, mode, harga[sku], std_latih[sku], d_latih[sku], lt_seq, margin=margin)
                    baris.append({"seed": s, "sku": sku, "Kebijakan": nama, **r})
                    if s == 0 and i == 0:
                        contoh[nama] = (g["date"].to_numpy(), rec)
        hasil = pd.DataFrame(baris)
        hasil["Total biaya"] = hasil[["Biaya simpan", "Biaya pesan", "Biaya stockout"]].sum(axis=1)
        return hasil, contoh

    total_permintaan = pred["units_sold"].sum()
    semua, contoh = jalankan(list(KEBIJAKAN), MARGIN_HILANG)
    per_sku = semua.drop(columns="seed").groupby(["sku", "Kebijakan"], sort=False).mean().reset_index()
    per_sku.round(2).to_csv(os.path.join(folder, "simulasi_per_sku.csv"), index=False)

    # ringkasan 30 SKU per seed, lalu dirata-rata antar seed
    per_seed = semua.groupby(["seed", "Kebijakan"]).agg(
        **{"Hari stockout (total 30 SKU)": ("Hari stockout", "sum"),
           "Unit hilang": ("Unit hilang (tak terlayani)", "sum"),
           "Rata-rata stok per SKU": ("Rata-rata stok (unit)", "mean"),
           "Hari persediaan": ("Hari persediaan (overstock)", "mean"),
           "Jumlah pesanan": ("Jumlah pesanan", "sum"),
           "Rata-rata safety stock": ("Rata-rata safety stock", "mean"),
           "Biaya simpan": ("Biaya simpan", "sum"), "Biaya pesan": ("Biaya pesan", "sum"),
           "Biaya stockout": ("Biaya stockout", "sum"), "Total biaya": ("Total biaya", "sum")})
    per_seed.insert(0, "Service level (%)", (1 - per_seed["Unit hilang"] / total_permintaan) * 100)
    ring = per_seed.groupby("Kebijakan").mean().reindex(list(KEBIJAKAN))
    ring.insert(ring.columns.get_loc("Total biaya") + 1, "Total biaya (sd)",
                per_seed["Total biaya"].groupby("Kebijakan").std(ddof=1))
    base = ring.loc[BASE_KEY]
    ring["Perubahan biaya vs A (%)"] = (ring["Total biaya"] / base["Total biaya"] - 1) * 100
    ring["Perubahan stok vs A (%)"] = (ring["Rata-rata stok per SKU"] / base["Rata-rata stok per SKU"] - 1) * 100
    # selisih biaya vs A per seed (berpasangan karena lead time sama), untuk melihat apakah bedanya nyata
    tot = per_seed["Total biaya"].unstack("Kebijakan")
    selisih = tot.sub(tot[BASE_KEY], axis=0)
    ring["Selisih vs A per seed (sd)"] = selisih.std(ddof=1)
    ring = ring.round(2)
    ring.index.name = "Kebijakan"
    ring.to_csv(os.path.join(folder, "ringkasan_kebijakan_stok.csv"))

    # sensitivitas: margin stockout 10% / 30% / 50%. Margin tidak mengubah keputusan pesan (hanya biaya),
    # jadi cukup hitung ulang biaya stockout dari simulasi yang sama (seed & lead time sama).
    sub = semua[semua["Kebijakan"].isin(KEBIJAKAN_SENSITIVITAS)].copy()
    sub["harga"] = sub["sku"].map(harga)
    sens = []
    for m in MARGIN_SENSITIVITAS:
        sub["biaya"] = sub["Biaya simpan"] + sub["Biaya pesan"] + sub["Unit hilang (tak terlayani)"] * m * sub["harga"]
        r = sub.groupby(["seed", "Kebijakan"]).agg(hilang=("Unit hilang (tak terlayani)", "sum"),
                                                   stok=("Rata-rata stok (unit)", "mean"),
                                                   biaya=("biaya", "sum")).groupby("Kebijakan").mean()
        for nama in KEBIJAKAN_SENSITIVITAS:
            sens.append({"Margin stockout (%)": round(m * 100),
                         "Kebijakan": nama,
                         "Service level (%)": (1 - r.loc[nama, "hilang"] / total_permintaan) * 100,
                         "Rata-rata stok per SKU": r.loc[nama, "stok"],
                         "Total biaya": r.loc[nama, "biaya"],
                         "Perubahan biaya vs A (%)": (r.loc[nama, "biaya"] / r.loc[BASE_KEY, "biaya"] - 1) * 100})
    sens = pd.DataFrame(sens).round(2)
    sens.to_csv(os.path.join(folder, "sensitivitas_biaya.csv"), index=False)

    # grafik contoh 1 SKU (seed 0): baseline adil A vs usulan C
    pilih = [BASE_KEY, "C. CatBoost + SS dinamis (usulan)"]
    fig, ax = plt.subplots(len(pilih), 1, figsize=(11, 6), sharex=True)
    for a, nama in zip(ax, pilih):
        tgl, rec = contoh[nama]
        a.plot(tgl, rec["stok_awal_hari"], label="Stok", lw=1.2)
        a.plot(tgl, rec["rop"], label="Reorder point", lw=1, ls="--")
        a.plot(tgl, rec["ss"], label="Safety stock", lw=1, ls=":")
        h = np.array(rec["hilang"])
        a.scatter(tgl[h > 0], np.zeros((h > 0).sum()), color="red", s=12, label="Stockout", zorder=3)
        a.set_title(nama, fontsize=10)
        a.legend(fontsize=7, loc="upper right")
    fig.suptitle(f"Simulasi stok SKU {grup[0][0]} (Jul-Des 2024, seed 0)")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "simulasi_stok_contoh.png"), dpi=130)

    teks = ["=== SIMULASI STOK 30 SKU, Jul-Des 2024 (target service level 95%) ===",
            f"Asumsi: biaya pesan {BIAYA_PESAN:g}/pesanan, biaya simpan {BIAYA_SIMPAN_TAHUN:.0%}/tahun dari harga, "
            f"kerugian stockout {MARGIN_HILANG:.0%} dari harga, lead time acak 1-5 hari, rata-rata {N_SEED} seed",
            ring.T.to_string(), "", "=== SENSITIVITAS MARGIN STOCKOUT ===", sens.to_string(index=False)]
    print("\n".join(teks))
    with open(os.path.join(folder, "ringkasan_stok.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(teks) + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("Cara pakai: python optimasi_stok.py hasil_model/prediksi_walkforward.csv hasil/fitur_sku_harian.csv")
    main(sys.argv[1], sys.argv[2])
