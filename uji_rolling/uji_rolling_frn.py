"""Uji model web (model.py) pada FreshRetailNet-50K: ramal sekali 7 hari vs ramal 1 hari ke depan (rolling).

Minggu uji sama dengan paper: 26 Jun - 2 Jul 2024 (asal 25 Jun). Model hanya dilatih sampai 25 Jun.
- sekali 7 hari: semua 7 hari diramal sekali dari 25 Jun.
- rolling      : hari ke-k diramal dari data aktual sampai hari k-1 (model tidak dilatih ulang, tidak ada kebocoran).
- pembanding   : Seasonal Naive (hari yang sama minggu lalu) dan rata-rata 28 hari, dihitung pada seri dan hari yang sama.
Aturan nilai = aturan paper: hari stockout (stock_hour6_22_cnt > 0) tidak dinilai karena penjualannya tersensor.
Keluaran: hasil_model/rolling_per_hari.csv dan hasil_model/rolling_ringkasan.csv

Pakai:  python uji_rolling/uji_rolling_frn.py [data.parquet]      (default data_contoh/frn_contoh.parquet, 2.000 seri)
"""
import os, sys
import numpy as np, pandas as pd

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AKAR)
import model as M

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(AKAR, "data_contoh", "frn_contoh.parquet")
d = pd.read_parquet(path, columns=["store_id", "product_id", "dt", "sale_amount", "stock_hour6_22_cnt"])
d["p"] = "T" + d.store_id.astype(str) + "-P" + d.product_id.astype(str)
semua = {p: g.set_index(pd.to_datetime(g.dt)).sale_amount.astype(float).sort_index() for p, g in d.groupby("p")}
names = list(semua)
P = M.Panel.from_dict(semua)
so = d.pivot(index="p", columns="dt", values="stock_hour6_22_cnt").loc[names]
tgl = pd.to_datetime(sorted(d.dt.unique()))
asal = list(tgl).index(pd.Timestamp("2024-06-25"))
n, H = len(names), 7

gm = M.GlobalModel().fit(P, np.full(n, asal))
A = P.Y[:, asal + 1:asal + 1 + H]
ok = so.iloc[:, asal + 1:asal + 1 + H].values == 0            # hari tanpa stockout
Pe = M.Panel(P.Y.copy(), P.dates)
statis = gm.forecast(Pe, np.full(n, asal), H)
ii = np.repeat(np.arange(n), H)
tt = np.tile(np.arange(asal + 1, asal + 1 + H), n)
rolling = gm._pred(1, M.features(P, ii, tt, 1)).reshape(n, H)   # fitur hanya dari data <= t-1
naive = P.Y[:, asal + 1 - 7:asal + 1]                            # hari yang sama minggu lalu
rata28 = np.repeat(P.Y[:, asal - 27:asal + 1].mean(1, keepdims=True), H, 1)

hari = tgl[asal + 1:asal + 1 + H]
tot = lambda X: np.where(ok, X, 0).sum(0)
per_hari = pd.DataFrame({"tanggal": hari.strftime("%Y-%m-%d"), "aktual": tot(A).round(2),
                         "prediksi_sekali_7hari": tot(statis).round(2), "prediksi_rolling_1hari": tot(rolling).round(2),
                         "prediksi_seasonal_naive": tot(naive).round(2)})
for k, c in (("sekali", "prediksi_sekali_7hari"), ("rolling", "prediksi_rolling_1hari"), ("naive", "prediksi_seasonal_naive")):
    per_hari[f"selisih_{k}_%"] = ((per_hari[c] / per_hari.aktual - 1) * 100).round(1)

def ringkas(nama, Pr):
    sel = tot(Pr) / tot(A) - 1
    return {"cara": nama, "jumlah_seri": n, "hari_dinilai": int(ok.sum()),
            "WAPE per toko-produk per hari (%)": round(np.abs(A - Pr)[ok].sum() / A[ok].sum() * 100, 2),
            "WAPE total semua produk per hari (%)": round(np.abs(tot(A) - tot(Pr)).sum() / tot(A).sum() * 100, 2),
            "selisih total 7 hari (%)": round((tot(Pr).sum() / tot(A).sum() - 1) * 100, 2),
            "selisih terburuk 1 hari, total (%)": round(sel[np.abs(sel).argmax()] * 100, 1)}
rs = pd.DataFrame([ringkas("Model web: rolling 1 hari ke depan", rolling), ringkas("Model web: sekali ramal 7 hari", statis),
                   ringkas("Seasonal Naive", naive), ringkas("Rata-rata 28 hari", rata28)])
out = os.path.join(AKAR, "hasil_model")
per_hari.to_csv(os.path.join(out, "rolling_per_hari.csv"), index=False)
rs.to_csv(os.path.join(out, "rolling_ringkasan.csv"), index=False)
print(per_hari.to_string(index=False)); print(); print(rs.to_string(index=False))
