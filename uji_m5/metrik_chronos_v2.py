"""metrik_chronos.py - MASE dan WQL ala paper Chronos (Ansari dkk., 2024) untuk model web dan Seasonal Naive,
jendela uji resmi M5 (28 hari terakhir, d_1942-d_1969). MASE musiman m=1 (default GluonTS untuk data harian),
dirata-rata per deret. Untuk ramalan titik, WQL = WAPE = sum|galat| / sum|aktual|.
Karena data HF autogluon/chronos_datasets tidak bisa diunduh dari server, skala MASE dihitung dua cara
(riwayat sejak penjualan pertama, dan sejak produk punya harga) dan yang dibandingkan adalah skor RELATIF
terhadap Seasonal Naive, sama seperti cara paper Chronos merangkum hasil.
Cara pakai: python metrik_chronos_v2.py folder_data_m5 folder_output prediksi_model_web_lama.npy"""
import sys, json, numpy as np, pandas as pd
data, out, old = sys.argv[1], sys.argv[2], sys.argv[3]
ids = pd.read_csv(f"{data}/sales_train_evaluation.csv", usecols=["item_id", "store_id"])
tr = pd.read_csv(f"{data}/sales_train_evaluation.csv").filter(like="d_").values.astype(float)
act = pd.read_csv(f"{data}/sales_test_evaluation.csv").filter(like="d_").values.astype(float)
cal = pd.read_csv(f"{data}/calendar.csv")
pr = pd.read_csv(f"{data}/sell_prices.csv", usecols=["item_id", "store_id", "wm_yr_wk"])
fw = pr.groupby(["item_id", "store_id"]).wm_yr_wk.min().reindex(pd.MultiIndex.from_frame(ids)).values
wk = cal.wm_yr_wk.values
mulai = {"sejak penjualan pertama": np.array([np.argmax(p != 0) for p in tr]),
         "sejak ada harga": np.array([np.argmax(wk >= w) for w in fw])}
model = {"Model web v2 (global LightGBM)": np.load(f"{out}/prediksi_model_web_v2.npy").astype(float),
         "Model web lama": np.load(f"{old}").astype(float),
         "Seasonal Naive": np.tile(tr[:, -7:], 4), "Naive": np.repeat(tr[:, -1:], 28, 1)}
hasil = {}
for k, s0 in mulai.items():
    sc = np.array([np.mean(np.abs(np.diff(p[s:]))) for p, s in zip(tr, s0)])
    for nm, f in model.items():
        mase = np.mean(np.abs(act - f).mean(1) / sc)
        hasil.setdefault(nm, {})[f"MASE ({k})"] = float(mase)
for nm, f in model.items():
    hasil[nm]["WQL (=WAPE)"] = float(np.abs(act - f).sum() / act.sum())
for nm in model:
    for key in list(hasil[nm]):
        hasil[nm][key + " relatif sNaive"] = hasil[nm][key] / hasil["Seasonal Naive"][key]
json.dump(hasil, open(f"{out}/hasil_mase_wql_v2.json", "w"), indent=1)
print(json.dumps(hasil, indent=1))
