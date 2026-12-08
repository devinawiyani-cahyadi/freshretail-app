"""Uji model web v2 (GlobalModel di model.py) pada M5: semua 30.490 deret, deret mulai dari penjualan pertama
seperti daily_series() di web, fit pada semua data latih, ramal 28 hari. Cara pakai:
python uji_m5/uji_m5_model_web_v2.py folder_data_m5 folder_output [tag]"""
import os, sys, time, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import model as mw   # model.py aplikasi web v2, dipakai tanpa diubah
from m5_eval import Evaluator
data, outdir = sys.argv[1], sys.argv[2]; tag = sys.argv[3] if len(sys.argv) > 3 else "model_web_v2"
os.makedirs(outdir, exist_ok=True)
ev = Evaluator(data)
cal = pd.read_csv(f"{data}/calendar.csv")
dates = pd.to_datetime(cal.date)[:ev.train.shape[1]]
Y = ev.train.copy()
nz = np.argmax(Y != 0, axis=1)
for i, s in enumerate(nz):
    Y[i, :s] = np.nan
t0 = time.time()
P = mw.Panel(Y, dates)
g = mw.GlobalModel().fit(P)
t1 = time.time()
pred = g.forecast(P, P.end, 28)
t2 = time.time()
np.save(f"{outdir}/prediksi_{tag}.npy", pred.astype(np.float32))
s = ev.score(pred)
s["waktu_latih_detik"], s["waktu_ramal_detik"] = round(t1 - t0), round(t2 - t1)
s["rasio_total_ramalan_aktual"] = float(pred.sum() / ev.test.sum())
json.dump(s, open(f"{outdir}/hasil_wrmsse_{tag}.json", "w"), indent=1)
print(tag, "latih", round(t1 - t0), "s ramal", round(t2 - t1), "s WRMSSE", round(s["Avg"], 4), "L1", round(s["Level1"], 4),
      "L12", round(s["Level12"], 4), "rasio", round(s["rasio_total_ramalan_aktual"], 4), flush=True)
