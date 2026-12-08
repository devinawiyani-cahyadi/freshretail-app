"""Uji gaya web: kelompok acak 30 produk (seperti satu upload CSV), holdout 20% hari terakhir tiap produk
(sama dengan train_and_evaluate di aplikasi). Bandingkan model web v2, model web lama, ES mingguan, sNaive.
Cara pakai: python uji_m5/uji_gaya_web_m5_30produk.py jumlah_kelompok folder_aplikasi_lama folder_data_m5"""
import sys, numpy as np, pandas as pd
import os
APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, APP); import model as new
import importlib.util as iu
spec = iu.spec_from_file_location("model_lama", os.path.join(sys.argv[2], "model.py")); old = iu.module_from_spec(spec); spec.loader.exec_module(old)
D = sys.argv[3]
tr = pd.read_csv(f"{D}/sales_train_evaluation.csv")
Y = tr.filter(like="d_").values[:, -730:].astype(float)
dates = pd.date_range(end="2016-05-22", periods=730)
rng = np.random.default_rng(1); G = int(sys.argv[1]); OLD = True
acc = {}
for g in range(G):
    pick = rng.choice(len(Y), 30, replace=False)
    semua = {}
    for i in pick:
        y = Y[i]; nz = np.argmax(y != 0) if (y != 0).any() else 0
        if len(y) - nz >= 14: semua[str(i)] = pd.Series(y[nz:], index=dates[nz:])
    new.clear_cache()
    for k, s in semua.items():
        _, m = new.train_and_evaluate(s, cache_key=k, semua=semua)
        n = new._test_n(len(s)); trn, te = s.iloc[:-n], s.iloc[-n:]
        es = new.SalesForecaster(trn).predict(te.index)
        acc.setdefault("baru", []).append((te.values, np.asarray(m["test_pred"])))
        acc.setdefault("ES", []).append((te.values, es))
        acc.setdefault("combo", []).append((te.values, 0.5*(es+np.asarray(m["test_pred"]))))
        acc.setdefault("sNaive", []).append((te.values, np.resize(trn.values[-7:], n)))
        if OLD:
            _, m2 = old.train_and_evaluate(s); acc.setdefault("lama", []).append((te.values, np.asarray(m2["test_pred"])))
for k, v in acc.items():
    a = np.concatenate([x[0] for x in v]); p = np.concatenate([x[1] for x in v])
    print(f"{k:8s} WAPE {np.abs(a-p).sum()/a.sum()*100:6.2f}%  bias {(p.sum()/a.sum()-1)*100:+6.2f}%", flush=True)
