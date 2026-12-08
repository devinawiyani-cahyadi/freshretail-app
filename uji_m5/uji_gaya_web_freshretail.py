"""Uji gaya web: kelompok acak 30 produk (seperti satu upload CSV), holdout 20% hari terakhir tiap produk
(sama dengan train_and_evaluate di aplikasi). Bandingkan model web v2, model web lama, ES mingguan, sNaive.
Cara pakai: python uji_m5/uji_gaya_web_freshretail.py jumlah_kelompok folder_aplikasi_lama train.parquet_FreshRetailNet"""
import sys, time, numpy as np, pandas as pd
import os
APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, APP); import model as new
import importlib.util as iu
spec = iu.spec_from_file_location("model_lama", os.path.join(sys.argv[2], "model.py")); old = iu.module_from_spec(spec); spec.loader.exec_module(old)
df = pd.read_parquet(sys.argv[3], columns=["store_id","product_id","dt","sale_amount"])
df["key"] = df.store_id.astype(str) + "-" + df.product_id.astype(str)
keys = df.key.unique(); rng = np.random.default_rng(0)
OLD = True
G = int(sys.argv[1]) if len(sys.argv) > 1 else 15
acc = {}
for g in range(G):
    pick = rng.choice(keys, 30, replace=False)
    sub = df[df.key.isin(pick)]
    semua = {k: pd.Series(x.sale_amount.values.astype(float), index=pd.to_datetime(x.dt)).sort_index() for k, x in sub.groupby("key")}
    new.clear_cache()
    for k, s in semua.items():
        _, m = new.train_and_evaluate(s, cache_key=k, semua=semua)
        acc.setdefault("baru", []).append((m["test_actual"], m["test_pred"]))
        if OLD:
            _, m2 = old.train_and_evaluate(s)
            acc.setdefault("lama", []).append((m2["test_actual"], m2["test_pred"]))
        n = new._test_n(len(s)); tr, te = s.iloc[:-n], s.iloc[-n:]
        acc.setdefault("ES", []).append((te.values, new.SalesForecaster(tr).predict(te.index)))
        acc.setdefault("combo", []).append((te.values, 0.5 * (np.asarray(m["test_pred"]) + new.SalesForecaster(tr).predict(te.index))))
        acc.setdefault("sNaive", []).append((te.values, np.resize(tr.values[-7:], n)))
for k, v in acc.items():
    a = np.concatenate([np.asarray(x[0]) for x in v]); p = np.concatenate([np.asarray(x[1]) for x in v])
    print(f"{k:8s} WAPE {np.abs(a-p).sum()/a.sum()*100:6.2f}%  bias {(p.sum()/a.sum()-1)*100:+6.2f}%", flush=True)
