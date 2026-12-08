"""
Benchmark model forecasting untuk StokPintar pada DATA PENJUALAN ASLI (UCI Online Retail).

Model yang dibandingkan:
  1. Baseline        : rata-rata hari yang sama 4 minggu terakhir (seasonal naive)
  2. LR + RF         : model awal StokPintar (Linear Regression + Random Forest, fitur tanggal)
  3. AutoETS         : statsforecast (Nixtla)            https://github.com/Nixtla/statsforecast
  4. LightGBM        : Microsoft LightGBM + fitur lag     https://github.com/microsoft/LightGBM
                       (model global untuk semua produk, gaya pemenang kompetisi M5 di Kaggle)
  5. Chronos-Bolt    : model ML pre-trained Amazon        https://github.com/amazon-science/chronos-forecasting
  6. Ensemble        : rata-rata beberapa model terbaik

Evaluasi: backtest bergulir (rolling origin). Pada setiap titik asal, model hanya melihat data
sampai titik itu, lalu memprediksi 14 hari ke depan. Titik asal digeser per 7 hari di 20% data terakhir.

Jalankan:  python benchmark.py
"""
import json
import os
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from model import SalesForecaster

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.abspath(__file__))
H = 14            # horizon prediksi (hari)
STEP = 7          # jarak antar titik asal backtest
LGB_PARAMS = dict(objective="regression", n_estimators=400, learning_rate=0.03, num_leaves=15,
                  min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  reg_lambda=1.0, random_state=42, verbose=-1)


# ----------------------------------------------------------------- data
def load_series():
    df = pd.read_csv(os.path.join(BASE, "docs/data/penjualan_online_retail.csv"), parse_dates=["tanggal"])
    out = {}
    for p, g in df.groupby("produk"):
        s = g.set_index("tanggal")["jumlah"].astype(float)
        out[p] = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"), fill_value=0.0)
    return out


# ------------------------------------------------- fitur LightGBM (direct multi-horizon)
FEATS = ["h", "dow", "month", "day", "doy_sin", "doy_cos", "payday",
         "m7", "m28", "m91", "dow4", "std28", "last", "zero28", "trend28", "pid"]


def origin_stats(y, o):
    """Statistik penjualan yang diketahui pada titik asal o (indeks inklusif)."""
    w7, w28, w91 = y[max(0, o - 6):o + 1], y[max(0, o - 27):o + 1], y[max(0, o - 90):o + 1]
    m28 = w28.mean()
    prev28 = y[max(0, o - 55):max(1, o - 27)]
    return {"m7": w7.mean(), "m28": m28, "m91": w91.mean(), "std28": w28.std(), "last": y[o],
            "zero28": (w28 == 0).mean(), "trend28": (m28 - prev28.mean()) if len(prev28) else 0.0}


def make_rows(y, dates, o, hs, pid):
    st = origin_stats(y, o)
    scale = st["m28"] + 1.0
    rows = []
    for h in hs:
        t = o + h
        d = dates[o] + pd.Timedelta(days=h)
        same = [y[t - 7 * k] for k in range(1, 5) if 0 <= t - 7 * k <= o]
        doy = d.dayofyear
        rows.append({
            "h": h, "dow": d.dayofweek, "month": d.month, "day": d.day,
            "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
            "payday": int(d.day >= 25 or d.day <= 3),
            "m7": st["m7"] / scale, "m28": st["m28"] / scale, "m91": st["m91"] / scale,
            "dow4": (np.mean(same) if same else st["m28"]) / scale, "std28": st["std28"] / scale,
            "last": st["last"] / scale, "zero28": st["zero28"], "trend28": st["trend28"] / scale,
            "pid": pid, "_scale": scale, "_t": t,
        })
    return rows


def lgb_train(series_dict, cutoff_date):
    """Latih 1 model global LightGBM memakai data sampai cutoff_date."""
    rows, ys = [], []
    for pid, (p, s) in enumerate(series_dict.items()):
        s = s[s.index <= cutoff_date]
        y, dates = s.values, s.index
        for o in range(28, len(y) - 1):
            hs = [h for h in range(1, H + 1) if o + h < len(y)]
            for r in make_rows(y, dates, o, hs, pid):
                rows.append(r)
                ys.append(y[r["_t"]] / r["_scale"])
    X = pd.DataFrame(rows)[FEATS]
    m = lgb.LGBMRegressor(**LGB_PARAMS)
    m.fit(X, np.array(ys), categorical_feature=["pid"])
    return m


def lgb_predict(m, s, pid, h=H):
    y, dates = s.values, s.index
    rows = make_rows(y, dates, len(y) - 1, range(1, h + 1), pid)
    X = pd.DataFrame(rows)
    return np.clip(m.predict(X[FEATS]) * X["_scale"].values, 0, None)


# ------------------------------------------------------------------ model lain
def pred_baseline(s, h=H):
    y = s.values
    out = []
    for k in range(1, h + 1):
        t = len(y) - 1 + k
        same = [y[t - 7 * j] for j in range(1, 5) if t - 7 * j <= len(y) - 1]
        out.append(np.mean(same))
    return np.array(out)


def pred_lrrf(s, h=H):
    m = SalesForecaster()
    m.rf.set_params(min_samples_leaf=8)
    m.fit(s)
    return m.predict(pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=h, freq="D"))


def pred_ets_batch(series_list, h=H):
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS
    df = pd.concat([pd.DataFrame({"unique_id": str(i), "ds": s.index, "y": s.values}) for i, s in enumerate(series_list)])
    fc = StatsForecast(models=[AutoETS(season_length=7)], freq="D").forecast(df=df, h=h)
    return [np.clip(fc[fc["unique_id"] == str(i)]["AutoETS"].values, 0, None) for i in range(len(series_list))]


_CHRONOS = None


def pred_chronos_batch(series_list, h=H):
    global _CHRONOS
    import torch
    from chronos import BaseChronosPipeline
    if _CHRONOS is None:
        _CHRONOS = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu", torch_dtype=torch.float32)
    ctx = [torch.tensor(s.values, dtype=torch.float32) for s in series_list]
    _, mean = _CHRONOS.predict_quantiles(inputs=ctx, prediction_length=h, quantile_levels=[0.5])
    return [np.clip(mean[i].numpy(), 0, None) for i in range(len(series_list))]


# ------------------------------------------------------------------- backtest
def main():
    series = load_series()
    names = list(series)
    n = min(len(s) for s in series.values())
    any_s = next(iter(series.values()))
    test_start = n - max(7, int(n * 0.2))
    origins = list(range(test_start - 1, n - H, STEP))
    print(f"{len(names)} produk, {n} hari, {len(origins)} titik asal backtest, horizon {H} hari")

    models = ["Baseline", "LR + RF (awal)", "AutoETS", "LightGBM", "Chronos-Bolt"]
    preds = {m: {p: [] for p in names} for m in models}
    actuals = {p: [] for p in names}

    for oi, o in enumerate(origins):
        cutoff = any_s.index[o]
        hist = {p: s[s.index <= cutoff] for p, s in series.items()}
        lgbm = lgb_train(series, cutoff)
        ets = pred_ets_batch([hist[p] for p in names])
        chr_ = pred_chronos_batch([hist[p] for p in names])
        for pid, p in enumerate(names):
            s = series[p]
            actuals[p].append(s[(s.index > cutoff)].values[:H])
            preds["Baseline"][p].append(pred_baseline(hist[p]))
            preds["LR + RF (awal)"][p].append(pred_lrrf(hist[p]))
            preds["AutoETS"][p].append(ets[pid])
            preds["LightGBM"][p].append(lgb_predict(lgbm, hist[p], pid))
            preds["Chronos-Bolt"][p].append(chr_[pid])
        print(f"  titik asal {oi + 1}/{len(origins)} ({cutoff:%d-%m-%Y}) selesai")

    def score(model_preds, plist):
        A = np.concatenate([np.concatenate(actuals[p]) for p in plist])
        P = np.concatenate([np.concatenate(model_preds[p]) for p in plist])
        mae = np.mean(np.abs(A - P))
        wape_acc = (1 - np.abs(A - P).sum() / A.sum()) * 100
        wk_err, wk_act = [], []
        for p in plist:
            for a, pr in zip(actuals[p], model_preds[p]):
                for k in (0, 7):
                    wk_err.append(abs(a[k:k + 7].sum() - pr[k:k + 7].sum()))
                    wk_act.append(a[k:k + 7].sum())
        wk_acc = (1 - np.sum(wk_err) / np.sum(wk_act)) * 100
        ss_tot = ((A - A.mean()) ** 2).sum()
        r2 = 1 - ((A - P) ** 2).sum() / ss_tot
        return {"mae": float(mae), "acc_daily": float(wape_acc), "acc_7d": float(wk_acc), "r2": float(r2)}

    # ensemble: semua kombinasi 2 model non-baseline (rata-rata prediksi)
    from itertools import combinations
    single = [m for m in models if m != "Baseline"]
    for a, b in combinations(single, 2):
        name = f"Ensemble ({a} + {b})"
        preds[name] = {p: [(x + y) / 2 for x, y in zip(preds[a][p], preds[b][p])] for p in names}
        models.append(name)
    top2 = None

    results = {"overall": {m: score(preds[m], names) for m in models},
               "per_product": {p: {m: score(preds[m], [p]) for m in models} for p in names},
               "origins": [any_s.index[o].strftime("%Y-%m-%d") for o in origins], "horizon": H, "ensemble": top2}
    print("\n=== HASIL KESELURUHAN (4 produk) ===")
    print(f"{'Model':38s} {'MAE':>7s} {'Akurasi harian':>15s} {'Akurasi 7 hari':>15s} {'R2':>7s}")
    for m in sorted(models, key=lambda m: results["overall"][m]["mae"]):
        r = results["overall"][m]
        print(f"{m:38s} {r['mae']:7.2f} {r['acc_daily']:14.1f}% {r['acc_7d']:14.1f}% {r['r2']:7.3f}")
    print("\n=== PER PRODUK (Akurasi 7 hari) ===")
    for p in names:
        best = max(models, key=lambda m: results["per_product"][p][m]["acc_7d"])
        print(f"{p:28s} " + " | ".join(f"{m.split(' (')[0]}={results['per_product'][p][m]['acc_7d']:.1f}%" for m in models) + f"  -> terbaik: {best}")
    os.makedirs(os.path.join(BASE, "laporan"), exist_ok=True)
    with open(os.path.join(BASE, "laporan/benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
