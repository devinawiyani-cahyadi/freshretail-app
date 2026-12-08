"""
Training model StokPintar (versi maksimal) dengan DATA PENJUALAN ASLI.

Dataset : Online Retail II — UCI Machine Learning Repository (Chen, 2019), lisensi CC BY 4.0
          https://archive.ics.uci.edu/dataset/502/online+retail+ii  (Des 2009 – Des 2011, 2 tahun)

Strategi:
  1. Permintaan dipisah menjadi ECERAN (baris pesanan <= 48 unit) dan GROSIR (> 48 unit).
     Eceran punya pola yang bisa dipelajari -> diprediksi model ML.
     Grosir datang mendadak -> dihitung sebagai cadangan stok (rata-rata & variasi 12 minggu terakhir).
  2. Kandidat model untuk eceran:
       - LR + RF (min_samples_leaf 3 / 8)   scikit-learn
       - AutoETS                            Nixtla statsforecast (GitHub)
       - Chronos-Bolt-Small                 Amazon, model ML pre-trained (GitHub / Hugging Face)
       - semua ensemble (rata-rata) dari kandidat di atas
  3. Seleksi model per produk dengan backtest bergulir di PERIODE VALIDASI,
     lalu model terpilih dievaluasi jujur di PERIODE UJI yang terpisah (tidak dipakai saat memilih).
  4. Model final dilatih dengan seluruh data, prediksi 60 hari ke depan disimpan untuk website.

Jalankan:
    python train.py "path/ke/online_retail.csv"
"""
import json
import math
import os
import sys
import warnings
from datetime import datetime
from itertools import combinations

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from model import SalesForecaster, daily_series  # noqa: E402

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.abspath(__file__))
GBP_TO_IDR = 20000       # asumsi kurs untuk menampilkan harga dalam Rupiah
RETAIL_MAX = 48          # baris pesanan <= 48 unit = eceran
GROSIR_WINDOW = 84       # dipakai untuk variasi grosir (safety stock) & pembanding cara lama
VAL_START_FRAC = 0.5     # periode validasi dimulai setelah ±1 tahun data (2 tahun total)
TEST_DAYS = 74           # periode uji: 74 hari terakhir (sama dengan versi sebelumnya, supaya adil dibandingkan)


def _wk_median(a, weeks):
    a = a[-7 * weeks:]
    a = a[len(a) % 7:]
    return float(np.median(a.reshape(-1, 7).sum(axis=1)) / 7) if len(a) >= 7 else float(a.mean())


def _trimmed(a, days, q=0.9):
    a = a[-days:]
    return float(np.mean(np.minimum(a, np.quantile(a, q))))


# cara memperkirakan cadangan grosir per hari (dipilih per produk lewat periode validasi)
GROSIR_METHODS = {
    "Rata-rata 4 minggu": lambda a: float(a[-28:].mean()),
    "Rata-rata 8 minggu": lambda a: float(a[-56:].mean()),
    "Rata-rata 12 minggu": lambda a: float(a[-84:].mean()),
    "Rata-rata 26 minggu": lambda a: float(a[-182:].mean()),
    "Median mingguan 12 minggu": lambda a: _wk_median(a, 12),
    "Rata-rata terpangkas 12 minggu": lambda a: _trimmed(a, 84),
}
H = 14                   # horizon backtest (hari)
STEP = 7                 # jarak titik asal backtest
FORECAST_DAYS = 60       # prediksi yang disimpan untuk website

PRODUCTS = {  # StockCode: nama tampilan (Indonesia)
    "85123A": "Tempat Lilin Hati Putih",
    "85099B": "Tas Jumbo Merah Retrospot",
    "84879": "Hiasan Burung Warna-warni",
    "22423": "Rak Kue 3 Tingkat",
}
LRRF_LEAVES = [8, 20, 40]   # makin besar = makin "direm" (anti-overfitting)
BASE_MODELS = [f"LR+RF (leaf {k})" for k in LRRF_LEAVES] + ["AutoETS", "Chronos-Bolt", "Rata-rata 4 minggu"]
OVERFIT_TOL = 5.0           # selisih akurasi latih - validasi (poin) yang masih ditoleransi
OVERFIT_PENALTY = 0.5       # pengurang skor per poin selisih di atas toleransi


# ------------------------------------------------------------------ model dasar
def fit_lrrf(series, leaf):
    m = SalesForecaster()
    m.rf.set_params(min_samples_leaf=leaf, n_estimators=100, max_features=0.7, random_state=42)
    return m.fit(series)


def forecast_lrrf(series, h, leaf):
    m = fit_lrrf(series, leaf)
    return m.predict(pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=h, freq="D"))


def forecast_ets(series_list, h):
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS
    df = pd.concat([pd.DataFrame({"unique_id": str(i), "ds": s.index, "y": s.values}) for i, s in enumerate(series_list)])
    fc = StatsForecast(models=[AutoETS(season_length=7)], freq="D").forecast(df=df, h=h)
    return [np.clip(fc[fc["unique_id"] == str(i)]["AutoETS"].values, 0, None) for i in range(len(series_list))]


_CHRONOS = None


def forecast_chronos(series_list, h):
    global _CHRONOS
    import torch
    from chronos import BaseChronosPipeline
    if _CHRONOS is None:
        _CHRONOS = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu", torch_dtype=torch.float32)
    ctx = [torch.tensor(s.values, dtype=torch.float32) for s in series_list]
    _, mean = _CHRONOS.predict_quantiles(inputs=ctx, prediction_length=h, quantile_levels=[0.5])
    return [np.clip(mean[i].numpy(), 0, None) for i in range(len(series_list))]


def base_forecasts(series_list, h):
    """Prediksi semua model dasar untuk sekumpulan deret (dibatch untuk ETS & Chronos)."""
    out = [{} for _ in series_list]
    ets, chr_ = forecast_ets(series_list, h), forecast_chronos(series_list, h)
    for i, s in enumerate(series_list):
        for k in LRRF_LEAVES:
            out[i][f"LR+RF (leaf {k})"] = forecast_lrrf(s, h, k)
        out[i]["AutoETS"] = ets[i]
        out[i]["Chronos-Bolt"] = chr_[i]
        out[i]["Rata-rata 4 minggu"] = seasonal_naive(s, h)
    return out


def all_candidates(base):
    """Tambahkan semua ensemble (rata-rata) dari model dasar (maksimal satu varian LR+RF per ensemble)."""
    c = dict(base)
    for k in (2, 3):
        for combo in combinations(BASE_MODELS, k):
            if sum("LR+RF" in m for m in combo) > 1:
                continue
            c["Ensemble: " + " + ".join(combo)] = np.mean([base[m] for m in combo], axis=0)
    return c


def seasonal_naive(series, h):
    """Rata-rata hari yang sama pada 4 minggu terakhir yang tersedia (berlaku juga untuk horizon > 28 hari)."""
    y = series.values
    out = []
    for k in range(1, h + 1):
        j0 = -(-k // 7)  # minggu pertama yang sudah ada datanya
        out.append(np.mean([y[len(y) - 1 + k - 7 * j] for j in range(j0, j0 + 4)]))
    return np.array(out)


# ------------------------------------------------------------------- evaluasi
def score(actual_blocks, pred_blocks):
    A, P = np.concatenate(actual_blocks), np.concatenate(pred_blocks)
    err = A - P
    mae = float(np.mean(np.abs(err)))
    ss = float(((A - A.mean()) ** 2).sum())
    wk_e, wk_a = [], []
    for a, p in zip(actual_blocks, pred_blocks):
        for k in range(0, len(a) - 6, 7):
            wk_e.append(abs(a[k:k + 7].sum() - p[k:k + 7].sum()))
            wk_a.append(a[k:k + 7].sum())
    return {"mae": mae, "rmse": float(math.sqrt(np.mean(err ** 2))),
            "r2": float(1 - (err ** 2).sum() / ss) if ss > 0 else None,
            "accuracy": float(max(0.0, 1 - np.abs(err).sum() / A.sum()) * 100),
            "acc_7d": float(max(0.0, 1 - sum(wk_e) / sum(wk_a)) * 100),
            "sigma": float(np.std(err, ddof=1))}


def backtest(names, retail, grosir, origins_idx):
    """Jalankan backtest bergulir; kembalikan prediksi semua kandidat per produk."""
    res = {p: {"actual": [], "actual_total": [], "grosir_rate": [], "grosir_hist": [], "baseline": [], "cands": {}} for p in names}
    any_s = retail[names[0]]
    for o in origins_idx:
        cutoff = any_s.index[o]
        hist = [retail[p][retail[p].index <= cutoff] for p in names]
        bases = base_forecasts(hist, H)
        for i, p in enumerate(names):
            r, g = retail[p], grosir[p]
            res[p]["actual"].append(r[r.index > cutoff].values[:H])
            res[p]["actual_total"].append((r + g)[r.index > cutoff].values[:H])
            gh = g[g.index <= cutoff].iloc[-GROSIR_WINDOW:]
            res[p]["grosir_rate"].append(float(gh.mean()))
            res[p]["grosir_hist"].append(g[g.index <= cutoff].values)
            res[p]["baseline"].append(seasonal_naive(hist[i], H))
            for m, v in all_candidates(bases[i]).items():
                res[p]["cands"].setdefault(m, []).append(v)
        print(f"    titik asal {cutoff:%d-%m-%Y} selesai")
    return res


# ------------------------------------------------------------------- export
def export_tree(est):
    t = est.tree_
    feat, thr, val = t.feature.tolist(), t.threshold.tolist(), t.value[:, 0, 0].tolist()
    return {"f": feat, "t": [round(val[i], 4) if feat[i] < 0 else round(thr[i], 6) for i in range(len(feat))],
            "l": t.children_left.tolist(), "r": t.children_right.tolist()}


def main(csv_path):
    raw = pd.read_csv(csv_path, dtype={"InvoiceNo": str, "StockCode": str})
    df = raw[~raw["InvoiceNo"].str.startswith("C") & (raw["Quantity"] > 0) & (raw["UnitPrice"] > 0)
             & raw["StockCode"].isin(PRODUCTS)].copy()
    df["date"] = pd.to_datetime(df["InvoiceDate"]).dt.normalize()
    for d in ("docs/data", "docs/model", "models", "laporan"):
        os.makedirs(os.path.join(BASE, d), exist_ok=True)

    names = list(PRODUCTS.values())
    retail, grosir, total, info = {}, {}, {}, {}
    for code, name in PRODUCTS.items():
        p = df[df["StockCode"] == code].rename(columns={"Quantity": "quantity"})
        tot = daily_series(p[["date", "quantity"]])
        idx = tot.index
        ret = daily_series(p[p["quantity"] <= RETAIL_MAX][["date", "quantity"]]).reindex(idx, fill_value=0.0)
        retail[name], total[name] = ret, tot
        grosir[name] = (tot - ret).clip(lower=0)
        info[name] = {"code": code, "orig": p["Description"].mode().iloc[0].strip(),
                      "price": round(float(p["UnitPrice"].median()) * GBP_TO_IDR, -2),
                      "retail_share": float(ret.sum() / tot.sum() * 100)}

    n = len(retail[names[0]])
    test_start = n - TEST_DAYS
    val_start = int(n * VAL_START_FRAC)
    val_origins = list(range(val_start - 1, test_start - H, STEP))
    test_origins = list(range(test_start - 1, n - H, STEP))
    print(f"{n} hari | validasi {len(val_origins)} titik asal | uji {len(test_origins)} titik asal")

    print("  [1/3] backtest periode VALIDASI (untuk memilih model)")
    val = backtest(names, retail, grosir, val_origins)
    print("  [2/3] backtest periode UJI (evaluasi jujur)")
    test = backtest(names, retail, grosir, test_origins)

    print("  [3/3] model final + prediksi 60 hari")
    full_bases = base_forecasts([retail[p] for p in names], FORECAST_DAYS)
    exported, sk_models, rows, report = {}, {}, [], []
    for i, p in enumerate(names):
        # ---- pilih model: rata-rata akurasi harian & 7 hari pada periode validasi
        vs = {m: score(val[p]["actual"], preds) for m, preds in val[p]["cands"].items()}
        # cek overfitting tiap varian LR+RF: akurasi di data latih vs di validasi
        ref = retail[names[0]].index          # sumbu tanggal acuan (produk dengan data terpanjang)
        val_cut, test_cut = ref[val_start], ref[test_start]
        train_part = retail[p][retail[p].index < val_cut]
        gap = {}
        for k in LRRF_LEAVES:
            f = fit_lrrf(train_part, k)
            tr_acc = float((1 - np.abs(train_part.values - f.predict(train_part.index)).sum() / train_part.sum()) * 100)
            gap[f"LR+RF (leaf {k})"] = {"train": tr_acc, "val": vs[f"LR+RF (leaf {k})"]["accuracy"],
                                        "gap": tr_acc - vs[f"LR+RF (leaf {k})"]["accuracy"]}

        def penalty(m):
            parts = m.replace("Ensemble: ", "").split(" + ")
            w = 1 / len(parts)
            return sum(w * OVERFIT_PENALTY * max(0.0, gap[x]["gap"] - OVERFIT_TOL) for x in parts if x in gap)

        sel_score = {m: (vs[m]["accuracy"] + vs[m]["acc_7d"]) / 2 - penalty(m) for m in vs}
        best = max(sel_score, key=sel_score.get)
        ts = {m: score(test[p]["actual"], preds) for m, preds in test[p]["cands"].items()}
        tsel = ts[best]
        tbase = score(test[p]["actual"], test[p]["baseline"])
        # total permintaan = prediksi eceran + cadangan grosir (rata-rata 12 minggu)
        # pilih cara perkiraan grosir terbaik di periode VALIDASI (total = eceran + grosir)
        gsel = {}
        for gm, fn in GROSIR_METHODS.items():
            pv = [pr + fn(h) for pr, h in zip(val[p]["cands"][best], val[p]["grosir_hist"])]
            s = score(val[p]["actual_total"], pv)
            gsel[gm] = (s["accuracy"] + s["acc_7d"]) / 2
        gbest = max(gsel, key=gsel.get)
        tot_pred = [pr + GROSIR_METHODS[gbest](h) for pr, h in zip(test[p]["cands"][best], test[p]["grosir_hist"])]
        ttotal = score(test[p]["actual_total"], tot_pred)
        old_pred = [pr + g for pr, g in zip(test[p]["cands"][best], test[p]["grosir_rate"])]
        ttotal_old = score(test[p]["actual_total"], old_pred)
        tot_base = [pr + g for pr, g in zip(test[p]["baseline"], test[p]["grosir_rate"])]
        ttotal_base = score(test[p]["actual_total"], tot_base)

        # ---- model final
        leaf = next((k for k in LRRF_LEAVES if f"leaf {k})" in best), min(gap, key=lambda x: gap[x]["gap"]).split("leaf ")[1].rstrip(")"))
        leaf = int(leaf)
        lrrf = fit_lrrf(retail[p], leaf)
        sk_models[p] = lrrf
        # cek akhir overfitting komponen LR+RF: latih s/d awal periode uji, ukur di latih vs uji
        tr_p, te_p = retail[p][retail[p].index < test_cut], retail[p][retail[p].index >= test_cut]
        f_chk = fit_lrrf(tr_p, leaf)
        acc_of = lambda s, pr: float((1 - np.abs(s.values - pr).sum() / s.sum()) * 100)  # noqa: E731
        final_train_acc, final_test_acc = acc_of(tr_p, f_chk.predict(tr_p.index)), acc_of(te_p, f_chk.predict(te_p.index))
        fc = all_candidates(full_bases[i])[best]
        g_hist = grosir[p].iloc[-GROSIR_WINDOW:]
        # data grafik evaluasi: 7 hari pertama dari setiap titik asal uji (berurutan)
        ev_dates, ev_act, ev_pred = [], [], []
        any_s = retail[names[0]]   # titik asal backtest diindeks pada sumbu acuan
        for o, a, pr in zip(test_origins, test[p]["actual"], test[p]["cands"][best]):
            for k in range(7):
                ev_dates.append((any_s.index[o] + pd.Timedelta(days=k + 1)).strftime("%Y-%m-%d"))
                ev_act.append(float(a[k]))
                ev_pred.append(round(float(pr[k]), 2))

        exported[p] = {
            "stock_code": info[p]["code"], "original_name": info[p]["orig"],
            "model_name": best, "uses_lrrf": "LR+RF" in best,
            "t0": retail[p].index[0].strftime("%Y-%m-%d"),
            "intercept": float(lrrf.trend.intercept_), "coef": float(lrrf.trend.coef_[0]),
            "min_samples_leaf": leaf, "trees": [export_tree(e) for e in lrrf.rf.estimators_],
            "forecast": {"start": (retail[p].index[-1] + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                         "values": [round(float(v), 3) for v in fc]},
            "grosir": {"daily_rate": GROSIR_METHODS[gbest](grosir[p].values), "method": gbest, "daily_std": float(g_hist.std()),
                       "retail_max": RETAIL_MAX, "retail_share": info[p]["retail_share"]},
            "series": {"start": total[p].index[0].strftime("%Y-%m-%d"), "length": len(total[p]),
                       "sum": float(total[p].sum())},
            "metrics": {
                "mae": tsel["mae"], "rmse": tsel["rmse"], "r2": tsel["r2"], "accuracy": tsel["accuracy"],
                "sigma": float(math.sqrt(tsel["sigma"] ** 2 + g_hist.std() ** 2)),
                "sigma_retail": tsel["sigma"],
                "trainDays": val_start, "testDays": n - test_start, "slope": float(lrrf.trend.coef_[0]),
                "weekly": {"accuracy": tsel["acc_7d"]}, "weeklyBaseline": {"accuracy": tbase["acc_7d"]},
                "baseline": tbase, "improvement": (1 - tsel["mae"] / tbase["mae"]) * 100,
                "total": ttotal, "totalBaseline": ttotal_base, "totalOldGrosir": ttotal_old,
                "candidates_val": {m: {k: v[k] for k in ("accuracy", "acc_7d", "mae")} for m, v in vs.items()},
                "candidates_test": {m: {k: v[k] for k in ("accuracy", "acc_7d", "mae")} for m, v in ts.items()},
                "testDates": ev_dates, "testActual": ev_act, "testPred": ev_pred,
                "overfit": {"lrrf": gap, "selected_val": vs[best]["accuracy"], "selected_test": tsel["accuracy"],
                            "final_leaf": leaf, "final_train": final_train_acc, "final_test": final_test_acc},
            },
        }
        rows += [(d.strftime("%Y-%m-%d"), p, int(v), info[p]["price"]) for d, v in total[p].items() if v > 0]

        fig, ax = plt.subplots(figsize=(10, 3.6))
        dts = pd.to_datetime(ev_dates)
        ax.plot(dts, ev_act, color="#64748b", lw=1.6, label="Aktual eceran (data uji)")
        ax.plot(dts, ev_pred, color="#2563eb", lw=1.8, label=f"Prediksi: {best}")
        ax.set_title(f"{p} — eceran, periode uji {ev_dates[0]} s/d {ev_dates[-1]}")
        ax.set_ylabel("Unit / hari"); ax.legend(loc="upper left", fontsize=8); ax.grid(alpha=.3)
        fig.tight_layout(); img = f"laporan/{info[p]['code']}.png"
        fig.savefig(os.path.join(BASE, img), dpi=110); plt.close(fig)
        report.append((p, best, vs, ts, tsel, tbase, ttotal, ttotal_base, img, gap, final_train_acc, final_test_acc, leaf, gbest, ttotal_old))
        print(f"  {p:28s} overfit-cek LR+RF leaf {leaf}: latih {final_train_acc:.1f}% -> uji {final_test_acc:.1f}% (selisih {final_train_acc - final_test_acc:+.1f})")
        print(f"  {p:28s} grosir: {gbest} -> total 7 hari {ttotal['acc_7d']:.1f}% (cara lama {ttotal_old['acc_7d']:.1f}%)")
        print(f"  {p:28s} terpilih: {best:45s} eceran harian {tsel['accuracy']:.1f}% | 7 hari {tsel['acc_7d']:.1f}% "
              f"(baseline {tbase['acc_7d']:.1f}%) | total 7 hari {ttotal['acc_7d']:.1f}% (baseline {ttotal_base['acc_7d']:.1f}%)")

    pd.DataFrame(rows, columns=["tanggal", "produk", "jumlah", "harga"]).sort_values(["tanggal", "produk"]).to_csv(
        os.path.join(BASE, "docs/data/penjualan_online_retail.csv"), index=False)
    trained_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    meta = {"dataset": "Online Retail II — UCI Machine Learning Repository (CC BY 4.0)",
            "url": "https://archive.ics.uci.edu/dataset/502/online+retail+ii", "trained_at": trained_at,
            "version": 2, "algorithm": "Seleksi model per produk: LR+RF, AutoETS, Chronos-Bolt & ensemble (eceran) + cadangan grosir",
            "gbp_to_idr": GBP_TO_IDR, "retail_max": RETAIL_MAX, "forecast_days": FORECAST_DAYS}
    with open(os.path.join(BASE, "docs/model/trained_model.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "products": exported}, f, separators=(",", ":"))
    joblib.dump({"meta": meta, "lrrf_models": sk_models,
                 "selected": {p: exported[p]["model_name"] for p in names},
                 "forecast": {p: exported[p]["forecast"] for p in names},
                 "grosir": {p: exported[p]["grosir"] for p in names}},
                os.path.join(BASE, "models/trained_model.pkl"), compress=3)

    pct = lambda v: "-" if v is None else f"{v:.1f}%"  # noqa: E731
    L = ["# Laporan Training Model — StokPintar (versi 2, maksimal)", "",
         f"Dilatih: **{trained_at}**  ", f"Dataset: **{meta['dataset']}** — {meta['url']}  ",
         "Data asli toko online (Inggris), 01-12-2009 s/d 09-12-2011 (2 tahun, ±1 juta transaksi).", "",
         "## Strategi", "",
         f"1. **Pisahkan eceran & grosir.** Baris pesanan ≤ {RETAIL_MAX} unit = eceran (pola bisa dipelajari) → diprediksi model ML. "
         f"Pesanan > {RETAIL_MAX} unit = grosir (mendadak) → cadangan stok; cara perkiraannya dipilih per produk di periode validasi.",
         "2. **Kandidat model**: LR + RF (scikit-learn, 2 setelan), AutoETS (Nixtla statsforecast), Chronos-Bolt-Small (Amazon, ML pre-trained), dan semua ensemble-nya.",
         f"3. **Seleksi model per produk** dengan backtest bergulir di periode validasi ({len(val_origins)} titik asal, prediksi {H} hari).",
         f"4. **Evaluasi jujur** model terpilih di periode uji terpisah ({len(test_origins)} titik asal) — periode ini tidak dipakai saat memilih model.",
         f"5. **Model final** dilatih dengan seluruh data; prediksi {FORECAST_DAYS} hari ke depan disimpan untuk website.", "",
         "## Hasil di periode uji", "",
         "| Produk | Model terpilih | Eceran: akurasi harian | Eceran: akurasi 7 hari | Baseline eceran 7 hari | Total (eceran + cadangan grosir): akurasi 7 hari | Baseline total 7 hari |",
         "|---|---|---|---|---|---|---|"]
    for (p, best, vs, ts, tsel, tbase, ttot, ttotb, img, *_r) in report:
        L.append(f"| {p} | {best} | {pct(tsel['accuracy'])} | {pct(tsel['acc_7d'])} | {pct(tbase['acc_7d'])} | {pct(ttot['acc_7d'])} | {pct(ttotb['acc_7d'])} |")
    L += ["", "Akurasi = 1 − total error absolut / total penjualan aktual. Baseline = rata-rata hari yang sama 4 minggu terakhir.", "",
          "## Cek overfitting", "",
          f"Pemilihan model memberi hukuman pada kandidat LR+RF yang akurasi latihnya > {OVERFIT_TOL:.0f} poin di atas akurasi validasi.", "",
          "| Produk | Model terpilih: validasi → uji | Komponen LR+RF (leaf) | LR+RF: akurasi latih → uji | Selisih | Status model yang dipakai |",
          "|---|---|---|---|---|---|"]
    for (p, best, vs, ts, tsel, tbase, ttot, ttotb, img, gap, ftr, fte, leaf, *_g) in report:
        d = ftr - fte
        if "LR+RF" in best:
            st = "✅ tidak overfitting" if d <= OVERFIT_TOL else ("⚠️ sedikit" if d <= 10 else "❌ overfitting")
            lr = f"{leaf} | {pct(ftr)} → {pct(fte)} | {d:+.1f} poin"
        else:
            drop = vs[best]["accuracy"] - tsel["accuracy"]
            st = ("✅ tidak overfitting" if drop <= OVERFIT_TOL else "⚠️ perlu dicek") + " (model terpilih tidak memakai LR+RF)"
            lr = "tidak dipakai | – | –"
        L.append(f"| {p} | {pct(vs[best]['accuracy'])} → {pct(tsel['accuracy'])} | {lr} | {st} |")
    L += ["", "## Perkiraan grosir", "",
          "Cara perkiraan cadangan grosir dipilih per produk di periode validasi, lalu diuji di periode uji.", "",
          "| Produk | Cara terpilih | Total 7 hari (cara baru) | Total 7 hari (cara lama: rata-rata 12 minggu) |", "|---|---|---|---|"]
    for (p, best, vs, ts, tsel, tbase, ttot, ttotb, img, gap, ftr, fte, leaf, gb, tto) in report:
        L.append(f"| {p} | {gb} | {pct(ttot['acc_7d'])} | {pct(tto['acc_7d'])} |")
    L += ["", "## Detail per produk", ""]
    for (p, best, vs, ts, tsel, tbase, ttot, ttotb, img, *_r) in report:
        top = sorted(vs, key=lambda m: -(vs[m]["accuracy"] + vs[m]["acc_7d"]) / 2)[:5]
        L += [f"### {p}", "", f"- Nama asli: `{info[p]['orig']}` · porsi eceran {info[p]['retail_share']:.1f}% dari volume",
              f"- **Model terpilih: {best}**", "", "| Kandidat (5 teratas di validasi) | Validasi harian | Validasi 7 hari | Uji harian | Uji 7 hari |",
              "|---|---|---|---|---|"]
        for m in top:
            L.append(f"| {m} | {pct(vs[m]['accuracy'])} | {pct(vs[m]['acc_7d'])} | {pct(ts[m]['accuracy'])} | {pct(ts[m]['acc_7d'])} |")
        L += ["", f"- Eceran (uji): MAE {tsel['mae']:.2f}, RMSE {tsel['rmse']:.2f}, R² {tsel['r2']:.3f}",
              f"- Total permintaan (uji, eceran + cadangan grosir): akurasi 7 hari {pct(ttot['acc_7d'])} vs baseline {pct(ttotb['acc_7d'])}",
              "", f"![{p}]({img.split('/', 1)[1]})", ""]
    with open(os.path.join(BASE, "laporan/training_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"\nSelesai. trained_model.json = {os.path.getsize(os.path.join(BASE, 'docs/model/trained_model.json')) / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
