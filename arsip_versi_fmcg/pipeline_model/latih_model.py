"""
latih_model.py - Tahap 2 & 3: melatih dan membandingkan model dengan walk-forward validation.

Input : hasil/fitur_sku_harian.csv  (output dari buat_fitur.py)
Cara pakai:
    pip install -r requirements-train.txt
    python latih_model.py hasil/fitur_sku_harian.csv            # lengkap (~10 menit)
    python latih_model.py hasil/fitur_sku_harian.csv --cepat    # hanya 3 blok pertama (untuk uji coba)

Model yang dibandingkan:
    1. Seasonal Naive     : penjualan = penjualan hari yang sama minggu lalu (baseline)
    2. Rata-rata 28 hari  : rata-rata 28 hari terakhir (baseline)
    3. SES                : simple exponential smoothing (alpha 0,2) per SKU (baseline klasik)
    4. XGBoost
    5. CatBoost
    6. LightGBM           : dilatih langsung pada target (tanpa log, supaya tidak bias ke bawah)
    7. Ensemble           : rata-rata CatBoost + LightGBM

Walk-forward: data 2024-07-01 s/d 2024-12-31 dibagi menjadi blok 7 hari. Untuk setiap blok,
model dilatih HANYA dengan data sebelum blok itu, lalu memprediksi 7 hari di blok itu
(+ 3 hari sesudahnya, khusus untuk kolom <model>_lt3 = prediksi total 3 hari ke depan yang dipakai
simulasi stok, supaya simulasi tidak perlu meminjam prediksi dari blok berikutnya).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from konfig import BLOK, KATEGORI, L_RATA, MULAI_UJI, TARGET, pilih_fitur  # noqa: E402


# ------------------------------------------------------------------ metrik
def metrik(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
            "WAPE (%)": np.abs(e).sum() / y.sum() * 100, "Bias (%)": e.sum() / y.sum() * 100}


# ------------------------------------------------------------------ model
def ses(series, alpha=0.2):
    """Simple exponential smoothing: level terakhir dari deret latih (konstan sepanjang blok)."""
    y = np.asarray(series, float)
    lvl = y[0]
    for v in y[1:]:
        lvl = alpha * v + (1 - alpha) * lvl
    return lvl


def buat_cat_dtypes(train):
    """Daftar kategori diambil dari data latih saja, supaya kode angka sama di data latih & uji."""
    return {k: pd.CategoricalDtype(sorted(train[k].dropna().unique())) for k in KATEGORI}


def siapkan_X(df, kolom, dtypes):
    X = df[kolom].copy()
    for k in KATEGORI:
        if k in X:
            X[k] = X[k].astype(dtypes[k]).cat.codes
    return X


def buat_xgb():
    return XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                        min_child_weight=5, n_jobs=-1, random_state=42)


def buat_cat():
    return CatBoostRegressor(iterations=500, learning_rate=0.05, depth=6, loss_function="RMSE",
                             random_seed=42, verbose=0, thread_count=-1)


def buat_lgbm():
    """LightGBM regresi biasa (L2) pada target asli. Versi log1p sebelumnya bias ke bawah (rata-rata geometrik)."""
    return LGBMRegressor(objective="regression", n_estimators=500, learning_rate=0.03, num_leaves=31,
                         min_child_samples=20, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1)


BASE = ["Seasonal Naive", "Rata-rata 28 hari", "SES"]
ML = ["XGBoost", "CatBoost", "LightGBM"]
ENS = ["Ensemble (CatBoost + LightGBM)"]


def latih_semua(train, kolom, dtypes):
    Xtr, ytr = siapkan_X(train, kolom, dtypes), train[TARGET]
    cat_idx = [kolom.index(k) for k in KATEGORI]
    Xc = train[kolom].astype({k: object for k in KATEGORI})
    return {"XGBoost": buat_xgb().fit(Xtr, ytr),
            "CatBoost": buat_cat().fit(Xc, ytr, cat_features=cat_idx),
            "LightGBM": buat_lgbm().fit(Xtr, ytr)}


def prediksi_semua(models, df, kolom, dtypes):
    X = siapkan_X(df, kolom, dtypes)
    out = {"XGBoost": models["XGBoost"].predict(X),
           "CatBoost": models["CatBoost"].predict(df[kolom].astype({k: object for k in KATEGORI})),
           "LightGBM": models["LightGBM"].predict(X)}
    out = {k: np.clip(v, 0, None) for k, v in out.items()}
    out["Ensemble (CatBoost + LightGBM)"] = (out["CatBoost"] + out["LightGBM"]) / 2
    return out


# ------------------------------------------------------------------ utama
def main(path, cepat=False):
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hasil_model")
    os.makedirs(folder, exist_ok=True)
    df = pd.read_csv(path, parse_dates=["date"]).sort_values(["date", "sku"]).reset_index(drop=True)
    kolom = pilih_fitur(df)
    print(f"Fitur model ({len(kolom)}): {', '.join(kolom)}")

    awal_blok = pd.date_range(MULAI_UJI, df["date"].max(), freq=f"{BLOK}D")
    if cepat:
        awal_blok = awal_blok[:3]
    semua_model = BASE + ML + ENS
    hasil = []
    t0 = time.time()
    for i, mulai in enumerate(awal_blok):
        selesai = mulai + pd.Timedelta(days=BLOK)
        train = df[df["date"] < mulai]
        # prediksi blok ini + L_RATA hari sesudahnya (hanya untuk jumlah prediksi selama lead time)
        uji_ext = df[(df["date"] >= mulai) & (df["date"] < selesai + pd.Timedelta(days=L_RATA))].copy()
        if not (uji_ext["date"] < selesai).any():
            continue
        dtypes = buat_cat_dtypes(train)
        models = latih_semua(train, kolom, dtypes)
        pred = prediksi_semua(models, uji_ext, kolom, dtypes)
        uji_ext["Seasonal Naive"] = uji_ext["lag_7"]
        uji_ext["Rata-rata 28 hari"] = uji_ext["rolling_mean_28"]
        uji_ext["SES"] = uji_ext["sku"].map({s: ses(g[TARGET].values) for s, g in train.groupby("sku")})
        for k, v in pred.items():
            uji_ext[k] = v
        # <model>_lt3 = prediksi hari t+1 .. t+3 dari model blok INI (lag fitur >= 7 hari -> tidak bocor).
        # df diurutkan per tanggal lalu sku, jadi shift per sku = hari-hari berikutnya.
        for m in semua_model:
            gm = uji_ext.groupby("sku", sort=False)[m]
            s1 = gm.shift(-1).fillna(uji_ext[m])
            s2 = gm.shift(-2).fillna(s1)
            s3 = gm.shift(-3).fillna(s2)
            uji_ext[f"{m}_lt3"] = s1 + s2 + s3
        uji = uji_ext[uji_ext["date"] < selesai].copy()
        uji["blok"] = i + 1
        hasil.append(uji)
        print(f"  blok {i + 1:2d}/{len(awal_blok)}  {mulai.date()}  ({time.time() - t0:.0f} detik)")
    hasil = pd.concat(hasil)

    # ---- tabel perbandingan (harian & mingguan); diurutkan berdasarkan MAE
    baris = []
    mingguan = hasil.groupby(["sku", "blok"])[[TARGET] + semua_model].sum()
    for m in semua_model:
        r = {"Model": m, **metrik(hasil[TARGET], hasil[m])}
        r["Akurasi harian (%)"] = 100 - r["WAPE (%)"]
        r["Akurasi mingguan (%)"] = 100 - metrik(mingguan[TARGET], mingguan[m])["WAPE (%)"]
        baris.append(r)
    tabel = pd.DataFrame(baris).sort_values("MAE").round(2)
    tabel.to_csv(os.path.join(folder, "perbandingan_model.csv"), index=False)

    # ---- cek overfitting: model terakhir, error di data latih vs data uji
    train_akhir = df[df["date"] < MULAI_UJI]
    uji_akhir = df[df["date"] >= MULAI_UJI]
    dt_of = buat_cat_dtypes(train_akhir)
    m_of = latih_semua(train_akhir, kolom, dt_of)
    p_tr, p_te = prediksi_semua(m_of, train_akhir, kolom, dt_of), prediksi_semua(m_of, uji_akhir, kolom, dt_of)
    of = []
    for m in ML + ENS:
        a, b = metrik(train_akhir[TARGET], p_tr[m])["WAPE (%)"], metrik(uji_akhir[TARGET], p_te[m])["WAPE (%)"]
        of.append({"Model": m, "WAPE latih (%)": a, "WAPE uji (%)": b, "Selisih (poin)": b - a,
                   "Status": "waspada overfitting" if b - a > 10 else ("sedikit overfitting" if b - a > 5 else "aman")})
    of = pd.DataFrame(of).round(2)
    of.to_csv(os.path.join(folder, "cek_overfitting.csv"), index=False)

    # ---- feature importance XGBoost (bahan penjelasan model / SHAP nanti)
    imp = pd.Series(m_of["XGBoost"].feature_importances_, index=kolom).sort_values(ascending=False)
    imp.round(4).to_csv(os.path.join(folder, "feature_importance_xgboost.csv"), header=["importance"])

    # ---- simpan prediksi + grafik forecast vs actual
    hasil["date"] = hasil["date"].dt.strftime("%Y-%m-%d")
    simpan = (["date", "sku", "blok", TARGET, "stok_tersedia", "jumlah_stockout", "rata_lead_time"] + semua_model
              + [f"{m}_lt3" for m in semua_model])
    hasil[simpan].round(2).to_csv(os.path.join(folder, "prediksi_walkforward.csv"), index=False)
    terbaik = tabel.iloc[0]["Model"]
    tot = hasil.groupby("date")[[TARGET, terbaik, "Seasonal Naive"]].sum()
    tot.index = pd.to_datetime(tot.index)
    plt.figure(figsize=(11, 4))
    plt.plot(tot.index, tot[TARGET], label="Aktual", color="black", lw=1.5)
    plt.plot(tot.index, tot[terbaik], label=f"Prediksi {terbaik}", lw=1.5)
    plt.plot(tot.index, tot["Seasonal Naive"], label="Seasonal Naive (baseline)", lw=1, alpha=0.6)
    plt.title("Forecast vs Actual - total 30 SKU per hari (walk-forward, Jul-Des 2024)")
    plt.ylabel("Unit terjual")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "forecast_vs_actual.png"), dpi=130)
    plt.figure(figsize=(7, 5))
    imp.head(15)[::-1].plot.barh()
    plt.title("15 fitur terpenting (XGBoost)")
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "feature_importance.png"), dpi=130)

    teks = ["=== PERBANDINGAN MODEL (walk-forward, " + f"{hasil['blok'].nunique()} blok x 7 hari) ===",
            tabel.to_string(index=False), "", "=== CEK OVERFITTING ===", of.to_string(index=False), "",
            "=== 10 FITUR TERPENTING (XGBoost) ===", imp.head(10).round(3).to_string()]
    print("\n".join(teks))
    with open(os.path.join(folder, "ringkasan_model.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(teks) + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Cara pakai: python latih_model.py hasil/fitur_sku_harian.csv [--cepat]")
    main(sys.argv[1], cepat="--cepat" in sys.argv[2:])
