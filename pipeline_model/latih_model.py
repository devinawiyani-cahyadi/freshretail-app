"""
latih_model.py - Tahap 2 & 3: melatih dan membandingkan model di FreshRetailNet-50K dengan setup resmi paper.

Input : hasil/panel_bersih.parquet (output bersihkan_data.py)
Cara pakai:
    pip install -r ../requirements-train.txt
    python latih_model.py hasil/panel_bersih.parquet                  # lengkap
    python latih_model.py hasil/panel_bersih.parquet --tanpa-catboost # lebih cepat (data penuh: ±40 menit, bukan ±2,5 jam)

Setup (sama dengan paper Wang dkk., 2025 dan kode resmi frn-50k-baseline):
    - Minggu UJI    : asal 25 Jun 2024, ramal 26 Jun - 2 Jul 2024 (7 hari sekaligus)
    - Minggu VALIDASI: asal 18 Jun 2024, ramal 19 - 25 Jun 2024. Hanya dipakai untuk memilih bobot ensemble,
      supaya pilihan model tidak "mengintip" minggu uji.
    - Metrik resmi: WAPE dan WPE dihitung per hari, hanya baris tanpa stockout, lalu dirata-rata 7 hari.
      Kelompok Low sale (rata-rata penjualan harian s/d tanggal asal < 1) dan High sale (>= 1).

Strategi "direct multi-horizon": 7 model per algoritma. Model hari ke-h dilatih dengan fitur penjualan yang
berumur >= h hari, jadi saat meramal 26 Jun (h=1) model boleh memakai penjualan 25 Jun, sedangkan untuk
2 Jul (h=7) hanya penjualan s/d 25 Jun (berumur 7 hari). Semua fitur penjualan tersedia pada tanggal asal.

Model yang dibandingkan:
    Baseline: Seasonal Naive (penjualan hari yang sama minggu lalu), Rata-rata 28 hari, SSA resmi paper
    Satu model (cara lama): XGBoost dengan fitur berumur >= 7 hari untuk semua hari
    Per-horizon: XGBoost, LightGBM, CatBoost, dan Ensemble berbobot (bobot dipilih di minggu validasi)
"""
import itertools
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from buat_fitur import data_horizon, fitur_horizon, fitur_kolom, ke_tabel, siapkan_panel  # noqa: E402
from konfig import ASAL_UJI, ASAL_VALIDASI, HORIZON, K, KATEGORI, PAPER, TARGET  # noqa: E402

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
N_JOBS = int(os.environ.get("N_JOBS", "-1"))   # jumlah core CPU; -1 = semua
ID_PRED = K + ["dt", TARGET, "stock_hour6_22_cnt"]


# ------------------------------------------------------------------ metrik resmi paper
def evaluasi(u, kolom, psd):
    """WAPE/WPE/MAE per hari pada baris tanpa stockout, dirata-rata; untuk Overall, Low sale, High sale."""
    u = u.merge(psd, on=K, how="left")
    hasil = {}
    for grp, cond in (("Overall", u["psd"] >= 0), ("Low sale", u["psd"] < 1), ("High sale", u["psd"] >= 1)):
        s0 = u[cond & (u["stock_hour6_22_cnt"] == 0)]
        wape, wpe, mae = [], [], []
        for _, s in s0.groupby("dt"):
            e = s[kolom] - s[TARGET]
            wape.append(e.abs().sum() / s[TARGET].sum()); wpe.append(e.sum() / s[TARGET].sum()); mae.append(e.abs().mean())
        hasil[grp] = (np.mean(wape) * 100, np.mean(wpe) * 100, np.mean(mae))
        if grp == "Overall":
            hasil["per_hari"] = [round(x * 100, 2) for x in wape]
    return hasil


def hitung_psd(df, asal):
    return df[df["dt"] <= asal].groupby(K)[TARGET].mean().rename("psd").reset_index()


# ------------------------------------------------------------------ SSA resmi (disalin dari ssa_forecasting.py paper)
def ssa(df, asal, target_col=TARGET):
    """Kode SSA resmi paper; L = jumlah hari riwayat s/d asal (90 di setup resmi), ramalan 7 hari."""
    tgl = sorted(df["dt"].unique()); j = tgl.index(asal); L = j + 1; T = L + HORIZON
    all_data = df[df["dt"] <= tgl[j + HORIZON]].sort_values(by=K + ["dt"]).copy()
    all_data["time_idx"] = (pd.to_datetime(all_data["dt"]) - pd.to_datetime(all_data["dt"]).min()).dt.days
    all_data["dow"] = pd.to_datetime(all_data["dt"]).dt.dayofweek
    all_data.loc[all_data["dt"].isin(["2024-05-02", "2024-05-03", "2024-05-04"]), "holiday_flag"] = 0
    all_data.loc[all_data["holiday_flag"] == 1, "dow"] = 5
    all_data.loc[(all_data["holiday_flag"] == 0) & (all_data["dow"].isin([5, 6])), "dow"] = 0
    all_data["is_precpt"] = (all_data["precpt"] > 3.5).astype(int)
    x_cont = all_data[["time_idx", "discount", target_col]].values.reshape(-1, T, 3)
    x_cat = all_data[["dow", "holiday_flag", "is_precpt"]].values.reshape(-1, T, 3)
    ti, di, dw, pi, hl = 0, 1, 0, 2, 5
    date_distance = 18 - x_cont[:, :L, ti][:, None, :] / 5
    discount_distance = 1 - np.abs((x_cont[:, L:, di][..., None] - x_cont[:, :L, di][:, None, :]))
    decoder_dow = x_cat[:, L:, dw][..., None]; encoder_dow = x_cat[:, :L, dw][:, None, :]
    dow_distance = decoder_dow - encoder_dow
    decoder_precpt = x_cat[:, L:, pi][..., None]; encoder_precpt = x_cat[:, :L, pi][:, None, :]
    precpt_distance = decoder_precpt - encoder_precpt
    date_distance = np.where((decoder_dow == hl).astype(int) - (encoder_dow == hl).astype(int) == 0, date_distance - 3, date_distance)
    date_distance = np.where((decoder_dow != hl) & (encoder_dow == hl), date_distance + 3, date_distance)
    date_distance = np.where(dow_distance == 0, date_distance - 3, date_distance)
    date_distance = np.where((precpt_distance == 0) & (decoder_precpt == 1), date_distance - 3, date_distance)
    date_distance = np.where(precpt_distance != 0, date_distance + 3, date_distance)
    date_distance = np.clip(date_distance, a_min=1, a_max=18)
    weight = (18 - date_distance) * discount_distance ** 2
    weight = np.exp(weight) / np.exp(weight).sum(axis=-1, keepdims=True)
    target = x_cont[:, :L, 2:3]
    index = encoder_dow.squeeze()[..., None] == np.arange(6)
    mean_sale = np.nanmean(np.where(index, target, np.nan), axis=1) + 0.001
    season_ratio = np.nanmedian(mean_sale[..., None] / mean_sale[:, None, ...], axis=0)
    ratio = season_ratio[decoder_dow, encoder_dow]
    pred = (weight * ratio) @ target
    out = all_data[all_data["dt"] > asal][K + ["dt"]].copy()
    out["SSA (kode resmi paper)"] = pred.reshape(-1)
    return out


# ------------------------------------------------------------------ model ML
def latih_xgb(X, y):
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                        min_child_weight=5, n_jobs=N_JOBS, random_state=42, tree_method="hist").fit(X, y)


def _lgb_X(X, kategori):
    X = X.copy()
    for c in KATEGORI:
        if c != "store_id":                        # store_id (±900 nilai) dibiarkan angka
            X[c] = pd.Categorical(X[c], categories=kategori[c])
    return X


def latih_lgb(X, y):
    from lightgbm import LGBMRegressor
    kategori = {c: np.sort(X[c].unique()) for c in KATEGORI}
    m = LGBMRegressor(n_estimators=1000, learning_rate=0.03, num_leaves=127, min_child_samples=50, subsample=0.8,
                      subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0, random_state=42, n_jobs=N_JOBS, verbose=-1,
                      max_cat_to_onehot=4, cat_smooth=20).fit(_lgb_X(X, kategori), y)
    m.kategori_ = kategori
    return m


def latih_cat(X, y):
    from catboost import CatBoostRegressor, Pool
    m = CatBoostRegressor(iterations=500, learning_rate=0.08, depth=6, loss_function="RMSE", random_seed=42, verbose=0,
                          thread_count=N_JOBS, used_ram_limit="10gb", border_count=128)
    return m.fit(Pool(X.astype({c: int for c in KATEGORI}), y, cat_features=KATEGORI))


def prediksi(nama, m, X):
    if nama == "LightGBM":
        p = m.predict(_lgb_X(X, m.kategori_))
    elif nama == "CatBoost":
        from catboost import Pool
        p = m.predict(Pool(X.astype({c: int for c in KATEGORI}), cat_features=KATEGORI))
    else:
        p = m.predict(X)
    return np.clip(p, 0, None)


PELATIH = {"XGBoost": latih_xgb, "LightGBM": latih_lgb, "CatBoost": latih_cat}


# ------------------------------------------------------------------ satu periode (validasi / uji)
def jalankan_periode(df, asal, algoritma, folder, simpan_model=False):
    t0 = time.time()
    P = siapkan_panel(df, asal)
    tgl = list(P["tanggal"]); j = tgl.index(asal)
    P_penuh = siapkan_panel(df, tgl[j + HORIZON])      # untuk prediksi 1-hari digulir (hari t pakai data s/d t-1)
    hari_uji = list(range(j + 1, j + 1 + HORIZON))
    pred, harian, overfit = [], None, []
    for h in range(1, HORIZON + 1):
        L, U = data_horizon(P, h)
        kol = fitur_kolom(L)
        u = U[ID_PRED].copy()
        u["Seasonal Naive"] = U["lag_7"].to_numpy()
        u["Rata-rata 28 hari"] = U["rolling_mean_28"].to_numpy()
        for nama in algoritma:
            m = PELATIH[nama](L[kol], L[TARGET])
            u[nama] = prediksi(nama, m, U[kol])
            if h == 1:
                # prediksi 1 hari ke depan yang digulir selama 7 hari (untuk simulasi stok)
                if harian is None:
                    harian = ke_tabel(P_penuh, fitur_horizon(P_penuh, 1), hari_uji)
                    harian_out = harian[ID_PRED].copy(); harian_out["Rata-rata 28 hari"] = harian["rolling_mean_28"].to_numpy()
                harian_out[nama] = prediksi(nama, m, harian[kol])
                if nama == "XGBoost":
                    contoh = L.sample(min(len(L), 300000), random_state=0)
                    p_l = prediksi(nama, m, contoh[kol])
                    overfit.append((np.abs(p_l - contoh[TARGET]).sum() / contoh[TARGET].sum() * 100))
                    if simpan_model:
                        m.save_model(os.path.join(folder, "xgb_h1.json"))
                        U[kol + ID_PRED[2:]].to_parquet(os.path.join(folder, "fitur_uji_h1.parquet"), index=False)
                        json.dump(kol, open(os.path.join(folder, "fitur_h1.json"), "w"))
                        imp = pd.Series(m.feature_importances_, index=kol).sort_values(ascending=False)
                        imp.round(4).to_csv(os.path.join(folder, "feature_importance_xgboost.csv"), header=["importance"])
            if h == HORIZON and nama == "XGBoost":
                # "cara lama": satu model dengan fitur >= 7 hari dipakai untuk ketujuh hari
                F7 = fitur_horizon(P, HORIZON)
                X7 = ke_tabel(P, F7, hari_uji)
                satu = X7[ID_PRED].copy(); satu["XGBoost satu model (fitur >= 7 hari)"] = prediksi(nama, m, X7[kol])
        pred.append(u)
        print(f"  asal {asal} hari ke-{h}: {len(L):,} baris latih, {len(kol)} fitur ({time.time() - t0:.0f} detik)", flush=True)
    pred = pd.concat(pred, ignore_index=True)
    if "XGBoost" in algoritma:
        pred = pred.merge(satu[K + ["dt", "XGBoost satu model (fitur >= 7 hari)"]], on=K + ["dt"], how="left")
    pred = pred.merge(ssa(df, asal), on=K + ["dt"], how="left")
    return pred, harian_out, (overfit[0] if overfit else None)


def pilih_bobot(pred, algoritma, psd):
    """Bobot ensemble (kelipatan 0,1; jumlah 1) dengan WAPE overall terkecil di minggu VALIDASI."""
    if len(algoritma) == 1:
        return {algoritma[0]: 1.0}, None
    terbaik = (np.inf, None)
    langkah = np.round(np.arange(0, 1.01, 0.1), 1)
    for w in itertools.product(langkah, repeat=len(algoritma)):
        if abs(sum(w) - 1) > 1e-9:
            continue
        p = pred.copy(); p["_e"] = sum(wi * p[a] for wi, a in zip(w, algoritma))
        s = evaluasi(p, "_e", psd)["Overall"][0]
        if s < terbaik[0]:
            terbaik = (s, {a: float(wi) for a, wi in zip(algoritma, w)})
    return terbaik[1], terbaik[0]


# ------------------------------------------------------------------ utama
def main(path, algoritma):
    folder = os.path.join(HERE, "hasil_model"); os.makedirs(folder, exist_ok=True)
    df = pd.read_parquet(path)
    df["dt"] = df["dt"].astype(str)
    print(f"Data: {df.groupby(K).ngroups:,} seri x {df['dt'].nunique()} hari; algoritma: {', '.join(algoritma)}")

    print("1) Minggu VALIDASI (memilih bobot ensemble)")
    pv, hv, _ = jalankan_periode(df, ASAL_VALIDASI, algoritma, folder)
    psd_v = hitung_psd(df, ASAL_VALIDASI)
    bobot, wape_v = pilih_bobot(pv, algoritma, psd_v)
    nama_ens = "Ensemble " + " + ".join(f"{w:.1f} {a}" for a, w in bobot.items() if w > 0)
    print(f"   bobot terpilih: {bobot} (WAPE validasi {wape_v})")

    print("2) Minggu UJI (26 Jun - 2 Jul 2024)")
    pu, hu, wape_latih = jalankan_periode(df, ASAL_UJI, algoritma, folder, simpan_model=True)
    psd_u = hitung_psd(df, ASAL_UJI)
    for p in (pv, pu, hv, hu):
        p["Model ML"] = sum(w * p[a] for a, w in bobot.items())
    pv[nama_ens] = pv["Model ML"]; pu[nama_ens] = pu["Model ML"]

    model_cols = [c for c in pu.columns if c not in ID_PRED and c != "Model ML"]
    baris = []
    for m in model_cols:
        r = evaluasi(pu, m, psd_u); rv = evaluasi(pv, m, psd_v)
        baris.append({"Model": m, "WAPE (%)": r["Overall"][0], "WAPE Low sale (%)": r["Low sale"][0],
                      "WAPE High sale (%)": r["High sale"][0], "WPE (%)": r["Overall"][1], "MAE": r["Overall"][2],
                      "WAPE validasi (%)": rv["Overall"][0], "Sumber": "dijalankan di sini",
                      "WAPE per hari (%)": " / ".join(f"{x:.1f}" for x in r["per_hari"])})
    for nama, o, lo, hi, wpe in PAPER:
        baris.append({"Model": nama, "WAPE (%)": o, "WAPE Low sale (%)": lo, "WAPE High sale (%)": hi, "WPE (%)": wpe,
                      "Sumber": "Tabel 3 paper"})
    tabel = pd.DataFrame(baris).sort_values("WAPE (%)").round(3)
    tabel["Akurasi (100 - WAPE) (%)"] = (100 - tabel["WAPE (%)"]).round(2)
    tabel.to_csv(os.path.join(folder, "perbandingan_model.csv"), index=False)

    # rolling 1 hari ke depan (bahan simulasi stok) + error per horizon
    hv["periode"], hu["periode"] = "validasi", "uji"
    pd.concat([hv, hu])[ID_PRED + ["periode", "Model ML", "Rata-rata 28 hari"]].round(4) \
        .to_csv(os.path.join(folder, "prediksi_harian_h1.csv"), index=False)
    pu.round(4).to_parquet(os.path.join(folder, "prediksi_uji.parquet"), index=False)

    # cek overfitting (model hari ke-1 XGBoost): WAPE baris latih vs WAPE hari uji pertama
    if wape_latih is not None:
        s = pu[(pu["dt"] == pu["dt"].min()) & (pu["stock_hour6_22_cnt"] == 0)]
        wape_uji = np.abs(s["XGBoost"] - s[TARGET]).sum() / s[TARGET].sum() * 100
        pd.DataFrame([{"Model": "XGBoost hari ke-1", "WAPE latih (%)": wape_latih, "WAPE uji (%)": wape_uji,
                       "Selisih (poin)": wape_uji - wape_latih,
                       "Status": "waspada overfitting" if wape_uji - wape_latih > 10 else
                       ("sedikit overfitting" if wape_uji - wape_latih > 5 else "aman")}]).round(2) \
            .to_csv(os.path.join(folder, "cek_overfitting.csv"), index=False)

    # data grafik untuk aplikasi: total per hari + 30 seri terlaris
    cols_app = ["Model ML", "Seasonal Naive", "Rata-rata 28 hari", "SSA (kode resmi paper)"]
    top = pu.groupby(K)[TARGET].sum().nlargest(30).index
    contoh = pu.set_index(K).loc[top].reset_index()
    contoh["seri"] = "T" + contoh["store_id"].astype(str) + "-P" + contoh["product_id"].astype(str)
    contoh[["seri", "dt", TARGET, "stock_hour6_22_cnt"] + cols_app].round(3) \
        .to_csv(os.path.join(folder, "prediksi_contoh.csv"), index=False)
    tot = pu[pu["stock_hour6_22_cnt"] == 0].groupby("dt")[[TARGET] + cols_app].sum()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(tot.index, tot[TARGET], "k-o", label="Aktual (tanpa baris stockout)")
    ax[0].plot(tot.index, tot["Model ML"], "-o", label=nama_ens)
    ax[0].plot(tot.index, tot["SSA (kode resmi paper)"], "--", label="SSA (paper)")
    ax[0].set_title("Total penjualan per hari, minggu uji"); ax[0].legend(fontsize=8); ax[0].tick_params(axis="x", rotation=30)
    for m, gaya in ((nama_ens, "-o"), ("SSA (kode resmi paper)", "--s"), ("XGBoost satu model (fitur >= 7 hari)", ":^")):
        if m in tabel["Model"].values:
            v = [float(x) for x in tabel.loc[tabel["Model"] == m, "WAPE per hari (%)"].iloc[0].split(" / ")]
            ax[1].plot(range(1, HORIZON + 1), v, gaya, label=m)
    ax[1].axhline(29.02, color="r", lw=0.8, ls=":", label="Paper terbaik TFT + TimesNet (rata-rata 29,02%)")
    ax[1].set_title("WAPE per hari ke-h"); ax[1].set_xlabel("hari ke-h setelah tanggal asal"); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(folder, "forecast_vs_actual.png"), dpi=130); plt.close("all")
    imp_path = os.path.join(folder, "feature_importance_xgboost.csv")
    if os.path.exists(imp_path):
        imp = pd.read_csv(imp_path, index_col=0)["importance"]
        plt.figure(figsize=(7, 5)); imp.head(15)[::-1].plot.barh(); plt.title("15 fitur terpenting (XGBoost hari ke-1)")
        plt.tight_layout(); plt.savefig(os.path.join(folder, "feature_importance.png"), dpi=130); plt.close("all")
    json.dump({"bobot": bobot, "nama_ensemble": nama_ens, "wape_validasi_ensemble": wape_v, "n_seri": int(df.groupby(K).ngroups)},
              open(os.path.join(folder, "ensemble.json"), "w"), indent=1)

    teks = ["=== PERBANDINGAN MODEL, minggu uji 26 Jun - 2 Jul 2024 (metrik resmi paper) ===",
            tabel.drop(columns=["WAPE per hari (%)"]).to_string(index=False), "",
            f"Bobot ensemble dipilih di minggu validasi 19-25 Jun: {bobot}"]
    print("\n".join(teks))
    open(os.path.join(folder, "ringkasan_model.txt"), "w", encoding="utf-8").write("\n".join(teks) + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Cara pakai: python latih_model.py hasil/panel_bersih.parquet [--tanpa-catboost]")
    alg = ["XGBoost", "LightGBM"] + ([] if "--tanpa-catboost" in sys.argv else ["CatBoost"])
    main(sys.argv[1], alg)
