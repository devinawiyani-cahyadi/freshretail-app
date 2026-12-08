"""
Validasi internal FreshRetail dari CSV berformat tanggal,produk,jumlah.

Setup: 90 tanggal; target training sampai 2024-06-07; evaluasi rolling 1 hari
ke depan pada 2024-06-08 s/d 2024-06-25. Model global dilatih pada sampel
maksimal 2.000 seri (seed 42), lalu dipakai untuk seluruh 50.000 seri.

Metrik dihitung pada tiga tingkat yang TIDAK boleh dicampur:
1) produk-hari: kualitas prediksi setiap seri produk;
2) toko-hari: kualitas total permintaan seluruh produk di tiap toko per hari;
3) semua-produk-hari: total semua toko dan produk per hari.

Kolom produk harus memakai pola T{store_id}-P{product_id} agar metrik toko-hari
bisa dihitung. CSV tidak berisi label stockout; ini bukan replikasi evaluasi
resmi paper FreshRetailNet-50K.
"""
from __future__ import annotations
import argparse
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model as M


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="CSV berkolom tanggal,produk,jumlah")
    ap.add_argument("--sample-train", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default=os.path.join(HERE, "hasil_model", "validasi_csv_internal.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv, usecols=["tanggal", "produk", "jumlah"],
                     dtype={"tanggal": "string", "produk": "string", "jumlah": "float32"})
    df["tanggal"] = pd.to_datetime(df["tanggal"], errors="coerce")
    if df[["tanggal", "produk", "jumlah"]].isna().any().any():
        raise SystemExit("Ada tanggal/produk/jumlah kosong atau tanggal tidak valid.")
    if (df["jumlah"] < 0).any():
        raise SystemExit("Kolom jumlah tidak boleh bernilai negatif.")
    if df.duplicated(["produk", "tanggal"]).any():
        raise SystemExit("Ada pasangan produk-tanggal duplikat.")

    df = df.sort_values(["produk", "tanggal"], kind="mergesort").reset_index(drop=True)
    products = df["produk"].drop_duplicates().to_numpy()
    dates = pd.DatetimeIndex(sorted(df["tanggal"].unique()))
    n, t = len(products), len(dates)
    counts = df.groupby("produk", sort=False).size()
    if len(df) != n * t or not (counts == t).all():
        raise SystemExit("Panel tidak lengkap: setiap produk harus memiliki satu baris per tanggal.")
    if t < 30:
        raise SystemExit("Diperlukan minimal 30 tanggal.")

    # Store ID pada CSV FreshRetail ini tersimpan di label seri seperti T0-P104.
    store_match = pd.Series(products, dtype="string").str.extract(r"^T(\d+)-P\d+$", expand=False)
    store_id = store_match.to_numpy()
    if pd.isna(store_id).any():
        raise SystemExit("Metrik toko-hari memerlukan label produk dengan pola T{store_id}-P{product_id}.")
    store_id = store_id.astype(np.int32)

    Y = df["jumlah"].to_numpy(dtype=np.float32).reshape(n, t)
    test_n = max(7, int(t * 0.2))
    cut = t - test_n - 1
    eval_days = np.arange(cut + 1, t)
    if cut < 28:
        raise SystemExit("Riwayat training terlalu pendek.")

    rng = np.random.default_rng(args.seed)
    n_train = min(args.sample_train, n)
    sample_idx = np.sort(rng.choice(n, size=n_train, replace=False))
    P_train = M.Panel(Y[sample_idx].astype(np.float64), dates)
    gm = M.GlobalModel(seed=args.seed).fit(P_train, np.full(n_train, cut, dtype=int))

    P_all = M.Panel(Y.astype(np.float64), dates)
    ii = np.repeat(np.arange(n), len(eval_days))
    tt = np.tile(eval_days, n)
    pred = gm._pred(1, M.features(P_all, ii, tt, 1)).reshape(n, len(eval_days))

    actual = Y[:, eval_days]
    naive = np.column_stack([Y[:, day - 7] for day in eval_days])
    avg7 = np.column_stack([Y[:, day - 7:day].mean(axis=1) for day in eval_days])
    avg28 = np.column_stack([Y[:, day - 28:day].mean(axis=1) for day in eval_days])

    unique_stores = np.unique(store_id)
    def aggregate_store(a: np.ndarray) -> np.ndarray:
        return np.stack([a[store_id == s].sum(axis=0) for s in unique_stores], axis=0)

    actual_store = aggregate_store(actual)

    def score(name: str, forecast: np.ndarray) -> dict:
        den = max(float(actual.sum()), 1e-12)
        wape_item = float(np.abs(actual - forecast).sum() / den * 100)
        bias = float((forecast.sum() / den - 1) * 100)
        wape_all_daily = float(np.abs(actual.sum(axis=0) - forecast.sum(axis=0)).sum() / den * 100)
        forecast_store = aggregate_store(forecast)
        wape_store_day = float(np.abs(actual_store - forecast_store).sum() / max(float(actual_store.sum()), 1e-12) * 100)
        wape_period_store = float(np.abs(actual_store.sum(axis=1) - forecast_store.sum(axis=1)).sum() /
                                  max(float(actual_store.sum()), 1e-12) * 100)
        return {
            "Model": name,
            "WAPE per produk-hari (%)": wape_item,
            "Akurasi per produk-hari (%)": 100 - wape_item,
            "Bias (%)": bias,
            "WAPE per toko-hari (%)": wape_store_day,
            "Akurasi per toko-hari (%)": 100 - wape_store_day,
            "WAPE agregat seluruh produk per hari (%)": wape_all_daily,
            "Akurasi agregat seluruh produk per hari (%)": 100 - wape_all_daily,
            "WAPE total periode per toko (%)": wape_period_store,
            "Akurasi total periode per toko (%)": 100 - wape_period_store,
        }

    out = pd.DataFrame([
        score("Global LightGBM (aplikasi)", pred),
        score("Seasonal Naive 7 hari", naive),
        score("Rata-rata bergerak 7 hari", avg7),
        score("Rata-rata bergerak 28 hari", avg28),
    ]).round(3)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Panel: {n:,} seri x {t} hari; toko: {len(unique_stores):,}")
    print(f"Training target sampai {dates[cut].date()} | Uji: {dates[eval_days[0]].date()} s/d {dates[eval_days[-1]].date()}")
    print(f"Seri latih: {n_train:,} | Seri evaluasi: {n:,} | Evaluasi toko-hari: {len(unique_stores)*len(eval_days):,} sel")
    print(out.to_string(index=False))
    print(f"Hasil disimpan: {os.path.abspath(args.output)}")
    print("CSV tidak memiliki label stockout; hasil ini bukan evaluasi latent demand resmi paper.")


if __name__ == "__main__":
    main()
