"""
buat_fitur.py - Fitur direct multi-horizon untuk FreshRetailNet-50K.

Cara pakai (cek fitur saja; pelatihan memanggil fungsi di file ini langsung):
    python buat_fitur.py hasil/panel_bersih.parquet

Ide: untuk meramal 7 hari ke depan dari tanggal asal (hari terakhir yang penjualannya diketahui),
dilatih 7 model. Model hari ke-h hanya memakai penjualan yang berumur >= h hari dari tanggal target,
jadi semua fitur penjualan tersedia pada tanggal asal (tidak ada kebocoran).
Diskon, flag promo, libur, cuaca, dan kalender dianggap diketahui di muka (sama seperti TFT/DLinear di paper).

Panel harus lengkap (setiap seri toko-produk punya semua tanggal), urut store_id, product_id, dt.
Semua perhitungan memakai array numpy (N seri x T hari) supaya cepat.
"""
import numpy as np
import pandas as pd

import os
import sys

from konfig import BUKAN_FITUR, DIKETAHUI, K, KATEGORI as KAT, TARGET


def geser(A, L):
    """Geser ke kanan sepanjang sumbu waktu: nilai hari t = nilai hari t-L (NaN di awal)."""
    B = np.full_like(A, np.nan)
    if L < A.shape[1]:
        B[:, L:] = A[:, :A.shape[1] - L]
    return B


def rolling(A, w, minp, fungsi="mean"):
    """Rolling sepanjang waktu untuk tiap seri (baris)."""
    r = pd.DataFrame(A.T).rolling(w, min_periods=minp)
    return (r.mean() if fungsi == "mean" else r.std()).to_numpy(dtype=np.float32).T


def expanding_mean(A):
    v = np.nan_to_num(A); n = (~np.isnan(A)).astype(np.float32)
    cs, cn = np.cumsum(v, axis=1), np.cumsum(n, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cn > 0, cs / cn, np.nan).astype(np.float32)


def agregat(A, grup):
    """Rata-rata antar-seri per grup (mis. produk di semua toko) per hari, dikembalikan ke bentuk (N, T)."""
    g = pd.DataFrame(A).groupby(grup).mean()
    return g.loc[grup].to_numpy(dtype=np.float32)


def siapkan_panel(df, asal):
    """df: panel lengkap. asal: tanggal asal (str) = hari terakhir yang penjualannya diketahui.
    Mengembalikan dict array (N, T) + info seri. Penjualan dan stockout setelah `asal` di-NaN-kan."""
    df = df.sort_values(K + ["dt"]).reset_index(drop=True)
    tanggal = np.array(sorted(df["dt"].unique()))
    T = len(tanggal); N = len(df) // T
    assert N * T == len(df), "panel tidak lengkap"
    tahu = tanggal <= asal
    P = {"tanggal": tanggal, "N": N, "T": T, "asal": asal}
    y = df[TARGET].to_numpy(np.float32).reshape(N, T).copy()
    so = df["stock_hour6_22_cnt"].to_numpy(np.float32).reshape(N, T).copy()
    P["y_asli"] = y.copy(); P["so_asli"] = so.copy()
    y[:, ~tahu] = np.nan; so[:, ~tahu] = np.nan
    P["y"], P["so"] = y, so
    if "jam_stockout_sore" in df.columns:          # jumlah jam stok habis pukul 18-21 (dari bersihkan_data.py)
        sore = df["jam_stockout_sore"].to_numpy(np.float32).reshape(N, T).copy()
        sore[:, ~tahu] = np.nan
        P["so_sore"] = sore
    for c in DIKETAHUI:
        P[c] = df[c].to_numpy(np.float32).reshape(N, T)
    seri = df.iloc[::T][KAT].reset_index(drop=True)
    P["seri"] = seri
    return P


def fitur_horizon(P, h):
    """Matriks fitur (N, T, F) untuk model hari ke-h (semua info penjualan berumur >= h hari)."""
    y, so = P["y"], P["so"]
    F = {}
    lags = sorted({h, h + 1, h + 2, 7, 14, 21, 28}) if h < 7 else [7, 8, 9, 14, 21, 28]
    for L in lags:
        F[f"lag_{L}"] = geser(y, L)
    s = geser(y, h)
    for w in (3, 7, 14, 28):
        F[f"rolling_mean_{w}"] = rolling(s, w, max(2, w // 2))
    for w in (7, 28):
        F[f"rolling_std_{w}"] = rolling(s, w, max(2, w // 2), "std")
    y_ok = np.where(so == 0, y, np.nan)          # penjualan hari tanpa stockout saja (tidak tersensor)
    s_ok = geser(y_ok, h)
    F["rolling_mean_7_tanpa_stockout"] = rolling(s_ok, 7, 2)
    F["rolling_mean_28_tanpa_stockout"] = rolling(s_ok, 28, 5)
    F["mean_hari_sama"] = np.nanmean(np.stack([geser(y, L) for L in (7, 14, 21, 28)]), axis=0)
    F["mean_hari_sama_tanpa_stockout"] = np.nanmean(np.stack([geser(y_ok, L) for L in (7, 14, 21, 28)]), axis=0)
    F["rasio_mean7_28"] = F["rolling_mean_7"] / (F["rolling_mean_28"] + 0.01)
    s_so = geser(so, h)
    F["stockout_jam_lag_h"] = s_so
    F["rolling_stockout_jam_7"] = rolling(s_so, 7, 3)
    F["porsi_hari_stockout_28"] = rolling((s_so > 0).astype(np.float32) + np.where(np.isnan(s_so), np.nan, 0), 28, 7)
    if "so_sore" in P:
        F["stockout_sore_lag_h"] = geser(P["so_sore"], h)
    # rata-rata saat promo vs tidak (riwayat >= h hari)
    akt = P["activity_flag"]
    for f, nama in [(1, "promo"), (0, "nonpromo")]:
        F[f"rata_{nama}_hist"] = geser(expanding_mean(np.where(akt == f, y, np.nan)), h)
    # agregat produk (semua toko) dan toko (semua produk), berumur >= h hari
    pid = P["seri"]["product_id"].to_numpy(); sid = P["seri"]["store_id"].to_numpy()
    prod = agregat(s, pid); toko = agregat(s, sid)
    F["produk_rolling_mean_7"] = rolling(prod, 7, 3)
    F["produk_rasio_7_28"] = F["produk_rolling_mean_7"] / (rolling(prod, 28, 7) + 0.01)
    F["toko_rolling_mean_7"] = rolling(toko, 7, 3)
    F["toko_rasio_7_28"] = F["toko_rolling_mean_7"] / (rolling(toko, 28, 7) + 0.01)
    F["porsi_seri_di_produk"] = F["rolling_mean_28"] / (rolling(prod, 28, 7) + 0.01)
    # diskon (diketahui di muka)
    d = P["discount"]
    with np.errstate(invalid="ignore", divide="ignore"):
        med = np.nanmedian(d, axis=1, keepdims=True)
        F["harga_relatif_diskon"] = np.where(med > 0, d / med, np.nan)
        F["diskon_vs_7hari_lalu"] = d / (rolling(geser(d, 1), 7, 3) + 1e-3)
        F["diskon_vs_produk_hari_ini"] = d / (agregat(d, pid) + 1e-3)
        F["diskon_saat_lag_h"] = geser(d, h)
    for c in DIKETAHUI:
        F[c] = P[c]
    t = pd.to_datetime(P["tanggal"])
    F["hari_dalam_minggu"] = np.broadcast_to(np.asarray(t.dayofweek, dtype=np.float32), y.shape)
    F["akhir_pekan"] = np.broadcast_to(np.asarray(t.dayofweek >= 5, dtype=np.float32), y.shape)
    F["tanggal"] = np.broadcast_to(np.asarray(t.day, dtype=np.float32), y.shape)
    return F


def ke_tabel(P, F, kolom_hari):
    """Ambil fitur pada hari-hari tertentu (indeks kolom), jadi DataFrame baris (seri, hari)."""
    N = P["N"]; idx = np.asarray(kolom_hari)
    out = {k: np.asarray(v[:, idx], dtype=np.float32).ravel() for k, v in F.items()}
    X = pd.DataFrame(out)
    seri = P["seri"].loc[np.repeat(np.arange(N), len(idx))].reset_index(drop=True)
    X = pd.concat([seri, X], axis=1)
    X["dt"] = np.tile(P["tanggal"][idx], N)
    X[TARGET] = P["y_asli"][:, idx].ravel()
    X["stock_hour6_22_cnt"] = P["so_asli"][:, idx].ravel()
    return X


def data_horizon(P, h):
    """Data latih (hari <= asal, tanpa stockout, riwayat cukup) dan baris target (hari asal + h)."""
    F = fitur_horizon(P, h)
    tanggal = P["tanggal"]; asal = P["asal"]
    j_asal = int(np.where(tanggal == asal)[0][0])
    hari_latih = np.arange(0, j_asal + 1)
    L = ke_tabel(P, F, hari_latih)
    L = L[L["rolling_mean_28"].notna() & (L["stock_hour6_22_cnt"] == 0)].reset_index(drop=True)
    U = ke_tabel(P, F, [j_asal + h]) if j_asal + h < len(tanggal) else None
    return L, U


def fitur_kolom(X):
    return [c for c in X.columns if c not in BUKAN_FITUR]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Cara pakai: python buat_fitur.py hasil/panel_bersih.parquet")
    import warnings
    warnings.filterwarnings("ignore")
    from konfig import ASAL_UJI
    P = siapkan_panel(pd.read_parquet(sys.argv[1]), ASAL_UJI)
    baris = [f"Panel: {P['N']:,} seri x {P['T']} hari, tanggal asal {ASAL_UJI}"]
    for h in (1, 7):
        L, U = data_horizon(P, h)
        kol = fitur_kolom(L)
        baris.append(f"Model hari ke-{h}: {len(L):,} baris latih, {len(kol)} fitur: {', '.join(kol)}")
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hasil"); os.makedirs(folder, exist_ok=True)
    open(os.path.join(folder, "ringkasan_fitur.txt"), "w", encoding="utf-8").write("\n".join(baris) + "\n")
    print("\n".join(baris))
