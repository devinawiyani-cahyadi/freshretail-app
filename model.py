"""
Modul Machine Learning untuk prediksi penjualan & rekomendasi stok (versi 2).

Input tetap sama: tanggal, produk, jumlah terjual per hari (harga opsional, tidak dipakai model).

Metode utama: MODEL GLOBAL LightGBM berbasis riwayat penjualan
  - Satu model dilatih dari SEMUA produk sekaligus (belajar pola lintas produk), bukan satu model per produk.
  - Fitur (semua hanya dari data yang sudah diketahui saat meramal):
      * lag penjualan berumur >= horizon (L .. L+6 hari lalu),
      * rata-rata hari yang sama (4 dan 8 minggu terakhir),
      * rata-rata bergulir 7/14/28/56/112/364 hari, simpangan baku dan porsi hari tanpa penjualan 28 hari,
      * rata-rata sejak awal, hari sejak terakhir laku, faktor hari, tren pendek (rata 7 / rata 28), umur produk,
      * kalender: hari dalam minggu, tanggal, bulan, hari ke- dalam tahun, tanggal gajian.
  - Empat model per rentang horizon (direct multi-horizon): hari 1 memakai data sampai kemarin, hari 2-7 fitur berumur >= 7 hari,
    hari 8-14 >= 14 hari, hari 15-28 >= 28 hari. Lebih dari 28 hari: rekursif per blok 28 hari
    (ramalan blok sebelumnya dipakai sebagai riwayat).
  - Objektif Tweedie (cocok untuk penjualan harian yang sering nol), tidak pernah negatif.

Fallback (data pendek, < MIN_HARI_GLOBAL hari, atau data latih global terlalu sedikit):
  Exponential smoothing pada data yang sudah dibersihkan dari pola mingguan, lalu dikalikan faktor hari.
  Riwayat < HARI_CAMPUR (180) hari: ramalan = rata-rata model global dan exponential smoothing (lebih stabil).

Evaluasi: 20% hari terakhir tiap produk jadi data uji (model global dilatih hanya dengan data sebelum
titik potong masing-masing produk). Tiap hari uji diramal 1 hari ke depan dari data aktual sampai kemarin
(rolling, sesuai lead time 1 hari), lalu model dilatih ulang dengan seluruh data untuk prediksi.
Uji di M5 (Walmart, 30.490 deret): lihat folder uji_m5/.
"""
import math
import os
import threading

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MIN_DAYS = 14            # minimal jumlah hari data agar model bisa dilatih
MIN_HARI_GLOBAL = 56     # produk lebih pendek dari ini memakai fallback ES mingguan
HARI_CAMPUR = 180        # riwayat < 180 hari: ramalan = rata-rata model global dan ES mingguan
MIN_BARIS_GLOBAL = 300   # minimal baris latih (bucket 28 hari) agar model global dipakai
TRAIN_DAYS = 730         # hanya 2 tahun terakhir dipakai melatih (cukup, dan lebih cepat)
MAX_ROWS = 3_000_000     # batas baris latih per model (hanya tercapai pada data sebesar M5)
BUCKETS = ((1, 1), (7, 7), (14, 14), (28, 28))   # (horizon maksimum, umur lag minimum L); hari ke-1 memakai data sampai kemarin
BLOK = 28
# Data sangat besar (mis. 50.000 seri): model global cukup dilatih dari contoh acak sebanyak ini (waktu latih tidak ikut membengkak).
# Model tetap dipakai untuk SEMUA produk, karena fitur sudah dinormalisasi per produk.
MAX_SERI_LATIH = int(os.environ.get("MAX_SERI_LATIH", "2000"))
WINDOWS = (7, 14, 28, 56, 112, 364)
HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

_MODEL_CACHE = {}   # hasil per produk (kunci = isi deret + isi data global)
_BUNDLE_CACHE = {}  # model global yang sudah dilatih (kunci = sidik jari semua produk)
_CACHE_MAX = 128
_LOCK = threading.Lock()


def daily_series(df):
    """Ubah data transaksi menjadi deret harian (hari tanpa penjualan = 0)."""
    s = df.groupby("date")["quantity"].sum().sort_index()
    idx = pd.date_range(s.index.min(), s.index.max(), freq="D")
    return s.reindex(idx, fill_value=0.0).astype(float)


# ---------------------------------------------------------------- panel & fitur
class Panel:
    """Matriks penjualan harian (produk x tanggal), NaN di luar rentang tiap produk."""

    def __init__(self, Y, dates):
        self.Y = np.asarray(Y, dtype=np.float64)
        self.dates = pd.DatetimeIndex(dates)
        ok = ~np.isnan(self.Y)
        self.start = np.argmax(ok, axis=1)
        self.end = self.Y.shape[1] - 1 - np.argmax(ok[:, ::-1], axis=1)
        self._cal()
        self.refresh()

    @classmethod
    def from_dict(cls, series_dict):
        names = list(series_dict)
        lo = min(s.index[0] for s in series_dict.values())
        hi = max(s.index[-1] for s in series_dict.values())
        dates = pd.date_range(lo, hi, freq="D")
        Y = np.full((len(names), len(dates)), np.nan)
        for i, nm in enumerate(names):
            s = series_dict[nm]
            a = (s.index[0] - lo).days
            Y[i, a:a + len(s)] = s.values
        p = cls(Y, dates)
        p.names = names
        return p

    def _cal(self):
        d = self.dates
        day = np.asarray(d.day)
        self.cal = np.column_stack([np.asarray(d.dayofweek), day, np.asarray(d.month), np.asarray(d.dayofyear),
                                    ((day >= 25) | (day <= 3)).astype(int)]).astype(np.float32)

    def extend(self, days):
        if days > 0:
            self.Y = np.hstack([self.Y, np.full((self.Y.shape[0], days), np.nan)])
            self.dates = pd.date_range(self.dates[0], periods=self.Y.shape[1], freq="D")
            self._cal()

    def refresh(self):
        Y = self.Y
        ok = ~np.isnan(Y)
        Y0 = np.where(ok, Y, 0.0)
        z = lambda a: np.hstack([np.zeros((Y.shape[0], 1)), np.cumsum(a, axis=1)])
        self.C, self.C2 = z(Y0), z(Y0 * Y0)
        self.K, self.Z = z(ok.astype(np.float64)), z((ok & (Y0 == 0)).astype(np.float64))
        idx = np.where(ok & (Y0 > 0), np.arange(Y.shape[1])[None, :], -1)
        self.lastnz = np.maximum.accumulate(idx, axis=1)


def _win(i, b, w, A):
    """Jumlah A pada jendela [b-w+1, b] (b inklusif)."""
    return A[i, np.maximum(b + 1, 0)] - A[i, np.maximum(b - w + 1, 0)]


def features(P, i, t, L):
    """Fitur untuk pasangan (produk i, tanggal t) yang HANYA memakai data sampai t-L."""
    b = t - L
    Y = P.Y
    cols = [np.where(b - k >= 0, Y[i, np.maximum(b - k, 0)], np.nan) for k in range(7)]
    L7 = int(math.ceil(L / 7) * 7)
    sd = np.column_stack([np.where(t - L7 - 7 * k >= 0, Y[i, np.maximum(t - L7 - 7 * k, 0)], np.nan)
                          for k in range(8)])
    with np.errstate(all="ignore"):
        sd4 = np.nanmean(sd[:, :4], 1) if sd.size else np.zeros(0)
        sd8 = np.nanmean(sd, 1) if sd.size else np.zeros(0)
        cols += [sd4, sd8]
        means = {}
        for w in WINDOWS:
            k = _win(i, b, w, P.K)
            m = _win(i, b, w, P.C) / k
            m[k == 0] = np.nan
            means[w] = m
            cols.append(m)
        k28 = _win(i, b, 28, P.K)
        var = _win(i, b, 28, P.C2) / k28 - means[28] ** 2
        cols.append(np.sqrt(np.maximum(var, 0)))
        cols.append(_win(i, b, 28, P.Z) / k28)
        bb = np.maximum(b + 1, 0)
        cols.append(P.C[i, bb] / P.K[i, bb])
        ln = P.lastnz[i, np.maximum(b, 0)]
        cols.append(np.where((b >= 0) & (ln >= 0), b - ln, np.nan))
        cols.append(sd8 / means[56])
        cols.append(means[7] / means[28])
    cols.append((t - P.start[i]).astype(np.float64))
    X = np.column_stack(cols).astype(np.float32)
    return np.hstack([X, P.cal[t]])


FITUR = ([f"lag_{k}" for k in range(7)] + ["hari_sama_4mg", "hari_sama_8mg"] + [f"rata{w}" for w in WINDOWS]
         + ["std28", "porsi_nol28", "rata_semua", "hari_sejak_laku", "faktor_hari", "tren_7_28", "umur",
            "hari_minggu", "tanggal", "bulan", "hari_tahun", "gajian"])


def _train_pairs(P, cutoff, L, rng):
    ii, tt = [], []
    for i in range(P.Y.shape[0]):
        lo = max(P.start[i] + L, cutoff[i] - TRAIN_DAYS + 1)
        if cutoff[i] >= lo:
            t = np.arange(lo, cutoff[i] + 1)
            ii.append(np.full(len(t), i))
            tt.append(t)
    if not ii:
        return np.zeros(0, int), np.zeros(0, int)
    ii, tt = np.concatenate(ii), np.concatenate(tt)
    ok = ~np.isnan(P.Y[ii, tt])
    ii, tt = ii[ok], tt[ok]
    if len(ii) > MAX_ROWS:
        s = np.sort(rng.choice(len(ii), MAX_ROWS, replace=False))
        ii, tt = ii[s], tt[s]
    return ii, tt


def _learner(n_rows, seed=42):
    try:
        import lightgbm as lgb
    except ImportError:   # cadangan tanpa dependensi tambahan
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=500,
                                             max_leaf_nodes=127 if n_rows > 200000 else 31,
                                             min_samples_leaf=max(20, min(200, n_rows // 2000)),
                                             l2_regularization=1.0, early_stopping=False, random_state=seed)
    if n_rows > 200000:      # data besar (mis. M5)
        n_est, lr, leaves = 600, 0.03, 127
    elif n_rows > 20000:     # data menengah
        n_est, lr, leaves = 300, 0.05, 31
    else:                    # data kecil: model sederhana supaya tidak overfit
        n_est, lr, leaves = 150, 0.05, 7
    return lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.1, n_estimators=n_est,
                             learning_rate=lr, num_leaves=leaves, min_child_samples=max(20, min(200, n_rows // 15)),
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                             verbose=-1, random_state=seed, n_jobs=-1)


_LEVEL_COLS = list(range(0, 16)) + [17]


def _scale(X):
    s = X[:, 11].astype(np.float64)                   # rata-rata 28 hari
    alt = X[:, 17].astype(np.float64)                 # rata-rata sejak awal
    s = np.where(np.isfinite(s) & (s > 0), s, np.where(np.isfinite(alt) & (alt > 0), alt, 1.0))
    return s


def _norm(X):
    """Skala per produk: fitur level dibagi rata-rata 28 hari, supaya pola relatif bisa dipelajari lintas produk."""
    s = _scale(X)
    Xn = X.copy()
    Xn[:, _LEVEL_COLS] = X[:, _LEVEL_COLS] / s[:, None]
    return np.hstack([Xn, np.log(s)[:, None].astype(np.float32)]), s


class GlobalModel:
    """Empat model LightGBM (satu per rentang horizon) yang dilatih dari semua produk."""

    def __init__(self, seed=42):
        self.seed = seed
        self.models = {}
        self.n_rows = 0

    def fit(self, P, cutoff=None):
        cutoff = P.end.copy() if cutoff is None else np.asarray(cutoff)
        rng = np.random.default_rng(self.seed)
        for _, L in BUCKETS:
            i, t = _train_pairs(P, cutoff, L, rng)
            m = _learner(len(i), self.seed)
            Xn, s = _norm(features(P, i, t, L))
            m.fit(Xn, P.Y[i, t] / s, sample_weight=s)
            self.models[L] = m
            self.n_rows = max(self.n_rows, len(i))
        return self

    def _pred(self, L, X):
        Xn, s = _norm(X)
        return np.clip(self.models[L].predict(Xn) * s, 0, None)

    def forecast(self, P, origin, H):
        """Ramal hari ke-1..H setelah origin (indeks kolom) untuk tiap produk. Mengubah P."""
        origin = np.asarray(origin)
        n = P.Y.shape[0]
        P.extend(int(origin.max()) + H + 1 - P.Y.shape[1])
        for r in range(n):
            P.Y[r, origin[r] + 1:] = np.nan
        P.refresh()
        out = np.zeros((n, H))
        rows = np.arange(n)
        lo = 1
        for hmax, L in BUCKETS:                      # blok pertama: langsung dari data asli
            hs = np.arange(lo, min(hmax, H) + 1)
            if len(hs):
                ii, hh = np.repeat(rows, len(hs)), np.tile(hs, n)
                out[ii, hh - 1] = self._pred(L, features(P, ii, origin[ii] + hh, L))
            lo = hmax + 1
        h0 = BLOK + 1
        while h0 <= H:                               # blok berikutnya: rekursif per 28 hari
            for r in range(n):
                P.Y[r, origin[r] + 1:origin[r] + h0] = out[r, :h0 - 1]
            P.refresh()
            hs = np.arange(h0, min(h0 + BLOK - 1, H) + 1)
            ii, hh = np.repeat(rows, len(hs)), np.tile(hs, n)
            out[ii, hh - 1] = self._pred(BLOK, features(P, ii, origin[ii] + hh, BLOK))
            h0 += BLOK
        return out

    def fitted(self, P, r, cols):
        """Nilai dugaan untuk tanggal yang sudah lewat (ramal 1 hari ke depan: fitur dari data sampai hari sebelumnya)."""
        return self._pred(1, features(P, np.full(len(cols), r), np.asarray(cols), 1))


# ---------------------------------------------------------------- fallback
class WeeklyES:
    """Exponential smoothing pada data tanpa pola mingguan, dikali faktor hari (untuk data pendek)."""

    def fit(self, series):
        y = series.values.astype(float)
        dow = np.asarray(series.index.dayofweek)
        rec = slice(max(0, len(y) - 56), len(y))
        mu = y[rec].mean()
        f = np.ones(7)
        if mu > 0:
            for d in range(7):
                v = y[rec][dow[rec] == d]
                if len(v) >= 2:
                    f[d] = max(v.mean() / mu, 0.05)
        x = y / f[dow]
        best = None
        for a in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
            lv, sse, fit = x[0], 0.0, np.empty(len(x))
            for k, v in enumerate(x):
                fit[k] = lv
                sse += (v - lv) ** 2 if k else 0
                lv = a * v + (1 - a) * lv
            if best is None or sse < best[0]:
                best = (sse, a, lv, fit)
        self.alpha, self.level, self.f = best[1], best[2], f
        self.fit_vals = pd.Series(best[3] * f[dow], index=series.index)
        return self


# ---------------------------------------------------------------- pembungkus per produk
class SalesForecaster:
    """Model untuk SATU produk: predict(dates) seperti versi lama (hari lalu = nilai dugaan, hari depan = ramalan)."""

    def __init__(self, series, global_model=None):
        self.series = series
        self.gm = global_model
        self.es = WeeklyES().fit(series)
        # bobot model global: 1 untuk riwayat panjang, 0,5 (dicampur ES) untuk riwayat pendek, 0 tanpa model global
        self.w = 0.0 if global_model is None else (1.0 if len(series) >= HARI_CAMPUR else 0.5)
        if self.w == 1.0:
            self.method = "Model global LightGBM (lag, rata-rata bergulir, hari yang sama, kalender)"
        elif self.w > 0:
            self.method = "Rata-rata model global LightGBM dan exponential smoothing mingguan (riwayat < 180 hari)"
        else:
            self.method = "Exponential smoothing + faktor hari (data pendek)"
        self._future = pd.Series(dtype=float)

    def _ensure_future(self, upto):
        last = self.series.index[-1]
        H = (upto - last).days
        if H <= len(self._future):
            return
        H = max(H, BLOK)
        idx = pd.date_range(last + pd.Timedelta(days=1), periods=H, freq="D")
        vals = self.es.level * self.es.f[np.asarray(idx.dayofweek)]
        if self.w > 0:
            P = Panel.from_dict({"p": self.series})
            vals = self.w * self.gm.forecast(P, P.end, H)[0] + (1 - self.w) * vals
        self._future = pd.Series(np.clip(vals, 0, None), index=idx)

    def predict(self, dates):
        dates = pd.DatetimeIndex(dates)
        s = self.series
        out = np.zeros(len(dates))
        fut = dates > s.index[-1]
        if fut.any():
            self._ensure_future(dates[fut].max())
            out[fut] = self._future.reindex(dates[fut]).values
        past = (~fut) & (dates >= s.index[0])
        if past.any():
            out[past] = self.es.fit_vals.reindex(dates[past]).values
            if self.w > 0:
                P = Panel.from_dict({"p": s})
                out[past] = self.w * self.gm.fitted(P, 0, (dates[past] - s.index[0]).days) + (1 - self.w) * out[past]
        return np.clip(out, 0, None)


# ---------------------------------------------------------------- pelatihan + evaluasi
def _fingerprint(s):
    return (len(s), s.index[0], s.index[-1], round(float(s.sum()), 4), int(pd.util.hash_pandas_object(s).sum()))


def _fingerprint_cepat(s):
    """Sidik jari murni numpy (puluhan kali lebih cepat dari hash_pandas_object) untuk kunci cache puluhan ribu seri."""
    v = s.values
    return (len(s), s.index[0], s.index[-1], round(float(v.sum()), 4), round(float(np.dot(v, np.arange(len(v)))), 4))


def _kunci_semua(semua, cache=None):
    """Sidik jari seluruh data (dipakai sebagai kunci cache). Menghitungnya O(jumlah produk), jadi untuk dict besar yang
    sama (objek yang sama = data yang sama) hasilnya diingat di cache sesi, bukan dihitung ulang tiap produk."""
    if cache is not None and len(semua) > 8:
        memo = cache.get("_kunci")
        if memo is not None and memo[0] is semua:
            return memo[1]
    kunci = tuple(sorted((str(p), _fingerprint_cepat(s)) for p, s in semua.items()))
    if cache is not None and len(semua) > 8:
        cache["_kunci"] = (semua, kunci)
    return kunci


def bundle_siap(semua, cache=None):
    """True kalau model global untuk data ini sudah dilatih (tidak melatih apa pun, tidak menunggu kunci)."""
    bc = _BUNDLE_CACHE if cache is None else cache.get("_bundle", {})
    return _kunci_semua(semua, cache) in bc


def clear_cache():
    _MODEL_CACHE.clear()
    _BUNDLE_CACHE.clear()


def _test_n(n):
    return max(7, int(n * 0.2))


def _build_bundle(semua):
    """Latih model global 2x: (1) hanya data sebelum titik uji tiap produk -> metrik jujur, (2) semua data -> prediksi."""
    names = [p for p, s in semua.items() if len(s) >= MIN_DAYS]
    bundle = {"final": None, "eval": {}, "gm_eval": None}
    if not names:
        return bundle
    if len(names) > MAX_SERI_LATIH:          # contoh acak (tetap/deterministik); sisanya diramal dengan model yang sama
        pilih = np.random.default_rng(42).choice(len(names), MAX_SERI_LATIH, replace=False)
        names = [names[i] for i in sorted(pilih)]
    P = Panel.from_dict({p: semua[p] for p in names})
    n = P.end - P.start + 1
    cut = P.end - np.array([_test_n(k) for k in n])
    rows_eval = sum(max(0, c - (s + BLOK) + 1) for s, c in zip(P.start, cut))
    rows_full = sum(max(0, e - (s + BLOK) + 1) for s, e in zip(P.start, P.end))
    if rows_full >= MIN_BARIS_GLOBAL:
        bundle["final"] = GlobalModel().fit(P)
    if rows_eval >= MIN_BARIS_GLOBAL:
        gm = GlobalModel().fit(P, cut)
        bundle["gm_eval"] = gm
        # Uji ramal 1 hari ke depan (rolling): tiap hari uji diramal dari data aktual sampai kemarin.
        # Fitur hanya memakai data <= t-1 dan model hanya dilatih sampai titik potong, jadi tidak ada kebocoran.
        ii = np.concatenate([np.full(P.end[r] - cut[r], r) for r in range(len(names))])
        tt = np.concatenate([np.arange(cut[r] + 1, P.end[r] + 1) for r in range(len(names))])
        pred = gm._pred(1, features(P, ii, tt, 1))
        pos = 0
        for r, p in enumerate(names):
            k = int(P.end[r] - cut[r])
            bundle["eval"][p] = pred[pos:pos + k]
            pos += k
    return bundle


def _eval_sendiri(gm, series):
    """Ramalan 1 hari ke depan (rolling) pada 20% hari terakhir SATU produk, dengan model uji (dilatih sebelum titik potong).
    Dipakai untuk produk yang tidak masuk contoh latih; hasilnya sama jujurnya dengan produk di dalam contoh."""
    P = Panel.from_dict({"p": series})
    n = len(series)
    cut = n - 1 - _test_n(n)
    tt = np.arange(cut + 1, n)
    return gm._pred(1, features(P, np.zeros(len(tt), dtype=int), tt, 1))


def _get_bundle(semua, cache=None):
    """Model global. `cache` (dict) = cache milik satu sesi; kalau kosong dipakai cache global modul."""
    key = _kunci_semua(semua, cache)
    bc = _BUNDLE_CACHE if cache is None else cache.setdefault("_bundle", {})
    with _LOCK:
        b = bc.get(key)
        if b is None:
            b = _build_bundle(semua)
            if len(bc) >= 4:
                bc.clear()
            bc[key] = b
    return b


def train_and_evaluate(series, cache_key=None, semua=None, cache=None):
    """Latih model, hitung akurasi pada data uji, lalu latih ulang dengan semua data.
    semua = {nama_produk: deret harian} semua produk di aplikasi (untuk model global lintas produk).
    Kalau cache_key diberikan (mis. nama produk), hasil disimpan dan dipakai ulang selama datanya sama.
    `cache` (dict) = cache milik satu sesi (dibuang bersama sesinya); kalau kosong dipakai cache global modul."""
    mc = _MODEL_CACHE if cache is None else cache.setdefault("_hasil", {})
    name = cache_key if cache_key is not None else "_produk_"
    if semua is None or name not in semua or _fingerprint(semua[name]) != _fingerprint(series):
        semua = {name: series}
    if cache_key is not None:
        key = (cache_key, _fingerprint(series), _kunci_semua(semua, cache))
        hit = mc.get(key)
        if hit is not None:
            return hit
    n = len(series)
    test_n = _test_n(n)
    train, test = series.iloc[:-test_n], series.iloc[-test_n:]
    pakai_global = n >= MIN_HARI_GLOBAL
    bundle = _get_bundle(semua, cache) if pakai_global else {"final": None, "eval": {}}

    if pakai_global and bundle["final"] is not None and (name in bundle["eval"] or bundle.get("gm_eval") is not None):
        w = 1.0 if len(train) >= HARI_CAMPUR else 0.5
        pg = bundle["eval"][name] if name in bundle["eval"] else _eval_sendiri(bundle["gm_eval"], series)
        pred = w * pg + (1 - w) * SalesForecaster(train).predict(test.index)
        final = SalesForecaster(series, bundle["final"])
    else:
        pred = SalesForecaster(train).predict(test.index)
        final = SalesForecaster(series)
    err = test.values - pred

    mae = float(mean_absolute_error(test.values, pred))
    rmse = float(math.sqrt(mean_squared_error(test.values, pred)))
    r2 = float(r2_score(test.values, pred)) if test.var() > 0 else None
    mean_actual = float(test.mean())
    accuracy = max(0.0, 1 - mae / mean_actual) * 100 if mean_actual > 0 else None
    sigma = float(np.std(err, ddof=1)) if len(err) > 1 else rmse
    recent = series.iloc[-90:]
    slope = float(np.polyfit(np.arange(len(recent)), recent.values, 1)[0]) if len(recent) >= 2 else 0.0

    metrics = {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "accuracy": accuracy,
        "sigma": sigma,
        "bias": float(pred.sum() / test.sum() - 1) * 100 if test.sum() > 0 else None,
        "train_days": len(train),
        "test_days": test_n,
        "slope": slope,  # tren 90 hari terakhir (unit/hari)
        "method": final.method,
        "n_products": len(semua),
        "test_dates": [d.strftime("%Y-%m-%d") for d in test.index],
        "test_actual": [float(v) for v in test.values],
        "test_pred": [round(float(v), 2) for v in pred],
    }
    hasil = (final, metrics)
    if cache_key is not None:
        if len(mc) >= _CACHE_MAX:
            mc.clear()
        mc[key] = hasil
    return hasil


def stockout_date(future_forecast, current_stock):
    """Tanggal pertama ketika total prediksi penjualan melebihi stok."""
    cum = future_forecast.cumsum()
    hit = cum[cum > current_stock]
    return hit.index[0] if len(hit) else None


def recommend(series, model, metrics, target, coverage=7, current_stock=None, z=1.65, lead_time_std=0.0):
    """
    Rekomendasi stok untuk tanggal target.
      - demand       : total prediksi penjualan selama `coverage` hari mulai tanggal target
      - safety stock : z * sqrt(coverage * sigma_error^2 + rata2_harian^2 * sigma_lead_time^2)
                       (z=1.65 -> service level 95%; rumus yang sama dengan simulasi stok di pipeline_model.
                        Kalau lead_time_std = 0 hasilnya sama dengan rumus lama z * sigma * sqrt(coverage))
      - level stok   : demand + safety stock
      - order        : level stok - perkiraan sisa stok pada tanggal target
    """
    last = series.index[-1]
    target = pd.Timestamp(target).normalize()
    end = target + pd.Timedelta(days=coverage - 1)
    start = min(last + pd.Timedelta(days=1), target)
    dates = pd.date_range(start, end, freq="D")
    fc = pd.Series(model.predict(dates), index=dates)

    window = fc[fc.index >= target]
    demand = float(window.sum())
    avg = demand / max(coverage, 1)
    safety = float(z * math.sqrt(coverage * metrics["sigma"] ** 2 + avg ** 2 * lead_time_std ** 2))
    level = int(math.ceil(demand + safety))
    pre_demand = float(fc[(fc.index > last) & (fc.index < target)].sum())

    res = {
        "last_date": last,
        "target_date": target,
        "window_end": end,
        "coverage": coverage,
        "pred_on_target": float(fc.loc[target]),
        "demand": demand,
        "safety": safety,
        "lead_time_std": lead_time_std,
        "recommended_level": level,
        "pre_demand": pre_demand,
        "forecast": fc,
        "window": window,
        "projected": None,
        "order_qty": level,
        "stockout_date": None,
    }
    if current_stock is not None:
        projected = current_stock - pre_demand
        res["projected"] = projected
        res["order_qty"] = max(0, int(math.ceil(level - max(projected, 0))))
        res["stockout_date"] = stockout_date(fc[fc.index > last], current_stock)
    return res


def generate_sample(days=365, end=None, seed=42):
    """Data contoh 1 tahun: tren, pola mingguan, efek gajian, musim + noise."""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(end) if end else pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    dates = pd.date_range(end=end, periods=days, freq="D")
    dow = np.asarray(dates.dayofweek)
    day = np.asarray(dates.day)
    doy = np.asarray(dates.dayofyear)
    weekly = np.array([0.9, 0.85, 0.9, 0.95, 1.1, 1.3, 1.25])
    t = np.arange(days)

    # nama, rata-rata harian awal, tren/hari, harga, stok saat ini
    specs = [
        ("Beras 5kg", 40, 0.03, 68000, 300),
        ("Minyak Goreng 1L", 60, 0.05, 18000, 200),
        ("Gula Pasir 1kg", 30, -0.01, 16000, 250),
    ]
    rows, stocks = [], []
    for name, base, slope, price, stock in specs:
        lam = (base + slope * t) * weekly[dow] * (1 + 0.15 * np.sin(2 * np.pi * doy / 365.25))
        lam = lam * np.where((day >= 25) | (day <= 3), 1.15, 1.0)
        qty = rng.poisson(np.clip(lam, 0.1, None))
        rows += [(d.strftime("%Y-%m-%d"), name, float(q), float(price)) for d, q in zip(dates, qty)]
        stocks.append((name, float(stock), float(base * 3), 3))
    return rows, stocks
