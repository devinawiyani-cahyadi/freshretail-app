/*
 * StokPintar — modul Machine Learning (berjalan langsung di browser).
 *
 * Model hybrid (sama seperti versi Python/scikit-learn di model.py):
 *   1. Linear Regression     -> tren jangka panjang (naik/turun)
 *   2. Random Forest Regressor -> pola musiman dari residual tren:
 *      hari dalam minggu, akhir pekan, tanggal, efek gajian, bulan, musim tahunan
 *   Prediksi = tren + pola musiman (minimal 0)
 *
 * Evaluasi: 20% data terakhir = data uji (time-series split), lalu dilatih ulang dengan semua data.
 */
const ML = (() => {
  const DAY = 86400000;
  const MIN_DAYS = 14;
  const HARI = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu'];
  const FEATURE_NAMES = ['hari_minggu', 'akhir_pekan', 'tanggal', 'gajian', 'bulan', 'musim_sin', 'musim_cos'];

  // ---------- tanggal (dihitung sebagai nomor hari UTC) ----------
  const toDay = s => Math.round(Date.UTC(+s.slice(0, 4), +s.slice(5, 7) - 1, +s.slice(8, 10)) / DAY);
  const toStr = d => new Date(d * DAY).toISOString().slice(0, 10);
  function dateParts(d) {
    const dt = new Date(d * DAY);
    const y = dt.getUTCFullYear();
    return {
      dow: (dt.getUTCDay() + 6) % 7,            // Senin = 0
      day: dt.getUTCDate(),
      month: dt.getUTCMonth() + 1,
      doy: d - Math.round(Date.UTC(y, 0, 1) / DAY) + 1,
    };
  }
  function features(d) {
    const p = dateParts(d);
    const a = 2 * Math.PI * p.doy / 365.25;
    return [p.dow, p.dow >= 5 ? 1 : 0, p.day, (p.day >= 25 || p.day <= 3) ? 1 : 0, p.month, Math.sin(a), Math.cos(a)];
  }

  // ---------- random number generator dengan seed (hasil konsisten) ----------
  function rng(seed) {
    return function () {
      seed |= 0; seed = seed + 0x6D2B79F5 | 0;
      let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }

  // ---------- deret penjualan harian (hari tanpa penjualan = 0) ----------
  function dailySeries(sales) {
    const m = new Map();
    let lo = Infinity, hi = -Infinity;
    for (const s of sales) {
      const d = toDay(s.date);
      m.set(d, (m.get(d) || 0) + Number(s.quantity));
      if (d < lo) lo = d;
      if (d > hi) hi = d;
    }
    if (!m.size) return { start: 0, values: [] };
    const values = [];
    for (let d = lo; d <= hi; d++) values.push(m.get(d) || 0);
    return { start: lo, values };
  }

  // ---------- Linear Regression (least squares) ----------
  class LinearRegression {
    fit(x, y) {
      const n = x.length;
      const mx = x.reduce((a, b) => a + b, 0) / n;
      const my = y.reduce((a, b) => a + b, 0) / n;
      let sxy = 0, sxx = 0;
      for (let i = 0; i < n; i++) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) ** 2; }
      this.coef = sxx > 0 ? sxy / sxx : 0;
      this.intercept = my - this.coef * mx;
      return this;
    }
    predict(x) { return this.intercept + this.coef * x; }
  }

  // ---------- Decision Tree Regressor (kriteria: squared error) ----------
  function buildTree(X, y, idx, minLeaf, depth) {
    const n = idx.length;
    let sum = 0, sumSq = 0;
    for (const i of idx) { sum += y[i]; sumSq += y[i] * y[i]; }
    const mean = sum / n;
    const parentSSE = sumSq - sum * sum / n;
    if (n < 2 * minLeaf || depth > 40 || parentSSE <= 1e-9) return { v: mean };

    let best = null, bestGain = 1e-9;
    for (let f = 0; f < X[0].length; f++) {
      const sorted = idx.slice().sort((a, b) => X[a][f] - X[b][f]);
      let ls = 0, lsq = 0;
      for (let k = 0; k < n - 1; k++) {
        const yi = y[sorted[k]];
        ls += yi; lsq += yi * yi;
        const nl = k + 1, nr = n - nl;
        if (nl < minLeaf) continue;
        if (nr < minLeaf) break;
        const a = X[sorted[k]][f], b = X[sorted[k + 1]][f];
        if (a === b) continue;
        const rs = sum - ls, rsq = sumSq - lsq;
        const gain = parentSSE - ((lsq - ls * ls / nl) + (rsq - rs * rs / nr));
        if (gain > bestGain) { bestGain = gain; best = { f, t: (a + b) / 2, k, sorted }; }
      }
    }
    if (!best) return { v: mean };
    return {
      f: best.f, t: best.t,
      l: buildTree(X, y, best.sorted.slice(0, best.k + 1), minLeaf, depth + 1),
      r: buildTree(X, y, best.sorted.slice(best.k + 1), minLeaf, depth + 1),
    };
  }
  function predictTree(node, x) {
    while (node.v === undefined) node = x[node.f] <= node.t ? node.l : node.r;
    return node.v;
  }

  // ---------- Random Forest Regressor (bootstrap + rata-rata banyak pohon) ----------
  class RandomForestRegressor {
    constructor(nEstimators = 100, minSamplesLeaf = 2, seed = 42) {
      Object.assign(this, { nEstimators, minSamplesLeaf, seed });
    }
    fit(X, y) {
      const r = rng(this.seed), n = X.length;
      this.trees = [];
      for (let t = 0; t < this.nEstimators; t++) {
        const idx = Array.from({ length: n }, () => Math.floor(r() * n));
        this.trees.push(buildTree(X, y, idx, this.minSamplesLeaf, 0));
      }
      return this;
    }
    predict(x) {
      let s = 0;
      for (const t of this.trees) s += predictTree(t, x);
      return s / this.trees.length;
    }
  }

  // ---------- Model hybrid ----------
  class SalesForecaster {
    fit(series) {
      this.t0 = series.start;
      const t = series.values.map((_, i) => i);
      const y = series.values;
      this.trend = new LinearRegression().fit(t, y);
      const resid = y.map((v, i) => v - this.trend.predict(i));
      const X = t.map(i => features(series.start + i));
      this.rf = new RandomForestRegressor(100, 2, 42).fit(X, resid);
      return this;
    }
    predict(day) {
      return Math.max(0, this.trend.predict(day - this.t0) + this.rf.predict(features(day)));
    }
  }

  function slice(series, a, b) {
    return { start: series.start + a, values: series.values.slice(a, b) };
  }

  function trainAndEvaluate(series) {
    const n = series.values.length;
    const testN = Math.max(7, Math.floor(n * 0.2));
    const train = slice(series, 0, n - testN), test = slice(series, n - testN, n);
    const m = new SalesForecaster().fit(train);
    const pred = test.values.map((_, i) => m.predict(test.start + i));
    const actual = test.values;
    const err = actual.map((v, i) => v - pred[i]);

    const mae = err.reduce((a, e) => a + Math.abs(e), 0) / testN;
    const rmse = Math.sqrt(err.reduce((a, e) => a + e * e, 0) / testN);
    const mean = actual.reduce((a, b) => a + b, 0) / testN;
    const ssTot = actual.reduce((a, v) => a + (v - mean) ** 2, 0);
    const r2 = ssTot > 0 ? 1 - err.reduce((a, e) => a + e * e, 0) / ssTot : null;
    const accuracy = mean > 0 ? Math.max(0, 1 - mae / mean) * 100 : null;
    const em = err.reduce((a, b) => a + b, 0) / testN;
    const sigma = testN > 1 ? Math.sqrt(err.reduce((a, e) => a + (e - em) ** 2, 0) / (testN - 1)) : rmse;

    const model = new SalesForecaster().fit(series);
    return {
      model,
      metrics: {
        mae, rmse, r2, accuracy, sigma,
        trainDays: n - testN, testDays: testN,
        slope: model.trend.coef,
        testDates: actual.map((_, i) => toStr(test.start + i)),
        testActual: actual,
        testPred: pred.map(v => Math.round(v * 100) / 100),
      },
    };
  }

  function stockoutDate(forecast, currentStock) {
    let cum = 0;
    for (const f of forecast) { cum += f.v; if (cum > currentStock) return f.d; }
    return null;
  }

  /*
   * Rekomendasi stok:
   *   demand       = total prediksi selama `coverage` hari mulai tanggal target
   *   safety stock = z * sigma_error * sqrt(coverage)
   *   level stok   = demand + safety stock
   *   order        = level stok - perkiraan sisa stok pada tanggal target
   */
  function recommend(series, model, metrics, target, coverage = 7, currentStock = null, z = 1.65) {
    const last = series.start + series.values.length - 1;
    const end = target + coverage - 1;
    const start = Math.min(last + 1, target);
    const forecast = [];
    for (let d = start; d <= end; d++) forecast.push({ d, v: model.predict(d) });

    const window = forecast.filter(f => f.d >= target);
    const demand = window.reduce((a, f) => a + f.v, 0);
    const safety = z * metrics.sigma * Math.sqrt(coverage);
    const level = Math.ceil(demand + safety);
    const preDemand = forecast.filter(f => f.d > last && f.d < target).reduce((a, f) => a + f.v, 0);

    const res = {
      last, target, end, coverage, demand, safety, preDemand, forecast, window,
      predOnTarget: forecast.find(f => f.d === target).v,
      recommendedLevel: level, projected: null, orderQty: level, stockout: null,
    };
    if (currentStock !== null) {
      res.projected = currentStock - preDemand;
      res.orderQty = Math.max(0, Math.ceil(level - Math.max(res.projected, 0)));
      res.stockout = stockoutDate(forecast.filter(f => f.d > last), currentStock);
    }
    return res;
  }

  // ---------- data contoh 1 tahun ----------
  function generateSample(endDay, days = 365, seed = 42) {
    const r = rng(seed);
    const gauss = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
    const poisson = lam => {
      if (lam > 30) return Math.max(0, Math.round(lam + Math.sqrt(lam) * gauss()));
      const L = Math.exp(-lam); let k = 0, p = 1;
      do { k++; p *= r(); } while (p > L);
      return k - 1;
    };
    const weekly = [0.9, 0.85, 0.9, 0.95, 1.1, 1.3, 1.25];
    const specs = [
      ['Beras 5kg', 40, 0.03, 68000, 300],
      ['Minyak Goreng 1L', 60, 0.05, 18000, 200],
      ['Gula Pasir 1kg', 30, -0.01, 16000, 250],
    ];
    const rows = [], stocks = [];
    for (const [name, base, slope, price, stock] of specs) {
      for (let t = 0; t < days; t++) {
        const d = endDay - days + 1 + t;
        const p = dateParts(d);
        let lam = (base + slope * t) * weekly[p.dow] * (1 + 0.15 * Math.sin(2 * Math.PI * p.doy / 365.25));
        if (p.day >= 25 || p.day <= 3) lam *= 1.15;
        rows.push({ date: toStr(d), product: name, quantity: poisson(Math.max(lam, 0.1)), price });
      }
      stocks.push({ product: name, stock, min: base * 3, lead: 3 });
    }
    return { rows, stocks };
  }

  // ---------- model terlatih hasil train.py (scikit-learn) ----------
  // Format pohon: f = indeks fitur (-1 = daun), t = threshold (nilai prediksi untuk daun), l/r = anak kiri/kanan.
  // Aturan sama dengan scikit-learn: x[f] <= t -> kiri.
  function loadTrained(p) {
    const t0 = toDay(p.t0), trees = p.trees;
    const predTree = (tr, x) => { let i = 0; while (tr.f[i] >= 0) i = x[tr.f[i]] <= tr.t[i] ? tr.l[i] : tr.r[i]; return tr.t[i]; };
    const lrrf = day => {
      const x = features(day).map(Math.fround);   // scikit-learn memakai float32 untuk fitur pohon
      let s = 0;
      for (const tr of trees) s += predTree(tr, x);
      return Math.max(0, p.intercept + p.coef * (day - t0) + s / trees.length);
    };
    // v2: prediksi eceran dari model terpilih (disimpan 60 hari) + cadangan grosir rata-rata
    const fcStart = p.forecast ? toDay(p.forecast.start) : null;
    const grosir = p.grosir ? p.grosir.daily_rate : 0;
    const predictRetail = day => {
      const fv = p.forecast ? p.forecast.values : null;
      if (fcStart !== null && day >= fcStart && day < fcStart + fv.length) return fv[day - fcStart];
      // Di luar 60 hari: kalau model terpilih tidak memakai LR+RF, ulangi pola minggu terakhir
      // dari prediksi model terpilih (tidak ada parameter yang dilatih -> tidak bisa overfitting).
      if (fcStart !== null && day >= fcStart && p.uses_lrrf === false) {
        const L = fv.length;
        return fv[L - 7 + ((day - fcStart - L) % 7 + 7) % 7];
      }
      return lrrf(day);
    };
    return {
      predictRetail,
      grosirRate: grosir,
      predict(day) { return predictRetail(day) + grosir; },
    };
  }

  return { MIN_DAYS, HARI, FEATURE_NAMES, toDay, toStr, dateParts, dailySeries, trainAndEvaluate, recommend, generateSample, loadTrained };
})();
