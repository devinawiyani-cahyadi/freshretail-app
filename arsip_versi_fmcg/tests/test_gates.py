"""Acceptance gates for the StokPintar caveat fixes. Run from the repo root:
    python -m unittest tests.test_gates -v           # everything
    python -m unittest tests.test_gates.TestW1 -v    # one worker's gate
Do not weaken these tests to make them pass; fix the code instead.
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / "pipeline_model"
for _p in (str(ROOT), str(PIPE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RAW_SAME_DAY = {"jumlah_baris", "rata_lead_time", "rata_terjual_per_baris", "stok_tersedia", "jumlah_stockout",
                "barang_dikirim", "tanggal_bolong"}  # known only after the day ends -> must be in konfig.BUKAN_FITUR
LEAKY = RAW_SAME_DAY | {"harapan_baris", "promo_x_baris", "rolling_mean_per_baris_28"}  # must never be a model feature
REMOVED = {"hari_libur", "sehari_sebelum_libur", "promo_lag7", "promo_lift_hist"}
MODELS = {"Seasonal Naive", "Rata-rata 28 hari", "SES", "XGBoost", "CatBoost", "LightGBM",
          "Ensemble (CatBoost + LightGBM)"}


def read(path):
    path = Path(path)
    if not path.exists():
        raise AssertionError(f"missing artifact: {path.relative_to(ROOT)}")
    return pd.read_csv(path)


def one_sku(n=300):
    d = pd.read_csv(ROOT / "data_contoh" / "fmcg_sku_harian.csv", parse_dates=["date"])
    return d[d["sku"] == d["sku"].iloc[0]].sort_values("date").head(n).reset_index(drop=True)


class TestW1(unittest.TestCase):
    """Features: shared config, single aggregation, zero future leakage."""

    def test_config_bans_leaky_columns(self):
        import konfig
        self.assertTrue(RAW_SAME_DAY <= set(konfig.BUKAN_FITUR), RAW_SAME_DAY - set(konfig.BUKAN_FITUR))

    def test_single_aggregation_path(self):
        import buat_fitur
        self.assertFalse(hasattr(buat_fitur, "agregasi"), "aggregation must live only in bersihkan_data")

    def test_planned_covariates_use_all_rows(self):
        import bersihkan_data
        raw = pd.DataFrame({
            "date": pd.to_datetime(["2024-01-01", "2024-01-01"]), "sku": ["X", "X"], "brand": ["B", "B"],
            "category": ["C", "C"], "price_unit": [4.0, 6.0], "promotion_flag": [1, 0], "delivery_days": [2, 4],
            "stock_available": [0, 50], "delivered_qty": [0, 60], "units_sold": [0, 10], "stockout": [1, 0]})
        row = bersihkan_data.agregasi_harian(raw).iloc[0]
        self.assertAlmostEqual(float(row["porsi_promo"]), 0.5)
        self.assertAlmostEqual(float(row["harga_rata"]), 5.0)
        self.assertEqual(float(row["units_sold"]), 10.0)
        self.assertEqual(int(row["jumlah_stockout"]), 1)

    def test_features_use_no_future_data(self):
        import buat_fitur
        import konfig
        g = one_sku()
        cut = g["date"].iloc[-10]
        g2 = g.copy()
        late = g2["date"] >= cut
        g2.loc[late, "units_sold"] *= 3
        g2.loc[late, "harga_rata"] *= 2
        g2.loc[late, "porsi_promo"] = 1.0
        g2.loc[late, "jumlah_stockout"] = 3
        a = buat_fitur.tambah_fitur(g.copy(), ["sku"])
        b = buat_fitur.tambah_fitur(g2, ["sku"])
        cols = [c for c in konfig.pilih_fitur(a) if c not in konfig.KATEGORI]
        pd.testing.assert_frame_equal(a.loc[a["date"] < cut, cols].reset_index(drop=True),
                                      b.loc[b["date"] < cut, cols].reset_index(drop=True))

    def test_feature_csv_is_clean(self):
        import konfig
        df = read(PIPE / "hasil" / "fitur_sku_harian.csv")
        feats = set(konfig.pilih_fitur(df))
        self.assertFalse(feats & (LEAKY | REMOVED), feats & (LEAKY | REMOVED))
        self.assertIn("harga_relatif", feats)
        self.assertGreater(len(df), 20000)


class TestW2(unittest.TestCase):
    """Models: pruned set, unbiased, block-local lead-time sums, aligned categories."""
    out = PIPE / "hasil_model"

    def test_model_table(self):
        t = read(self.out / "perbandingan_model.csv").set_index("Model")
        self.assertEqual(set(t.index), MODELS)
        for m in ("CatBoost", "LightGBM"):
            self.assertLess(abs(float(t.loc[m, "Bias (%)"])), 2.0, m)
        cb = float(t.loc["CatBoost", "WAPE (%)"])
        self.assertTrue(14.0 <= cb <= 19.5, f"CatBoost WAPE {cb}: <14 suggests leakage, >19.5 suggests a bug")
        self.assertLess(cb, float(t.loc["Rata-rata 28 hari", "WAPE (%)"]))

    def test_overfit_table(self):
        of = read(self.out / "cek_overfitting.csv")
        self.assertEqual(set(of["Model"]), {"XGBoost", "CatBoost", "LightGBM", "Ensemble (CatBoost + LightGBM)"})

    def test_lead_time_sums_are_block_local(self):
        wf = read(self.out / "prediksi_walkforward.csv").sort_values(["sku", "date"])
        for m in MODELS:
            self.assertIn(f"{m}_lt3", wf.columns, m)
            self.assertFalse(wf[f"{m}_lt3"].isna().any(), m)
        inside = boundary = clamped = 0
        for _, g in wf.groupby("sku"):
            f, lt, b = g["CatBoost"].to_numpy(), g["CatBoost_lt3"].to_numpy(), g["blok"].to_numpy()
            for i in range(len(g) - 3):
                if b[i + 3] == b[i]:
                    self.assertAlmostEqual(lt[i], f[i + 1:i + 4].sum(), delta=0.05)
                    inside += 1
                elif b[i + 1] != b[i]:
                    boundary += 1
                    clamped += abs(lt[i] - 3 * f[i]) < 0.05
        self.assertGreater(inside, 1000)
        self.assertLess(clamped, 0.1 * boundary, "lead-time sums still clamp to f[t] at block ends")

    def test_shap_has_no_leaky_features(self):
        s = read(PIPE / "hasil_shap" / "shap_mean_abs.csv")
        self.assertFalse(set(s.iloc[:, 0]) & (LEAKY | REMOVED))

    def test_category_codes_align_on_subsets(self):
        import latih_model
        tr = pd.DataFrame({"sku": ["A", "B", "C"], "brand": ["x", "y", "z"], "category": ["p", "q", "r"], "f": [1, 2, 3]})
        cols = ["sku", "brand", "category", "f"]
        dt = latih_model.buat_cat_dtypes(tr)
        full = latih_model.siapkan_X(tr, cols, dt)
        sub = latih_model.siapkan_X(tr.iloc[[2]], cols, dt)
        self.assertEqual(int(sub["sku"].iloc[0]), int(full["sku"].iloc[2]))


class TestW3(unittest.TestCase):
    """Inventory simulation: fair sigma_L baseline, no boundary clamp, seeded, sensitivity."""
    out = PIPE / "hasil_stok"

    def test_no_block_boundary_clamp(self):
        src = (PIPE / "optimasi_stok.py").read_text(encoding="utf-8")
        self.assertFalse("blok[i] == blok[t]" in src, "block-boundary clamp still present")
        self.assertTrue("_lt3" in src, "simulation must read <model>_lt3 columns")

    def test_policies_fair_and_seeded(self):
        r = read(self.out / "ringkasan_kebijakan_stok.csv")
        r.index = r["Kebijakan"].str.split(".").str[0]
        self.assertEqual(set(r.index), {"A0", "A", "A3", "B", "C"})
        self.assertEqual(float(r.loc["A", "Perubahan biaya vs A (%)"]), 0.0)
        self.assertGreater(float(r.loc["A", "Rata-rata safety stock"]), float(r.loc["A0", "Rata-rata safety stock"]))
        self.assertIn("Total biaya (sd)", r.columns)
        self.assertTrue(r["Service level (%)"].between(0, 100).all())
        self.assertTrue((r["Total biaya"] > 0).all())

    def test_cost_sensitivity(self):
        s = read(self.out / "sensitivitas_biaya.csv")
        self.assertEqual(len(s), 9)
        self.assertEqual(s["Margin stockout (%)"].nunique(), 3)


class TestW4(unittest.TestCase):
    """Live app: ISO-safe dates, cache, unified safety stock, single-flight alerts, fail-closed admin."""

    @classmethod
    def setUpClass(cls):
        import app
        import model
        cls.app, cls.ml = app, model

    def series(self, n=60):
        rows, _ = self.ml.generate_sample(days=n, end="2025-03-01")
        df = pd.DataFrame(rows, columns=["date", "product", "quantity", "price"])
        df["date"] = pd.to_datetime(df["date"])
        return self.ml.daily_series(df[df["product"] == df["product"].iloc[0]])

    def test_csv_dates_iso_and_dmy(self):
        got = self.app.parse_dates_safe(pd.Series(["2025-01-05", "2025-01-13 00:00:00", "05/01/2025", "13/01/2025", "x"]))
        self.assertEqual([None if pd.isna(x) else x.strftime("%Y-%m-%d") for x in got],
                         ["2025-01-05", "2025-01-13", "2025-01-05", "2025-01-13", None])

    def test_model_cache(self):
        s = self.series()
        self.ml.clear_cache()
        m1, _ = self.ml.train_and_evaluate(s, cache_key="X")
        m2, _ = self.ml.train_and_evaluate(s, cache_key="X")
        self.assertIs(m1, m2)
        s2 = s.copy()
        s2.iloc[-1] += 5
        self.assertIsNot(self.ml.train_and_evaluate(s2, cache_key="X")[0], m1)
        self.assertIsNot(self.ml.train_and_evaluate(s)[0], m1)

    def test_safety_stock_lead_time_variance(self):
        s = self.series()
        m, met = self.ml.train_and_evaluate(s)
        t = s.index[-1] + pd.Timedelta(days=1)
        r0 = self.ml.recommend(s, m, met, t, 7, 100)
        self.assertAlmostEqual(r0["safety"], 1.65 * met["sigma"] * 7 ** 0.5, places=6)
        r1 = self.ml.recommend(s, m, met, t, 7, 100, lead_time_std=1.4)
        self.assertGreater(r1["safety"], r0["safety"])

    def test_alert_sweep_is_single_flight(self):
        self.assertTrue(self.app._alert_lock.acquire(blocking=False))
        try:
            self.assertEqual(self.app.safe_check_alerts(), 0)
        finally:
            self.app._alert_lock.release()

    def login(self, pw):
        c = self.app.app.test_client()
        with c.session_transaction() as s:
            s["csrf"] = "t"
        c.post("/login", data={"csrf_token": "t", "password": pw})
        with c.session_transaction() as s:
            return bool(s.get("admin"))

    def test_admin_login_fails_closed(self):
        old = self.app.ADMIN_PASSWORD
        try:
            self.app.ADMIN_PASSWORD = ""
            self.assertFalse(self.login(""))
            self.app.ADMIN_PASSWORD = "s3cret"
            self.assertFalse(self.login("wrong"))
            self.assertTrue(self.login("s3cret"))
        finally:
            self.app.ADMIN_PASSWORD = old

    def test_csrf_and_routes(self):
        c = self.app.app.test_client()
        self.assertEqual(c.post("/input/clear").status_code, 400)
        for p in ("/", "/input", "/prediksi", "/tren", "/alerts", "/model-ml", "/ekspor/laporan", "/login"):
            self.assertEqual(c.get(p).status_code, 200, p)

    def test_model_ml_hides_helper_columns(self):
        hm = self.app.hasil_model()
        self.assertFalse([m for m in hm["chart"]["models"] if m.endswith("_lt3")])
        self.assertTrue("sensitivitas" in hm, "hasil_model() must return 'sensitivitas'")


class TestFinal(unittest.TestCase):
    """End-to-end: regenerated hasil_model/ and updated docs."""

    def test_hasil_model_regenerated(self):
        h = ROOT / "hasil_model"
        for f in ("perbandingan_model.csv", "cek_overfitting.csv", "prediksi_walkforward.csv", "shap_mean_abs.csv",
                  "ringkasan_kebijakan_stok.csv", "simulasi_per_sku.csv", "sensitivitas_biaya.csv"):
            self.assertTrue((h / f).exists(), f)
        self.assertEqual(set(read(h / "perbandingan_model.csv")["Model"]), MODELS)
        self.assertIn("CatBoost_lt3", read(h / "prediksi_walkforward.csv").columns)
        self.assertFalse(set(read(h / "shap_mean_abs.csv").iloc[:, 0]) & (LEAKY | REMOVED))

    def test_docs_updated(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("12,04", readme)
        self.assertIn("ADMIN_PASSWORD", readme)
        self.assertIn("sintetis", (ROOT / "templates" / "model_ml.html").read_text(encoding="utf-8").lower())
        self.assertIn("sensitivitas", (ROOT / "templates" / "laporan_ekspor.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
