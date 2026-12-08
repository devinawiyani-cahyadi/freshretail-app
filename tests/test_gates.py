"""Test penjaga versi FreshRetailNet-50K. Jalankan dari folder aplikasi:
    python -m unittest tests.test_gates -v             # semua
    python -m unittest tests.test_gates.TestBocor -v   # hanya tes anti-bocoran
Jangan melemahkan test supaya lulus; perbaiki kodenya.
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / "pipeline_model"
for _p in (str(ROOT), str(PIPE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

HARI_INI = {"sale_amount", "stock_hour6_22_cnt", "hours_sale", "hours_stock_status", "jam_stockout_sore"}
KEBIJAKAN = {"A", "A*", "B", "C", "D"}


def contoh(n_seri=150):
    d = pd.read_parquet(ROOT / "data_contoh" / "frn_contoh.parquet")
    seri = d[["store_id", "product_id"]].drop_duplicates().head(n_seri)
    return d.merge(seri, on=["store_id", "product_id"]).sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)


def read(path):
    path = Path(path)
    if not path.exists():
        raise AssertionError(f"file hasil tidak ada: {path.relative_to(ROOT)}")
    return pd.read_csv(path)


class TestBocor(unittest.TestCase):
    """Anti-bocoran: fitur tidak boleh memakai data yang belum diketahui saat meramal."""

    @classmethod
    def setUpClass(cls):
        import warnings
        warnings.filterwarnings("ignore")
        import buat_fitur
        import konfig
        cls.bf, cls.k = buat_fitur, konfig
        cls.df = contoh()

    def test_konfig_melarang_kolom_hari_ini(self):
        self.assertTrue(HARI_INI <= set(self.k.BUKAN_FITUR), HARI_INI - set(self.k.BUKAN_FITUR))

    def test_target_tidak_jadi_fitur(self):
        P = self.bf.siapkan_panel(self.df, self.k.ASAL_UJI)
        L, U = self.bf.data_horizon(P, 1)
        self.assertFalse(set(self.bf.fitur_kolom(L)) & HARI_INI)

    def test_mengubah_masa_depan_tidak_mengubah_fitur(self):
        """Penjualan/stockout SETELAH tanggal asal diubah total -> fitur latih dan fitur hari yang diramal harus identik."""
        asal = self.k.ASAL_UJI
        d2 = self.df.copy()
        nanti = d2["dt"] > asal
        d2.loc[nanti, "sale_amount"] = d2.loc[nanti, "sale_amount"] * 7 + 3
        d2.loc[nanti, "stock_hour6_22_cnt"] = 16
        d2.loc[nanti, "jam_stockout_sore"] = 4
        P1, P2 = self.bf.siapkan_panel(self.df, asal), self.bf.siapkan_panel(d2, asal)
        for h in range(1, self.k.HORIZON + 1):
            L1, U1 = self.bf.data_horizon(P1, h)
            L2, U2 = self.bf.data_horizon(P2, h)
            kol = self.bf.fitur_kolom(L1)
            pd.testing.assert_frame_equal(L1[kol], L2[kol], obj=f"latih h={h}")
            pd.testing.assert_frame_equal(U1[kol], U2[kol], obj=f"uji h={h}")

    def test_fitur_hari_ke_h_berumur_minimal_h(self):
        """Model hari ke-h: mengubah penjualan h-1 hari terakhir sebelum target (dan hari target) tidak boleh mengubah fitur."""
        P = self.bf.siapkan_panel(self.df, self.df["dt"].max())
        j = P["T"] - 3
        for h in range(1, self.k.HORIZON + 1):
            F1 = self.bf.fitur_horizon(P, h)
            P2 = dict(P)
            for kunci in ("y", "so", "so_sore"):
                A = P[kunci].copy(); A[:, j - h + 1:j + 1] = A[:, j - h + 1:j + 1] * 5 + 2; P2[kunci] = A
            F2 = self.bf.fitur_horizon(P2, h)
            for nama in F1:
                np.testing.assert_array_equal(np.asarray(F1[nama])[:, j], np.asarray(F2[nama])[:, j],
                                              err_msg=f"fitur {nama} model hari ke-{h} memakai data < {h} hari")

    def test_baris_latih_sampai_asal_dan_tanpa_stockout(self):
        P = self.bf.siapkan_panel(self.df, self.k.ASAL_VALIDASI)
        for h in (1, 4, 7):
            L, U = self.bf.data_horizon(P, h)
            self.assertLessEqual(L["dt"].max(), self.k.ASAL_VALIDASI)
            self.assertTrue((L["stock_hour6_22_cnt"] == 0).all())
            target = (pd.Timestamp(self.k.ASAL_VALIDASI) + pd.Timedelta(days=h)).strftime("%Y-%m-%d")
            self.assertEqual(set(U["dt"]), {target})


class TestEvaluasi(unittest.TestCase):
    def test_metrik_resmi_per_hari_tanpa_stockout(self):
        import latih_model
        u = pd.DataFrame({"store_id": [1, 1, 1, 2, 2, 2], "product_id": [1] * 6,
                          "dt": ["d1", "d2", "d2", "d1", "d2", "d1"][:6],
                          "sale_amount": [2.0, 4.0, 1.0, 2.0, 4.0, 9.0], "p": [1.0, 4.0, 0.0, 3.0, 2.0, 0.0],
                          "stock_hour6_22_cnt": [0, 0, 0, 0, 0, 5]})
        psd = pd.DataFrame({"store_id": [1, 2], "product_id": [1, 1], "psd": [0.5, 2.0]})
        r = latih_model.evaluasi(u, "p", psd)
        # d1: |1-2|+|3-2| / 4 = 0.5 ; d2: (0 + 1 + 2) / 9 = 1/3 ; baris stockout (9 vs 0) tidak dihitung
        self.assertAlmostEqual(r["Overall"][0], (0.5 + 1 / 3) / 2 * 100, places=6)
        self.assertAlmostEqual(r["Low sale"][0], (0.5 + 1 / 5) / 2 * 100, places=6)

    def test_bobot_dipilih_di_validasi(self):
        src = (PIPE / "latih_model.py").read_text(encoding="utf-8")
        self.assertIn("pilih_bobot(pv", src, "bobot ensemble harus dipilih dari prediksi minggu validasi")
        self.assertNotIn("pilih_bobot(pu", src, "bobot ensemble tidak boleh dipilih di minggu uji")


class TestHasil(unittest.TestCase):
    """Hasil pipeline yang dibaca aplikasi (folder hasil_model)."""
    h = ROOT / "hasil_model"

    def test_tabel_model(self):
        t = read(self.h / "perbandingan_model.csv").set_index("Model")
        for m in ("Seasonal Naive", "Rata-rata 28 hari", "SSA (kode resmi paper)", "XGBoost", "LightGBM",
                  "XGBoost satu model (fitur >= 7 hari)", "Paper: TFT + TimesNet (de-censoring, terbaik)"):
            self.assertIn(m, t.index, m)
        self.assertTrue(any(m.startswith("Ensemble") for m in t.index))
        kita = t[t["Sumber"] != "Tabel 3 paper"]
        self.assertTrue(kita["WAPE (%)"].between(15, 60).all(), "WAPE < 15% mencurigakan (bocor), > 60% berarti bug")
        self.assertTrue(kita["WAPE validasi (%)"].notna().all())
        ens = json.load(open(self.h / "ensemble.json", encoding="utf-8"))
        self.assertAlmostEqual(sum(ens["bobot"].values()), 1.0, places=6)
        if ens.get("n_seri") == 50000:   # data penuh: SSA harus sama persis dengan Tabel 3 paper
            self.assertAlmostEqual(float(t.loc["SSA (kode resmi paper)", "WAPE (%)"]), 31.97, delta=0.01)

    def test_akurasi_agregat(self):
        a = read(self.h / "akurasi_agregat.csv")
        self.assertEqual(a["Level"].nunique(), 4)
        p = a.pivot(index="Level", columns="Model", values="WAPE (%)")
        # penyebut sama (total aktual seminggu), jadi menjumlah per toko tidak boleh menaikkan error (ketaksamaan segitiga)
        for m in p.columns:
            self.assertLessEqual(p.loc["Total 7 hari per toko", m], p.loc["Total 7 hari per toko-produk", m] + 1e-6)

    def test_shap_tanpa_kolom_bocor(self):
        s = read(self.h / "shap_mean_abs.csv")
        self.assertFalse(set(s.iloc[:, 0]) & HARI_INI)

    def test_kebijakan_stok(self):
        r = read(self.h / "ringkasan_kebijakan_stok.csv")
        self.assertEqual(set(r["Kebijakan"].str.split(".").str[0]), KEBIJAKAN)
        self.assertEqual(float(r.loc[r["Kebijakan"].str.startswith("A."), "Perubahan biaya vs A (%)"].iloc[0]), 0.0)
        self.assertTrue(r["Fill rate (%)"].between(0, 100).all())
        self.assertTrue((r["Total biaya (relatif)"] > 0).all())
        s = read(self.h / "sensitivitas_biaya.csv")
        self.assertEqual(len(s), 12)
        self.assertEqual(s["Margin (%)"].nunique(), 3)


class TestAplikasi(unittest.TestCase):
    """Aplikasi web: tanggal ISO aman, cache model, safety stock, alert tidak dobel, tanpa login."""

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

    def test_tanpa_login(self):
        c = self.app.app.test_client()
        self.assertEqual(c.get("/login").status_code, 404)
        self.assertFalse(hasattr(self.app, "ADMIN_PASSWORD"))

    def test_csrf_and_routes(self):
        c = self.app.app.test_client()
        self.assertEqual(c.post("/input/clear").status_code, 400)
        for p in ("/", "/input", "/prediksi", "/tren", "/alerts", "/ekspor/laporan"):
            self.assertEqual(c.get(p).status_code, 200, p)
        self.assertEqual(c.get("/model-ml").status_code, 302)   # halaman Model ML dihapus -> diarahkan ke Dashboard

    def test_tanpa_data_contoh(self):
        """Tidak ada tombol/route data contoh dan tidak ada isi otomatis: aplikasi mulai kosong."""
        self.assertFalse(hasattr(self.app, "seed_sample"))
        self.assertFalse(hasattr(self.app, "frn_sample"))
        self.assertNotIn("load_sample", self.app.app.view_functions)
        c = self.app.app.test_client()
        for p in ("/", "/input"):
            self.assertNotIn("Data Contoh", c.get(p).get_data(as_text=True), p)
        for f in ("app.py", "render.yaml"):
            self.assertNotIn("AUTO_SAMPLE", (ROOT / f).read_text(encoding="utf-8"), f)
        self.assertFalse((ROOT / "data_contoh" / "frn_web_contoh.csv").exists())

    def test_model_ml_page(self):
        """Halaman Model ML dihapus dari menu; data hasil model tetap tersedia untuk laporan & ekspor CSV."""
        hm = self.app.hasil_model()
        self.assertIn("Model ML", hm["chart"]["models"])
        self.assertTrue("sensitivitas" in hm)
        self.assertIsNotNone(hm["rolling"])
        self.assertEqual(len(hm["rolling"]["per_hari"]), 7)
        c = self.app.app.test_client()
        self.assertNotIn("Model ML</b>", c.get("/").get_data(as_text=True))
        self.assertEqual(c.get("/model-ml").status_code, 302)
        self.assertEqual(c.get("/ekspor/rolling_per_hari.csv").status_code, 200)


class TestModelWebV2(unittest.TestCase):
    """Model web v2: fitur tidak bocor, model global lintas produk, fallback data pendek, ramalan > 28 hari."""

    @classmethod
    def setUpClass(cls):
        import model
        cls.ml = model
        rows, _ = model.generate_sample(days=400, end="2025-03-01")
        df = pd.DataFrame(rows, columns=["date", "product", "quantity", "price"])
        df["date"] = pd.to_datetime(df["date"])
        cls.semua = {p: model.daily_series(g) for p, g in df.groupby("product")}

    def test_fitur_tidak_memakai_data_masa_depan(self):
        P = self.ml.Panel.from_dict(self.semua)
        i, t = np.array([0, 1, 2]), np.array([300, 300, 300])
        for L in (1, 7, 14, 28):
            X1 = self.ml.features(P, i, t, L)
            Y2 = P.Y.copy()
            Y2[:, 300 - L + 1:] = 999.0          # ubah semua data yang lebih baru dari t-L
            X2 = self.ml.features(self.ml.Panel(Y2, P.dates), i, t, L)
            np.testing.assert_array_equal(X1, X2, err_msg=f"fitur L={L} bocor")

    def test_evaluasi_rolling_tidak_bocor(self):
        """Prediksi hari uji ke-k hanya boleh memakai data sampai hari k-1: ubah aktual hari terakhir -> ramalan hari itu tetap."""
        semua = {p: s.copy() for p, s in self.semua.items()}
        b1 = self.ml._build_bundle(semua)
        semua["Beras 5kg"].iloc[-1] = 99999.0
        b2 = self.ml._build_bundle(semua)
        e1, e2 = b1["eval"]["Beras 5kg"], b2["eval"]["Beras 5kg"]
        self.assertEqual(len(e1), self.ml._test_n(len(semua["Beras 5kg"])))
        np.testing.assert_allclose(e1[-1], e2[-1], rtol=1e-6)

    def test_model_global_dan_ramalan_panjang(self):
        self.ml.clear_cache()
        s = self.semua["Beras 5kg"]
        m, met = self.ml.train_and_evaluate(s, cache_key="Beras 5kg", semua=self.semua)
        self.assertIn("global", met["method"])
        self.assertEqual(met["n_products"], 3)
        dates = pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=120)
        p = m.predict(dates)
        self.assertEqual(len(p), 120)
        self.assertTrue(np.all(p >= 0) and np.all(np.isfinite(p)))
        self.assertLess(abs(p[:28].mean() / s.iloc[-28:].mean() - 1), 0.5)   # level masuk akal
        past = m.predict(s.index[-10:])                                       # tanggal lampau tetap bisa
        self.assertTrue(np.all(np.isfinite(past)))

    def test_data_pendek_pakai_fallback(self):
        s = self.semua["Beras 5kg"].iloc[-30:]
        m, met = self.ml.train_and_evaluate(s)
        self.assertIn("smoothing", met["method"])
        self.assertEqual(len(met["test_pred"]), met["test_days"])


class TestSesi(unittest.TestCase):
    """Per-session temporary workspaces (§2A): isolation A/B, cleanup, no shared data/caches, no persistence."""

    @classmethod
    def setUpClass(cls):
        import app
        import model
        cls.app, cls.ml = app, model
        app.app.config["TESTING"] = True  # alert checks triggered by routes run synchronously

    # ---------------------------------------------------------------- helpers
    def client(self):
        c = self.app.app.test_client()
        self.assertEqual(c.get("/").status_code, 200)
        with c.session_transaction() as s:
            s["csrf"] = "t"
        return c

    def sid(self, c):
        with c.session_transaction() as s:
            return s["sid"]

    def wsdir(self, c):
        return Path(self.app.WORKSPACE_ROOT) / self.sid(c)

    def db(self, c):
        import sqlite3
        p = self.wsdir(c) / "sesi.db"
        self.assertTrue(p.exists(), p)
        con = sqlite3.connect(str(p))
        con.row_factory = sqlite3.Row
        return con

    def rows(self, c, sql):
        con = self.db(c)
        try:
            return [tuple(r) for r in con.execute(sql).fetchall()]
        finally:
            con.close()

    def snapshot(self, c):
        return (self.rows(c, "SELECT * FROM sales ORDER BY id"), self.rows(c, "SELECT * FROM stock ORDER BY product"),
                self.rows(c, "SELECT * FROM alerts ORDER BY id"))

    def post(self, c, url, **data):
        data["csrf_token"] = "t"
        return c.post(url, data=data)

    def upload(self, c, product, n):
        import io
        lines = ["tanggal,produk,jumlah,harga"] + [
            f"{(pd.Timestamp('2025-01-01') + pd.Timedelta(days=i)).strftime('%Y-%m-%d')},{product},{10 + i % 7},1000"
            for i in range(n)]
        r = c.post("/input/upload", data={"csrf_token": "t",
                                          "file": (io.BytesIO("\n".join(lines).encode()), "data.csv")},
                   content_type="multipart/form-data")
        self.assertEqual(r.status_code, 302)

    # ------------------------------------------------------------------ tests
    def test_two_sessions_are_isolated(self):
        b = self.client()
        self.upload(b, "BPRODUK", 60)
        self.assertEqual(self.post(b, "/stok", product="BPRODUK", current_stock="0", min_stock="50",
                                   lead_time="3").status_code, 302)
        self.post(b, "/alerts/check")
        snap = self.snapshot(b)
        self.assertEqual(len(snap[0]), 60)
        self.assertTrue(snap[2], "B needs at least one alert for the cross-session checks")

        a = self.client()
        self.assertNotEqual(self.sid(a), self.sid(b))
        self.assertEqual(self.snapshot(a), ([], [], []), "a new session must start with an empty workspace")
        steps = [
            lambda: self.upload(a, "APRODUK", 20),
            lambda: self.post(a, "/stok", product="APRODUK", current_stock="0", min_stock="50", lead_time="3"),
            lambda: self.post(a, "/alerts/check"),
            lambda: self.post(a, "/alerts/read-all"),
        ]
        for step in steps:
            step()
            self.assertEqual(self.snapshot(b), snap)
        a_ids = [r[0] for r in self.rows(a, "SELECT id FROM sales")]
        self.assertEqual(len(a_ids), 20)
        self.assertEqual(self.post(a, f"/input/delete/{a_ids[0]}").status_code, 302)
        self.assertNotIn(a_ids[0], [r[0] for r in self.rows(a, "SELECT id FROM sales")])
        self.assertEqual(self.snapshot(b), snap)

        foreign = [r[0] for r in snap[0] if r[0] not in a_ids]
        self.assertTrue(foreign)
        self.assertEqual(self.post(a, f"/input/delete/{foreign[-1]}").status_code, 404)
        self.assertEqual(self.snapshot(b), snap)

        self.post(a, "/alerts/clear")
        self.assertEqual(self.post(a, f"/api/alerts/{snap[2][0][0]}/read").status_code, 404)
        self.post(a, "/input/clear")
        self.assertEqual(self.snapshot(b), snap)
        self.assertEqual(self.rows(a, "SELECT * FROM sales"), [])

        for p in ("/", "/input", "/prediksi", "/tren", "/alerts", "/api/alerts/unread"):
            self.assertNotIn(b"APRODUK", b.get(p).data, p)
            self.assertNotIn(b"BPRODUK", a.get(p).data, p)
        unread = len(self.rows(b, "SELECT id FROM alerts WHERE is_read = 0"))
        self.assertEqual(b.get("/api/alerts/unread").get_json()["count"], unread)

    def test_every_table_has_session_id(self):
        c = self.client()
        for t in ("sales", "stock", "alerts"):
            cols = [r[1] for r in self.rows(c, f"PRAGMA table_info({t})")]
            self.assertIn("session_id", cols, t)

    def test_no_process_wide_model_cache(self):
        import ast
        src = (ROOT / "app.py").read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "train_and_evaluate":
                self.assertIn("cache", [k.arg for k in node.keywords], "app must pass the session workspace cache")
        caches = [getattr(self.ml, n, None) for n in ("_MODEL_CACHE", "_BUNDLE_CACHE")]
        for cch in caches:
            if cch is not None:
                cch.clear()
        c = self.client()
        self.upload(c, "CPRODUK", 80)
        r = self.post(c, "/prediksi", product="CPRODUK", target_date="2025-03-05", coverage="7", service="1.65")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"CPRODUK", r.data)
        for cch in caches:
            self.assertFalse(cch, "data sesi bocor ke cache model global proses")

    def test_source_has_no_unscoped_sql(self):
        import ast
        import re
        tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if isinstance(fn, ast.FunctionDef) and any(
                    isinstance(d, ast.Call) and getattr(d.func, "attr", None) == "route" for d in fn.decorator_list):
                for n in ast.walk(fn):
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                        self.assertNotIn(n.func.id, ("query", "execute"), f"route {fn.name} uses raw {n.func.id}()")
        pat = re.compile(r"\b(FROM|INTO|UPDATE|JOIN)\s+(sales|stock|alerts)\b", re.I)
        for n in ast.walk(tree):
            if isinstance(n, ast.JoinedStr):
                s = "".join(v.value for v in n.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                s = n.value
            else:
                continue
            if pat.search(s):
                self.assertIn("session_id", s, f"SQL without session filter: {s[:80]!r}")

    def test_session_end_deletes_workspace(self):
        import time
        a = self.client()
        self.upload(a, "DPRODUK", 20)
        old_sid, d = self.sid(a), self.wsdir(a)
        self.assertTrue(d.exists())
        self.assertEqual(self.post(a, "/sesi/akhiri").status_code in (200, 204), True)
        self.assertTrue(d.exists(), "beacon must only schedule deletion (grace period)")
        keep = self.client()
        self.post(keep, "/sesi/akhiri")
        self.post(keep, "/sesi/detak")  # a later request cancels the scheduled deletion
        self.app.sweep_workspaces(now=time.time() + self.app.GRACE_SECONDS + 1)
        self.assertFalse(d.exists(), "workspace must be gone after the grace period")
        self.assertTrue(self.wsdir(keep).exists(), "heartbeat must cancel the scheduled deletion")
        self.assertEqual(a.get("/").status_code, 200)
        self.assertNotEqual(self.sid(a), old_sid, "an expired id must never be reused")
        self.assertEqual(self.snapshot(a), ([], [], []))

        idle = self.client()
        self.app.sweep_workspaces(now=time.time() + self.app.SESSION_IDLE_MINUTES * 60 + 5)
        self.assertFalse(self.wsdir(idle).exists(), "idle workspace must expire")
        self.assertLessEqual(self.app.SESSION_IDLE_MINUTES, 15)

    def test_hapus_data_tuntas(self):
        """Tombol hapus data membuang penjualan, stok, alert, dan cache model sesi (bukan hanya penjualan)."""
        c = self.client()
        self.upload(c, "FPRODUK", 80)
        self.post(c, "/stok", product="FPRODUK", current_stock="0", min_stock="50", lead_time="1")
        self.post(c, "/prediksi", product="FPRODUK", target_date="2025-03-05", coverage="7", service="1.65")
        self.post(c, "/alerts/check")
        sid = self.sid(c)
        self.assertTrue(self.app.cache_of(sid), "cache model sesi seharusnya terisi setelah prediksi")
        self.assertEqual(self.post(c, "/input/clear").status_code, 302)
        self.assertEqual(self.snapshot(c), ([], [], []))
        self.assertFalse(self.app.cache_of(sid), "cache model sesi harus kosong setelah hapus data")

    def test_manual_end_button(self):
        c = self.client()
        self.upload(c, "EPRODUK", 10)
        old, d = self.sid(c), self.wsdir(c)
        self.assertEqual(self.post(c, "/sesi/hapus").status_code, 302)
        self.assertFalse(d.exists())
        c.get("/")
        self.assertNotEqual(self.sid(c), old)
        self.assertEqual(self.snapshot(c), ([], [], []))

    def test_cookie_storage_and_paths(self):
        c = self.app.app.test_client()
        r = c.get("/")
        cookies = [h for h in r.headers.getlist("Set-Cookie") if h.startswith("session=")]
        self.assertTrue(cookies)
        for h in cookies:
            self.assertNotIn("expires", h.lower())
            self.assertNotIn("max-age", h.lower())
            self.assertIn("httponly", h.lower())
        self.assertIn("no-store", r.headers.get("Cache-Control", ""))
        root = Path(self.app.WORKSPACE_ROOT).resolve()
        self.assertFalse(str(root).startswith(str(ROOT.resolve())), "workspaces must live outside the app folder")
        src = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("penjualan.db", src)
        self.assertFalse(hasattr(self.app, "alert_worker"), "no global alert worker reading all sessions")
        for folder in ("templates", "static"):
            for f in (ROOT / folder).rglob("*"):
                if f.suffix in (".html", ".js"):
                    t = f.read_text(encoding="utf-8", errors="ignore")
                    self.assertNotIn("localStorage", t, f)
                    self.assertNotIn("indexedDB", t, f)


class TestDataBesar(unittest.TestCase):
    """Data puluhan ribu seri: model dilatih dari contoh acak, tapi semua produk tetap diramal & dievaluasi dengan jujur."""

    @classmethod
    def setUpClass(cls):
        import model
        cls.ml = model
        rows, _ = model.generate_sample(days=400, end="2025-03-01")
        df = pd.DataFrame(rows, columns=["date", "product", "quantity", "price"])
        df["date"] = pd.to_datetime(df["date"])
        cls.semua = {p: model.daily_series(g) for p, g in df.groupby("product")}

    def test_produk_di_luar_contoh_tetap_dapat_model_global_dan_metrik(self):
        ml, lama = self.ml, self.ml.MAX_SERI_LATIH
        try:
            ml.MAX_SERI_LATIH = 2
            bundle = ml._build_bundle(self.semua)
            self.assertLessEqual(len(bundle["eval"]), 2)                       # hanya contoh yang dilatih
            luar = next(p for p in self.semua if p not in bundle["eval"])
            _, m = ml.train_and_evaluate(self.semua[luar], cache_key=luar, semua=self.semua, cache={"_bundle": {
                ml._kunci_semua(self.semua): bundle}})
            self.assertIn("Model global", m["method"])                          # bukan jatuh ke exponential smoothing
            self.assertEqual(len(m["test_pred"]), m["test_days"])
            self.assertTrue(np.all(np.isfinite(m["test_pred"])))
        finally:
            ml.MAX_SERI_LATIH = lama

    def test_kunci_cache_dihitung_sekali_per_data(self):
        besar = {f"{p}-{k}": s for k in range(3) for p, s in self.semua.items()}   # > 8 produk
        self.assertGreater(len(besar), 8)
        cache = {}
        k1 = self.ml._kunci_semua(besar, cache)
        self.assertIs(cache["_kunci"][0], besar)
        self.assertIs(self.ml._kunci_semua(besar, cache), k1)                  # objek yang sama: tidak dihitung ulang

    def test_prediksi_tidak_melatih_di_dalam_request(self):
        """Di server sungguhan (bukan TESTING), /prediksi harus langsung menjawab 'sedang dilatih', bukan menggantung."""
        import app as web
        web.app.config["TESTING"] = False
        c = web.app.test_client()
        c.get("/input")
        with c.session_transaction() as s:
            tok, sid = s["csrf"], s["sid"]
        rows = ["tanggal,produk,jumlah"] + [f"{d.date()},P{i},{(k + i) % 7 + 1}" for i in range(3)
                                           for k, d in enumerate(pd.date_range("2025-01-01", periods=100))]
        import io
        c.post("/input/upload", data={"csrf_token": tok, "file": (io.BytesIO("\n".join(rows).encode()), "a.csv")},
               content_type="multipart/form-data")
        r = c.post("/prediksi", data={"csrf_token": tok, "product": "P0", "target_date": "2025-04-12",
                                      "coverage": "7", "service": "1.65", "current_stock": "10"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("sedang dilatih", r.get_data(as_text=True))
        for _ in range(120):                                                    # tunggu thread latar selesai
            if c.get("/api/model/status").get_json()["status"] != "melatih":
                break
            import time
            time.sleep(1)
        r = c.post("/prediksi", data={"csrf_token": tok, "product": "P0", "target_date": "2025-04-12",
                                      "coverage": "7", "service": "1.65", "current_stock": "10"})
        self.assertIn("Safety stock", r.get_data(as_text=True))
        web.app.config["TESTING"] = True


if __name__ == "__main__":
    unittest.main()
