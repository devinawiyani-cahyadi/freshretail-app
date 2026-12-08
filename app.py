"""
StokPintar - Aplikasi web prediksi penjualan & rekomendasi stok berbasis Machine Learning.
Jalankan:  python app.py   lalu buka http://127.0.0.1:5000
"""
import hmac
import io
import json
import math
import os
import secrets
import shutil
import sqlite3
import tempfile
import threading
import time
from datetime import datetime

import numpy as np
import pandas as pd
from flask import (Flask, abort, flash, jsonify, redirect, render_template, request, send_from_directory,
                   session, url_for)

import model as ml

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Ruang kerja sementara per sesi: di luar folder aplikasi, dihapus saat sesi berakhir
# Selalu subfolder khusus "stokpintar", supaya pembersihan tidak pernah menyentuh isi folder lain (mis. /tmp)
WORKSPACE_ROOT = os.path.join(os.environ.get("STOKPINTAR_TMP") or tempfile.gettempdir(), "stokpintar")
GRACE_SECONDS = 40                                                   # jeda hapus setelah tab ditutup
SESSION_IDLE_MINUTES = int(os.environ.get("SESSION_IDLE_MINUTES", "10"))  # sesi tanpa aktivitas dihapus

HASIL_MODEL_DIR = os.path.join(BASE_DIR, "hasil_model")   # hasil model Python (pipeline_model/*.py)

app = Flask(__name__)
# SECRET_KEY: dipakai untuk token CSRF & pesan flash; kalau tidak diset, dibuat acak setiap server menyala
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
# Batas upload (bisa diubah lewat env MAX_UPLOAD_MB). File besar dibaca bertahap (lihat upload_csv),
# jadi batas ini hanya pagar pengaman, bukan batas memori.
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_MB", "500")) * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("SESSION_COOKIE_SECURE") == "1"
LEAD_TIME_CV = float(os.environ.get("LEAD_TIME_CV", "0.47"))  # sigma_L / mu_L; 0.47 = lead time merata 1-5 hari, sama dengan simulasi


# ------------------------------------------------------------ ruang kerja sesi
class Workspace:
    def __init__(self, sid):
        self.sid = sid
        self.path = os.path.join(WORKSPACE_ROOT, sid)
        self.last_seen = time.time()
        self.delete_at = None      # diisi saat tab ditutup (jeda GRACE_SECONDS)
        self.cache = {}            # cache model milik sesi ini saja
        self.ver = 0               # naik setiap data penjualan berubah (tambah / hapus / upload)
        self.mem = {}              # hasil hitungan turunan data penjualan: {kunci: (versi, nilai)}
        self.mem_lock = threading.Lock()
        self.latih = {}            # status pelatihan model global di thread latar: {ver, status, pesan}
        self.build_lock = threading.RLock()   # satu pembangunan cache pada satu waktu (tidak dobel memori)


_workspaces = {}                   # {sid: Workspace}, per proses
_ws_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS sales(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    date TEXT NOT NULL,
    product TEXT NOT NULL,
    quantity REAL NOT NULL,
    price REAL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_sales ON sales(session_id, product, date);
CREATE TABLE IF NOT EXISTS stock(
    session_id TEXT NOT NULL,
    product TEXT NOT NULL,
    current_stock REAL NOT NULL DEFAULT 0,
    min_stock REAL NOT NULL DEFAULT 0,
    lead_time INTEGER NOT NULL DEFAULT 3,
    updated_at TEXT,
    PRIMARY KEY (session_id, product)
);
CREATE TABLE IF NOT EXISTS alerts(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    created_at TEXT,
    product TEXT,
    level TEXT,
    title TEXT,
    message TEXT,
    key TEXT,
    is_read INTEGER DEFAULT 0,
    UNIQUE(session_id, key)
);
CREATE INDEX IF NOT EXISTS idx_alerts ON alerts(session_id, id);
"""


def new_workspace():
    """Sesi baru = id baru (tidak pernah dipakai ulang) + database kosong. Didaftarkan dulu, baru foldernya dibuat."""
    ws = Workspace(secrets.token_urlsafe(32))
    with _ws_lock:
        _workspaces[ws.sid] = ws
        os.makedirs(ws.path, exist_ok=True)
        conn = sqlite3.connect(os.path.join(ws.path, "sesi.db"))
        try:
            conn.executescript(SCHEMA)
            conn.commit()
        finally:
            conn.close()
    return ws


def sweep_workspaces(now=None):
    """Hapus ruang kerja yang masa jeda-nya habis / menganggur, plus folder yatim yang tidak ada di indeks."""
    now = time.time() if now is None else now
    with _ws_lock:
        for sid, ws in list(_workspaces.items()):
            if (ws.delete_at is not None and ws.delete_at <= now) or ws.last_seen < now - SESSION_IDLE_MINUTES * 60:
                del _workspaces[sid]
                shutil.rmtree(ws.path, ignore_errors=True)
        if os.path.isdir(WORKSPACE_ROOT):
            for name in os.listdir(WORKSPACE_ROOT):
                if name not in _workspaces and len(name) == 43:  # hanya folder berpola sid (token_urlsafe(32))
                    shutil.rmtree(os.path.join(WORKSPACE_ROOT, name), ignore_errors=True)


def _sweeper():
    while True:
        time.sleep(60)
        try:
            sweep_workspaces()
        except Exception:
            app.logger.exception("Gagal membersihkan ruang kerja sesi")


def current_sid():
    return session["sid"]


def cache_of(sid):
    ws = _workspaces.get(sid)
    return ws.cache if ws else {}


def data_berubah(sid):
    """Panggil setiap kali tabel sales berubah: semua hasil hitungan turunan (DataFrame, deret, ringkasan) dibuang."""
    ws = _workspaces.get(sid)
    if ws:
        with ws.mem_lock:
            ws.ver += 1
            ws.mem.clear()


def _memo(sid, kunci, bangun):
    """Hitung sekali per versi data. Kalau data berubah di tengah penghitungan, hasilnya dipakai sekali lalu tidak disimpan."""
    ws = _workspaces.get(sid)
    if ws is None:
        return bangun()
    with ws.build_lock:
        with ws.mem_lock:
            hit = ws.mem.get(kunci)
            if hit is not None and hit[0] == ws.ver:
                return hit[1]
            ver = ws.ver
        nilai = bangun()
        with ws.mem_lock:
            if ws.ver == ver:
                ws.mem[kunci] = (ver, nilai)
        return nilai


def _simpan_memo(sid, kunci, nilai):
    ws = _workspaces.get(sid)
    if ws:
        with ws.mem_lock:
            ws.mem[kunci] = (ws.ver, nilai)


# ------------------------------------------------------------ keamanan
def csrf_token():
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    return session["csrf"]


@app.before_request
def pastikan_sesi():
    """Pastikan cookie punya sid yang terdaftar; kalau tidak, buat sesi baru yang kosong. Request apa pun membatalkan jadwal hapus."""
    if request.endpoint == "static":
        return
    sid = session.get("sid")
    with _ws_lock:
        ws = _workspaces.get(sid) if sid else None
        if ws:
            ws.last_seen = time.time()
            ws.delete_at = None
    if ws is None:
        session["sid"] = new_workspace().sid


@app.before_request
def cek_csrf():
    """Tolak POST tanpa token CSRF (mencegah situs lain memicu aksi atas nama pengguna)."""
    if request.method == "POST":
        token = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
        if not session.get("csrf") or not hmac.compare_digest(token, session["csrf"]):
            abort(400, "Token keamanan (CSRF) tidak valid. Muat ulang halaman lalu coba lagi.")


@app.after_request
def tanpa_cache(resp):
    if request.endpoint != "static":
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.errorhandler(413)
def file_terlalu_besar(_e):
    flash(f"File terlalu besar. Maksimal {app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)} MB.", "danger")
    return redirect(url_for("input_data"))


@app.route("/sesi/akhiri", methods=["POST"])
def sesi_akhiri():
    """Dipanggil sendBeacon saat tab ditutup: hapus dijadwalkan setelah jeda (muat ulang halaman membatalkannya)."""
    with _ws_lock:
        ws = _workspaces.get(current_sid())
        if ws:
            ws.delete_at = time.time() + GRACE_SECONDS
    return "", 204


@app.route("/sesi/detak", methods=["POST"])
def sesi_detak():
    return "", 204


@app.route("/sesi/hapus", methods=["POST"])
def sesi_hapus():
    with _ws_lock:
        ws = _workspaces.pop(current_sid(), None)
        if ws:
            shutil.rmtree(ws.path, ignore_errors=True)
    session.pop("sid", None)
    flash("Sesi diakhiri dan semua data Anda dihapus.", "info")
    return redirect("/")


# ----------------------------------------------------------------- database
def get_db(sid):
    conn = sqlite3.connect(os.path.join(WORKSPACE_ROOT, sid, "sesi.db"), timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def q_sid(sid, sql, args=(), one=False):
    conn = get_db(sid)
    try:
        rows = conn.execute(sql, args).fetchall()
    finally:
        conn.close()
    if one:
        return rows[0] if rows else None
    return rows


def x_sid(sid, sql, args=(), many=False, rowcount=False):
    conn = get_db(sid)
    try:
        cur = conn.executemany(sql, args) if many else conn.execute(sql, args)
        conn.commit()
        return cur.rowcount if (many or rowcount) else cur.lastrowid
    finally:
        conn.close()


def query_sesi(sql, args=(), one=False):
    return q_sid(current_sid(), sql, args, one)


def execute_sesi(sql, args=(), many=False, rowcount=False):
    return x_sid(current_sid(), sql, args, many, rowcount)


def _muat_sales(sid):
    """Baca seluruh penjualan sesi ke DataFrame hemat memori (produk = category), urut (tanggal, id). Dibaca bertahap."""
    conn = get_db(sid)
    try:
        cats = [r[0] for r in conn.execute(
            "SELECT DISTINCT product FROM sales WHERE session_id = ? ORDER BY product", (sid,))]
        sql = "SELECT id, date, product, quantity, price FROM sales WHERE session_id = ?"
        potongan = []
        for ch in pd.read_sql_query(sql, conn, params=(sid,), chunksize=500_000):
            ch["date"] = pd.to_datetime(ch["date"])
            ch["product"] = pd.Categorical(ch["product"], categories=cats)
            potongan.append(ch)
    finally:
        conn.close()
    if potongan:
        df = pd.concat(potongan, ignore_index=True)
    else:
        df = pd.DataFrame({"id": pd.Series(dtype="int64"), "date": pd.Series(dtype="datetime64[ns]"),
                           "product": pd.Categorical([], categories=cats),
                           "quantity": pd.Series(dtype="float64"), "price": pd.Series(dtype="float64")})
    return df.sort_values(["date", "id"], kind="stable").reset_index(drop=True)


def sales_df(sid, product=None):
    """Penjualan sesi. Dibaca dari SQLite sekali per versi data, selanjutnya dari memori.
    DataFrame penuh dipakai bersama: JANGAN diubah di tempat (buat salinan / assign dulu)."""
    df = _memo(sid, "sales", lambda: _muat_sales(sid))
    if product:
        sub = df[df["product"] == product].reset_index(drop=True)
        sub["product"] = sub["product"].astype(str)
        return sub
    return df


def _bangun_series(df):
    """{produk: deret harian}, hasilnya sama dengan ml.daily_series(grup produk) tapi sekali jalan (tanpa groupby per produk)."""
    if df.empty:
        return {}
    # Jumlah per (produk, hari) lewat urutan kunci integer: jauh lebih hemat memori daripada groupby 2 level pada jutaan baris.
    nama = df["product"].cat.categories
    hari_all = df["date"].to_numpy().astype("datetime64[D]").astype("int64")
    d0 = int(hari_all.min())
    span = int(hari_all.max()) - d0 + 1
    key = df["product"].cat.codes.to_numpy().astype("int64") * span + (hari_all - d0)
    del hari_all
    urut = np.argsort(key, kind="stable")
    key = key[urut]
    awal_grup = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    nilai = np.add.reduceat(df["quantity"].to_numpy(dtype="float64")[urut], awal_grup)
    del urut
    kunci_unik = key[awal_grup]
    del key, awal_grup
    kode, hari = kunci_unik // span, kunci_unik % span + d0
    del kunci_unik
    batas = np.flatnonzero(np.diff(kode)) + 1
    mulai, akhir = np.r_[0, batas], np.r_[batas, len(kode)]
    tipe_tgl, idx_cache, hasil = df["date"].dtype, {}, {}
    for a, b in zip(mulai, akhir):
        d = hari[a:b]
        awal, n = int(d[0]), int(d[-1] - d[0]) + 1
        arr = np.zeros(n)
        arr[d - d[0]] = nilai[a:b]
        idx = idx_cache.get((awal, n))
        if idx is None:
            idx = pd.date_range(pd.Timestamp(np.datetime64(awal, "D")), periods=n, freq="D").astype(tipe_tgl)
            idx_cache[(awal, n)] = idx
        hasil[str(nama[kode[a]])] = pd.Series(arr, index=idx, name="quantity")
    return hasil


def all_series(sid):
    """Deret harian semua produk milik sesi ini, untuk model global lintas produk. Dihitung sekali per versi data."""
    def bangun():
        hasil = _bangun_series(sales_df(sid))
        lepas_memori()
        return hasil
    return _memo(sid, "series", bangun)


def _produk_dari_sales(sid):
    return [r["product"] for r in q_sid(sid, "SELECT DISTINCT product FROM sales WHERE session_id = ? ORDER BY product", (sid,))]


def all_products(sid):
    dari_sales = _memo(sid, "produk", lambda: _produk_dari_sales(sid))
    dari_stok = [r["product"] for r in q_sid(sid, "SELECT product FROM stock WHERE session_id = ?", (sid,))]
    return sorted(set(dari_sales) | set(dari_stok)) if dari_stok else list(dari_sales)


PILIHAN_MAKS = 300      # daftar produk yang dirender langsung di halaman; sisanya dicari lewat /api/produk


def pilihan_produk(products, terpilih=""):
    """(daftar untuk dropdown, apakah daftar dipotong). Produk yang sedang dipilih selalu ikut."""
    if len(products) <= PILIHAN_MAKS:
        return products, False
    daftar = products[:PILIHAN_MAKS]
    if terpilih and terpilih not in daftar:
        daftar = [terpilih] + daftar
    return daftar, True


@app.route("/api/produk")
def api_produk():
    q = (request.args.get("q") or "").strip().lower()
    produk = all_products(current_sid())
    if not q:
        return jsonify(produk[:20])
    awal = [p for p in produk if p.lower().startswith(q)]
    if len(awal) < 20:
        sisa = [p for p in produk if q in p.lower() and not p.lower().startswith(q)]
        awal = awal + sisa[:20 - len(awal)]
    return jsonify(awal[:20])


def stock_map(sid):
    return {r["product"]: dict(r) for r in q_sid(sid, "SELECT * FROM stock WHERE session_id = ?", (sid,))}


def status_model(sid):
    """('siap' | 'melatih' | 'gagal', pesan). Model global dilatih di thread latar, BUKAN di dalam request:
    melatih dari puluhan ribu seri bisa makan menit-jam, dan request web yang menggantung akan dimatikan server (timeout)."""
    ws = _workspaces.get(sid)
    semua = all_series(sid)
    cache = cache_of(sid)
    if not semua or ws is None or app.config.get("TESTING") or ml.bundle_siap(semua, cache):
        return "siap", None            # (saat uji otomatis, pelatihan berjalan langsung / sinkron)
    with ws.mem_lock:
        st = ws.latih
        if st.get("ver") == ws.ver:
            if st.get("status") == "melatih":
                return "melatih", None
            if st.get("status") == "gagal":
                ws.latih = {}              # laporkan sekali; permintaan berikutnya mencoba lagi
                return "gagal", st.get("pesan")
        ver = ws.ver
        ws.latih = {"ver": ver, "status": "melatih"}

    def kerja():
        try:
            ml._get_bundle(semua, cache)
            hasil = {"ver": ver, "status": "selesai"}
            lepas_memori()
        except Exception as e:             # mis. MemoryError di server kecil
            app.logger.exception("Gagal melatih model global")
            hasil = {"ver": ver, "status": "gagal", "pesan": f"{type(e).__name__}: {e}"[:200]}
        with ws.mem_lock:
            ws.latih = hasil

    threading.Thread(target=kerja, daemon=True).start()
    return "melatih", None


@app.route("/api/model/status")
def api_model_status():
    status, pesan = status_model(current_sid())
    return jsonify({"status": status, "pesan": pesan})


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


# ------------------------------------------------------------------- alerts
def add_alert(sid, product, level, title, message, key):
    try:
        x_sid(sid,
              "INSERT INTO alerts(session_id, created_at, product, level, title, message, key) VALUES (?,?,?,?,?,?,?)",
              (sid, now_str(), product, level, title, message, key))
        return True
    except sqlite3.IntegrityError:  # alert yang sama sudah pernah dibuat
        return False


def check_alerts(sid):
    """Cek otomatis (khusus ruang kerja sesi ini): stok di bawah minimum, prediksi stok habis, dan anomali penjualan."""
    created = 0
    stocks = stock_map(sid)
    semua = all_series(sid)
    for product in all_products(sid):
        series = semua.get(product)
        if series is None or series.empty:
            continue
        last = series.index[-1]
        last_s = last.strftime("%Y-%m-%d")

        # 1) Anomali penjualan hari terakhir dibanding 30 hari sebelumnya
        if len(series) >= 15:
            hist = series.iloc[-31:-1]
            mu, sd, v = hist.mean(), hist.std(), series.iloc[-1]
            if sd > 0 and v > mu + 2 * sd:
                created += add_alert(sid, product, "info", f"Lonjakan penjualan: {product}",
                                     f"Penjualan pada {last_s} sebesar {v:.0f} unit, jauh di atas rata-rata ({mu:.1f} unit/hari).",
                                     f"spike|{product}|{last_s}")
            elif sd > 0 and v < mu - 2 * sd:
                created += add_alert(sid, product, "warning", f"Penjualan turun drastis: {product}",
                                     f"Penjualan pada {last_s} sebesar {v:.0f} unit, jauh di bawah rata-rata ({mu:.1f} unit/hari).",
                                     f"drop|{product}|{last_s}")

        st = stocks.get(product)
        if not st:
            continue
        cur = float(st["current_stock"])

        # 2) Stok di bawah batas minimum
        if cur <= st["min_stock"]:
            created += add_alert(sid, product, "warning", f"Stok menipis: {product}",
                                 f"Stok saat ini {cur:.0f} unit, sudah di bawah batas minimum ({st['min_stock']:.0f} unit).",
                                 f"min|{product}|{last_s}|{cur:.0f}")

        # 3) Prediksi ML: stok habis dalam (lead time + 7) hari
        if len(series) >= ml.MIN_DAYS:
            horizon = int(st["lead_time"]) + 7
            mdl, metrics = ml.train_and_evaluate(series, cache_key=product, semua=semua, cache=cache_of(sid))
            target = last + pd.Timedelta(days=1)
            rec = ml.recommend(series, mdl, metrics, target, horizon, cur,
                               lead_time_std=LEAD_TIME_CV * float(st["lead_time"]))
            so = rec["stockout_date"]
            if so is not None:
                days_left = (so - last).days
                level = "danger" if days_left <= int(st["lead_time"]) + 1 else "warning"
                created += add_alert(
                    sid, product, level, f"Stok diprediksi habis: {product}",
                    f"Stok {cur:.0f} unit diperkirakan habis {so.strftime('%d-%m-%Y')} "
                    f"({days_left} hari lagi). Disarankan memesan sekitar {rec['order_qty']} unit "
                    f"(lead time pengiriman {st['lead_time']} hari).",
                    f"stockout|{product}|{last_s}|{cur:.0f}")
    return created


_alert_lock = threading.Lock()   # menjaga daftar sesi yang sedang dicek (sebentar saja)
_checking = set()


def safe_check_alerts(sid=None):
    """Satu pengecekan per sesi dalam satu waktu; kalau sedang berjalan / sesi tidak dikenal, lewati."""
    if not _alert_lock.acquire(timeout=1):  # kunci hanya dipegang sebentar; jangan lewati sesi lain
        return 0
    try:
        if sid is None or sid not in _workspaces or sid in _checking:
            return 0
        _checking.add(sid)
    finally:
        _alert_lock.release()
    try:
        return check_alerts(sid)
    except Exception:
        app.logger.exception("Gagal mengecek alert")
        return 0
    finally:
        with _alert_lock:
            _checking.discard(sid)


def check_alerts_async(sid):
    if app.config.get("TESTING"):
        safe_check_alerts(sid)
    else:
        threading.Thread(target=safe_check_alerts, args=(sid,), daemon=True).start()


# ------------------------------------------------------------------ filters
@app.template_filter("num")
def fmt_num(v, d=0):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if d == 0 and isinstance(v, float) and abs(v) < 100 and v != int(v):
        d = 2   # sale_amount FreshRetailNet sudah dinormalisasi (mis. 1,35), jangan dibulatkan jadi 1
    s = f"{v:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


@app.template_filter("rp_short")
def fmt_rp_short(v):
    """Rupiah ringkas: 148.056.000 -> 'Rp 148,1 jt'."""
    if v is None:
        return "-"
    for limit, suffix in ((1e12, "T"), (1e9, "M"), (1e6, "jt"), (1e3, "rb")):
        if abs(v) >= limit:
            return f"Rp {fmt_num(v / limit, 1)} {suffix}"
    return f"Rp {fmt_num(v)}"


@app.template_filter("tgl")
def fmt_date(v):
    if v is None:
        return "-"
    return f"{ml.HARI[v.weekday()]}, {v.strftime('%d-%m-%Y')}"


@app.context_processor
def inject_globals():
    sid = session.get("sid")
    row = None
    if sid in _workspaces:
        row = q_sid(sid, "SELECT COUNT(*) AS n FROM alerts WHERE session_id = ? AND is_read = 0", (sid,), one=True)
    return {"unread_alerts": row["n"] if row else 0, "csrf_token": csrf_token}


# ---------------------------------------------------------------- dashboard
DASH_PER_HALAMAN = 100
_URUT_STATUS = {"danger": 0, "warning": 1, "secondary": 2, "success": 3}


def _hitung_dash(sid):
    """Bagian dashboard yang hanya bergantung pada data penjualan (dihitung sekali per versi data)."""
    df = sales_df(sid)
    hasil = {"records": len(df), "qty30": 0.0, "rev30": 0.0, "last_date": None,
             "chart": {"labels": [], "values": []}, "avg_map": {}}
    if df.empty:
        return hasil
    last = df["date"].max()
    last30 = df[df["date"] > last - pd.Timedelta(days=30)]
    hasil.update(qty30=float(last30["quantity"].sum()),
                 rev30=float((last30["quantity"] * last30["price"]).sum()), last_date=last)
    s = ml.daily_series(df).iloc[-90:]
    hasil["chart"] = {"labels": [d.strftime("%Y-%m-%d") for d in s.index], "values": [float(v) for v in s.values]}

    # Rata-rata 14 hari terakhir tiap produk, dihitung sekali untuk semua produk.
    rentang = df.groupby("product", observed=True)["date"].agg(["min", "max"]).reindex(df["product"].cat.categories)
    batas = (rentang["max"] - pd.Timedelta(days=14)).to_numpy()[df["product"].cat.codes.to_numpy()]
    jumlah14 = df.loc[df["date"].to_numpy() > batas].groupby("product", observed=True)["quantity"].sum()
    n_hari = ((rentang["max"] - rentang["min"]).dt.days + 1).clip(upper=14)
    avg = (jumlah14.reindex(rentang.index).fillna(0.0) / n_hari).dropna()
    avg.index = avg.index.astype(str)
    hasil["avg_map"] = avg.to_dict()
    return hasil


@app.route("/")
def dashboard():
    sid = current_sid()
    dasar = _memo(sid, "dash", lambda: _hitung_dash(sid))
    stocks = stock_map(sid)
    products = all_products(sid)
    summary = {"products": len(products), "records": dasar["records"], "qty30": dasar["qty30"],
               "rev30": dasar["rev30"], "last_date": dasar["last_date"]}
    chart = dasar["chart"]
    avg_map = dasar["avg_map"]

    stock_rows = []
    if dasar["records"]:
        for p in products:
            avg = float(avg_map.get(p, 0.0))
            st = stocks.get(p)
            cover = st["current_stock"] / avg if st and avg > 0 else None
            if not st:
                status = ("secondary", "Stok belum diatur")
            elif st["current_stock"] <= st["min_stock"] or (cover is not None and cover < st["lead_time"] + 2):
                status = ("danger", "Kritis")
            elif cover is not None and cover < 14:
                status = ("warning", "Waspada")
            else:
                status = ("success", "Aman")
            stock_rows.append({"product": p, "stock": st["current_stock"] if st else None,
                               "avg": avg, "cover": cover, "status": status})

    # Tabel dibatasi per halaman (50 ribu baris HTML membuat browser macet); datanya tetap utuh di server.
    hitung_status = {}
    for r in stock_rows:
        hitung_status[r["status"][0]] = hitung_status.get(r["status"][0], 0) + 1
    cari = (request.args.get("q") or "").strip()
    if cari:
        stock_rows = [r for r in stock_rows if cari.lower() in r["product"].lower()]
    if len(stock_rows) > DASH_PER_HALAMAN:
        stock_rows.sort(key=lambda r: (_URUT_STATUS[r["status"][0]], r["cover"] if r["cover"] is not None else float("inf")))
    total_baris = len(stock_rows)
    n_halaman = max(1, -(-total_baris // DASH_PER_HALAMAN))
    try:
        halaman = min(max(int(request.args.get("page", 1)), 1), n_halaman)
    except ValueError:
        halaman = 1
    stock_rows = stock_rows[(halaman - 1) * DASH_PER_HALAMAN: halaman * DASH_PER_HALAMAN]

    alerts = query_sesi("SELECT * FROM alerts WHERE session_id = ? ORDER BY id DESC LIMIT 5", (sid,))
    return render_template("dashboard.html", summary=summary, chart=chart, stock_rows=stock_rows, alerts=alerts,
                           tabel={"total": total_baris, "halaman": halaman, "n_halaman": n_halaman,
                                  "per": DASH_PER_HALAMAN, "q": cari, "status": hitung_status,
                                  "ada_produk": bool(products)})


@app.route("/input", methods=["GET", "POST"])
def input_data():
    sid = current_sid()
    if request.method == "POST":
        try:
            d = datetime.strptime(request.form["date"], "%Y-%m-%d").strftime("%Y-%m-%d")
            product = request.form["product"].strip()
            qty = float(request.form["quantity"])
            price = float(request.form.get("price") or 0)
            if not product or qty < 0 or price < 0:
                raise ValueError
        except (KeyError, ValueError):
            flash("Penjualan belum bisa disimpan. Pastikan tanggal terisi, nama produk diisi, dan jumlah berupa angka 0 atau lebih.", "danger")
            return redirect(url_for("input_data"))
        execute_sesi("INSERT INTO sales(session_id, date, product, quantity, price) VALUES (?,?,?,?,?)",
                     (sid, d, product, qty, price))
        data_berubah(sid)
        if request.form.get("reduce_stock"):
            execute_sesi("UPDATE stock SET current_stock = MAX(current_stock - ?, 0), updated_at = ? "
                         "WHERE session_id = ? AND product = ?", (qty, now_str(), sid, product))
        flash(f"Penjualan {product} ({qty:g} unit, {d}) berhasil disimpan.", "success")
        check_alerts_async(sid)
        return redirect(url_for("input_data"))

    # Urut seluruh tabel hanya sekali per versi data (di data jutaan baris, ini yang paling lama).
    records = _memo(sid, "terbaru", lambda: q_sid(
        sid, "SELECT * FROM sales WHERE session_id = ? ORDER BY date DESC, id DESC LIMIT 100", (sid,)))
    total = _memo(sid, "jumlah", lambda: q_sid(
        sid, "SELECT COUNT(*) AS n FROM sales WHERE session_id = ?", (sid,), one=True)["n"])
    pilihan, _ = pilihan_produk(all_products(sid))
    return render_template("input.html", records=records, total=total, products=pilihan,
                           stocks=list(stock_map(sid).values()), today=datetime.now().strftime("%Y-%m-%d"))


def parse_dates_safe(s):
    """Tanggal ISO (2025-01-05) dibaca dulu apa adanya; sisanya dicoba sebagai hari/bulan/tahun (05/01/2025)."""
    text = s.astype(str).str.strip()
    out = pd.to_datetime(text, format="ISO8601", errors="coerce")
    miss = out.isna()
    if miss.any():
        out[miss] = pd.to_datetime(text[miss], errors="coerce", dayfirst=True)
    return out


ALERT_MAKS_BARIS_UPLOAD = int(os.environ.get("ALERT_MAKS_BARIS_UPLOAD", "300000"))   # di atas ini, cek alert otomatis setelah upload dilewati
CHUNK_BARIS = 200_000   # baris yang diproses sekali jalan; menjaga pemakaian memori tetap kecil walau CSV-nya ratusan MB


def _deteksi_pemisah(stream):
    """Tebak pemisah dari ~64 KB pertama (koma, titik koma, tab, atau |); default koma."""
    import csv
    stream.seek(0)
    contoh = stream.read(65536)
    stream.seek(0)
    teks = contoh.decode("utf-8-sig", errors="replace")
    teks = teks.rsplit("\n", 1)[0] if "\n" in teks else teks      # buang baris terakhir yang mungkin terpotong
    try:
        return csv.Sniffer().sniff(teks, delimiters=",;\t|").delimiter
    except csv.Error:
        header = teks.splitlines()[0] if teks else ""
        return max(",;\t|", key=header.count) if header else ","


def _baca_csv_bertahap(stream, sep):
    """Generator DataFrame (semua kolom sebagai teks). Coba UTF-8 dulu, kalau gagal baru Latin-1."""
    for enc in ("utf-8-sig", "latin-1"):
        stream.seek(0)
        try:
            yield from pd.read_csv(stream, sep=sep, dtype=str, encoding=enc, chunksize=CHUNK_BARIS,
                                   engine="c", on_bad_lines="skip", skipinitialspace=True)
            return
        except UnicodeDecodeError:
            if enc == "latin-1":
                raise


def lepas_memori():
    """Kembalikan memori yang sudah dibebaskan Python ke sistem (glibc/Linux). Pada data jutaan baris, tanpa ini proses
    tetap 'memegang' ratusan MB bekas salinan sementara. Di OS lain (Windows/macOS) tidak melakukan apa-apa."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _panaskan(sid):
    """Setelah upload besar: siapkan data di memori di latar belakang, supaya halaman pertama yang dibuka tidak menunggu."""
    try:
        _memo(sid, "dash", lambda: _hitung_dash(sid))
    except Exception:
        app.logger.exception("Gagal menyiapkan data setelah upload")
    finally:
        lepas_memori()


@app.route("/input/upload", methods=["POST"])
def upload_csv():
    f = request.files.get("file")
    if not f or not f.filename:
        flash("Belum ada file yang dipilih. Pilih file .csv di kolom File CSV, lalu klik Upload & Impor.", "warning")
        return redirect(url_for("input_data"))

    aliases = {
        "date": ["tanggal", "date", "tgl"],
        "product": ["produk", "product", "nama_produk", "barang", "item"],
        "quantity": ["jumlah", "quantity", "qty", "terjual", "penjualan"],
        "price": ["harga", "price", "harga_satuan"],
    }
    default_product = (request.form.get("default_product") or "Produk Utama").strip()
    sid = current_sid()
    stream = f.stream                 # werkzeug menyimpannya di file sementara kalau besar, tidak di RAM
    sql = "INSERT INTO sales(session_id, date, product, quantity, price) VALUES (?,?,?,?,?)"

    try:
        sep = _deteksi_pemisah(stream)
    except Exception as e:
        app.logger.warning("Gagal membaca CSV: %s", e)
        flash("File tidak bisa dibaca sebagai CSV. Kalau dari Excel, simpan ulang lewat Save As \u2192 CSV (Comma delimited), lalu upload lagi.", "danger")
        return redirect(url_for("input_data"))

    conn = get_db(sid)
    conn.execute("PRAGMA synchronous = OFF")      # hanya untuk koneksi impor ini; semua baris masuk dalam 1 transaksi
    conn.execute("PRAGMA cache_size = -131072")   # cache 128 MB selama impor (default 2 MB membuat penulisan indeks lambat)
    conn.execute("PRAGMA temp_store = MEMORY")    # pengurutan saat membangun ulang indeks dilakukan di memori
    col = None
    before = imported = 0
    # Kalau sesi ini masih kosong, susun DataFrame di memori sambil mengimpor (tidak perlu membaca ulang jutaan baris dari SQLite).
    kosong = conn.execute("SELECT 1 FROM sales WHERE session_id = ? LIMIT 1", (sid,)).fetchone() is None
    seq = conn.execute("SELECT seq FROM sqlite_sequence WHERE name = 'sales'").fetchone()
    id_awal = int(seq[0]) if seq else 0
    bagian = []
    if kosong:
        # Sesi masih kosong: lepas indeks selama impor lalu bangun ulang sekali di akhir. Memperbarui indeks baris per baris
        # (urutan produk di CSV acak) jauh lebih lambat daripada membangunnya sekaligus. Masih dalam transaksi yang sama,
        # jadi kalau impor gagal, rollback mengembalikan indeksnya juga.
        conn.execute("BEGIN")
        conn.execute("DROP INDEX IF EXISTS idx_sales")
    cache_tgl = {}                                 # teks tanggal -> 'YYYY-MM-DD' (tanggal berulang jutaan kali, parse sekali saja)
    try:
        for raw in _baca_csv_bertahap(stream, sep):
            if col is None:                        # chunk pertama: cek nama kolom
                raw.columns = [str(c).strip().lower() for c in raw.columns]
                col = {k: next((n for n in names if n in raw.columns), None) for k, names in aliases.items()}
                if not col["date"] or not col["quantity"]:
                    conn.close()
                    flash("Kolom wajib tidak ditemukan. CSV harus punya kolom 'tanggal' dan 'jumlah' (opsional: 'produk', 'harga'). Klik Unduh contoh CSV untuk melihat formatnya.", "danger")
                    return redirect(url_for("input_data"))
                nama_kolom = list(raw.columns)
            else:
                raw.columns = nama_kolom
            n = len(raw)
            before += n

            teks_tgl = raw[col["date"]].fillna("").astype(str).str.strip()
            baru = pd.Series(teks_tgl.unique())
            baru = baru[~baru.isin(cache_tgl.keys())]
            if len(baru):
                hasil = parse_dates_safe(baru)
                for t, d in zip(baru, hasil):
                    cache_tgl[t] = None if pd.isna(d) else d.strftime("%Y-%m-%d")
            tgl = teks_tgl.map(cache_tgl)

            qty = pd.to_numeric(raw[col["quantity"]], errors="coerce")
            if col["product"]:
                prod = raw[col["product"]].fillna("").astype(str).str.strip()
            else:
                prod = pd.Series(default_product, index=raw.index)
            price = (pd.to_numeric(raw[col["price"]], errors="coerce").fillna(0)
                     if col["price"] else pd.Series(0.0, index=raw.index))

            ok = tgl.notna() & qty.notna() & (qty >= 0) & (prod != "")
            if not ok.any():
                continue
            rows = zip([sid] * int(ok.sum()), tgl[ok].tolist(), prod[ok].tolist(),
                       qty[ok].astype(float).tolist(), price[ok].astype(float).tolist())
            conn.executemany(sql, rows)
            if kosong:
                bagian.append((pd.to_datetime(tgl[ok]).to_numpy(), pd.Categorical(prod[ok].tolist()),
                               qty[ok].astype(float).to_numpy(), price[ok].astype(float).to_numpy()))
            imported += int(ok.sum())
        if kosong:
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sales ON sales(session_id, product, date)")
        conn.commit()
    except Exception as e:
        conn.rollback()                            # gagal di tengah jalan = tidak ada data setengah masuk
        app.logger.warning("Gagal membaca CSV: %s", e)
        flash("File tidak bisa dibaca sebagai CSV. Kalau dari Excel, simpan ulang lewat Save As \u2192 CSV (Comma delimited), lalu upload lagi.", "danger")
        return redirect(url_for("input_data"))
    finally:
        try:
            conn.close()
        except Exception:
            pass

    if col is None:                                # file kosong / tanpa header
        flash("File tidak bisa dibaca sebagai CSV. Kalau dari Excel, simpan ulang lewat Save As \u2192 CSV (Comma delimited), lalu upload lagi.", "danger")
        return redirect(url_for("input_data"))
    if imported:
        data_berubah(sid)
        df_baru = None
        if kosong and bagian:
            try:
                from pandas.api.types import union_categoricals
                kolom = [[b[i] for b in bagian] for i in range(4)]
                bagian = None                       # lepas rujukan lama; tiap kolom dibebaskan begitu selesai dipakai
                tgl_all = np.concatenate(kolom[0]); kolom[0] = None
                urut = np.argsort(tgl_all, kind="stable")      # id naik sesuai urutan masuk, jadi sama dengan urut (date, id)
                tgl_all = pd.DatetimeIndex(tgl_all[urut])
                prod = union_categoricals(kolom[1], sort_categories=True); kolom[1] = None
                prod = pd.Categorical.from_codes(prod.codes[urut], categories=prod.categories)
                qty_all = np.concatenate(kolom[2])[urut]; kolom[2] = None
                harga_all = np.concatenate(kolom[3])[urut]; kolom[3] = None
                id_all = np.arange(id_awal + 1, id_awal + imported + 1, dtype="int64")[urut]
                del urut
                df_baru = pd.DataFrame({"id": id_all, "date": tgl_all, "product": prod,
                                        "quantity": qty_all, "price": harga_all}, copy=False)
                del id_all, tgl_all, prod, qty_all, harga_all
            except Exception:
                app.logger.exception("Gagal menyusun data di memori; akan dibaca dari database")
                df_baru = None
        bagian = None
        if df_baru is not None:
            _simpan_memo(sid, "sales", df_baru)
        lepas_memori()
        threading.Thread(target=_panaskan, args=(sid,), daemon=True).start()
    skipped = before - imported
    flash(f"{imported} baris berhasil diimpor" + (f", {skipped} baris dilewati (tidak valid)." if skipped else "."),
          "success" if imported else "warning")
    if imported <= ALERT_MAKS_BARIS_UPLOAD:
        check_alerts_async(sid)
    else:
        # Cek alert membaca ulang SELURUH data sesi (jutaan baris = puluhan detik & GB memori), jadi dilewati untuk impor sangat besar.
        flash("Karena datanya sangat besar, pengecekan alert otomatis dilewati. Pengecekan akan berjalan lagi saat Anda menyimpan input manual.", "info")
    return redirect(url_for("input_data"))


@app.route("/input/delete/<int:sale_id>", methods=["POST"])
def delete_sale(sale_id):
    if execute_sesi("DELETE FROM sales WHERE session_id = ? AND id = ?", (current_sid(), sale_id),
                    rowcount=True) == 0:
        abort(404)
    data_berubah(current_sid())
    flash("Data penjualan dihapus.", "info")
    return redirect(url_for("input_data"))


@app.route("/input/clear", methods=["POST"])
def clear_sales():
    sid = current_sid()
    # Hapus tuntas: penjualan, stok, alert, dan cache model (hasil hitungan dari data itu) milik sesi ini.
    for tabel in ("sales", "stock", "alerts"):
        execute_sesi(f"DELETE FROM {tabel} WHERE session_id = ?", (sid,))
    cache_of(sid).clear()
    data_berubah(sid)
    flash("Semua data (penjualan, stok, alert) dan hasil hitungan model dihapus.", "info")
    return redirect(url_for("input_data"))


@app.route("/stok", methods=["POST"])
def update_stock():
    sid = current_sid()
    try:
        product = request.form["product"].strip()
        cur = float(request.form["current_stock"])
        mn = float(request.form.get("min_stock") or 0)
        lt = int(request.form.get("lead_time") or 3)
        if not product or cur < 0 or mn < 0 or lt < 0:
            raise ValueError
    except (KeyError, ValueError):
        flash("Stok belum bisa disimpan. Pastikan nama produk diisi, dan stok, stok minimum, serta lead time berupa angka 0 atau lebih.", "danger")
        return redirect(url_for("input_data"))
    execute_sesi(
        """INSERT INTO stock(session_id, product, current_stock, min_stock, lead_time, updated_at)
           VALUES (?,?,?,?,?,?)
           ON CONFLICT(session_id, product) DO UPDATE SET current_stock = excluded.current_stock,
           min_stock = excluded.min_stock, lead_time = excluded.lead_time, updated_at = excluded.updated_at""",
        (sid, product, cur, mn, lt, now_str()),
    )
    flash(f"Stok {product} diperbarui menjadi {cur:g} unit.", "success")
    check_alerts_async(sid)
    return redirect(url_for("input_data") + "#stok")


# ---------------------------------------------------------------- prediksi
@app.route("/prediksi", methods=["GET", "POST"])
def predict():
    sid = current_sid()
    semua_produk = all_products(sid)
    stocks = stock_map(sid)
    df_all = sales_df(sid)
    default_date = (df_all["date"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d") if not df_all.empty \
        else datetime.now().strftime("%Y-%m-%d")
    dipilih = (request.args.get("product") or "").strip()
    if dipilih not in semua_produk:
        dipilih = semua_produk[0] if semua_produk else ""
    products, produk_banyak = pilihan_produk(semua_produk, dipilih)
    form = {"product": dipilih, "target_date": default_date,
            "coverage": "7", "service": "1.65", "current_stock": ""}
    result = None
    melatih = False

    if request.method == "POST":
        form.update(request.form.to_dict())
        product = form["product"]
        try:
            target = pd.Timestamp(datetime.strptime(form["target_date"], "%Y-%m-%d"))
            coverage = min(max(int(form.get("coverage") or 7), 1), 90)
            z = float(form.get("service") or 1.65)
            cur = float(form["current_stock"]) if form.get("current_stock", "") != "" else None
        except ValueError:
            flash("Prediksi belum bisa dihitung. Pastikan produk dipilih, tanggal terisi, dan stok saat ini berupa angka.", "danger")
            return render_template("prediksi.html", products=products, produk_banyak=produk_banyak,
                                   stocks=stocks, form=form, result=None)

        semua = all_series(sid)
        series = semua.get(product, pd.Series(dtype=float)) if product else pd.Series(dtype=float)
        if product and product not in semua:
            flash(f"Produk '{product}' tidak ditemukan di data.", "warning")
        elif len(series) < ml.MIN_DAYS:
            flash(f"Data {product or 'produk'} kurang. Minimal {ml.MIN_DAYS} hari data penjualan.", "warning")
        elif target > series.index[-1] + pd.Timedelta(days=365):
            flash("Tanggal prediksi maksimal 1 tahun setelah data terakhir.", "warning")
        elif len(series) >= ml.MIN_HARI_GLOBAL and (ms := status_model(sid))[0] != "siap":
            if ms[0] == "gagal":
                flash(f"Model gagal dilatih ({ms[1]}). Coba lagi; kalau tetap gagal, kurangi jumlah produk di data.", "danger")
            else:
                melatih = True      # halaman menampilkan penanda 'sedang dilatih' dan mengulang sendiri begitu siap
        else:
            model, metrics = ml.train_and_evaluate(series, cache_key=product, semua=semua, cache=cache_of(sid))
            st = stocks.get(product)
            lt_std = LEAD_TIME_CV * float(st["lead_time"]) if st else 0.0
            rec = ml.recommend(series, model, metrics, target, coverage, cur, z, lead_time_std=lt_std)
            last = series.index[-1]

            # data grafik: 60 hari histori + prediksi
            start_hist = min(last - pd.Timedelta(days=59), target - pd.Timedelta(days=14))
            hist = series[series.index >= start_hist]
            fc = rec["forecast"]
            idx = hist.index.union(fc.index)
            chart = {
                "labels": [d.strftime("%Y-%m-%d") for d in idx],
                "actual": [float(hist[d]) if d in hist.index else None for d in idx],
                "pred": [round(float(fc[d]), 2) if d in fc.index and d > last else None for d in idx],
                "window": [round(float(fc[d]), 2) if d in fc.index and target <= d <= rec["window_end"] else None
                           for d in idx],
            }
            table = [{"date": d, "pred": float(v)} for d, v in rec["window"].items()]
            result = {"product": product, "rec": rec, "metrics": metrics, "chart": chart,
                      "table": table, "cur": cur, "z": z,
                      "service": {1.28: "90%", 1.65: "95%", 2.33: "99%"}.get(z, f"z={z}")}

            so = rec["stockout_date"]
            if so is not None and so <= rec["window_end"]:
                add_alert(sid, product, "danger", f"Stok diprediksi habis: {product}",
                          f"Berdasarkan prediksi, stok {cur:.0f} unit akan habis {so.strftime('%d-%m-%Y')}. "
                          f"Rekomendasi pesan {rec['order_qty']} unit sebelum {target.strftime('%d-%m-%Y')}.",
                          f"pred|{product}|{target.date()}|{cur:.0f}")

    return render_template("prediksi.html", products=products, produk_banyak=produk_banyak,
                           stocks=stocks, form=form, result=result, melatih=melatih)


# -------------------------------------------------------------------- tren
RANKING_MAKS = 50


@app.route("/tren")
def trend():
    product = request.args.get("product", "")
    period = request.args.get("period", "harian")
    start = request.args.get("start", "")
    end = request.args.get("end", "")
    sid = current_sid()
    semua_produk = all_products(sid)
    products, produk_banyak = pilihan_produk(semua_produk, product)
    df = sales_df(sid, product or None)
    if start:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end:
        df = df[df["date"] <= pd.Timestamp(end)]
    ctx = {"products": products, "produk_banyak": produk_banyak, "product": product, "period": period, "start": start, "end": end, "data": None}
    if df.empty:
        return render_template("tren.html", **ctx)

    series = ml.daily_series(df)
    rule = {"harian": "D", "mingguan": "W", "bulanan": "MS"}.get(period, "D")
    agg = series.resample(rule).sum()
    ma_win = {"harian": 7, "mingguan": 4, "bulanan": 3}.get(period, 7)
    ma = agg.rolling(ma_win, min_periods=1).mean()
    fmt = "%Y-%m" if period == "bulanan" else "%Y-%m-%d"

    dow = series.groupby(series.index.dayofweek).mean().reindex(range(7), fill_value=0)
    last30, prev30 = series.iloc[-30:].sum(), series.iloc[-60:-30].sum()
    growth = (last30 - prev30) / prev30 * 100 if len(series) >= 60 and prev30 > 0 else None

    df = df.assign(revenue=df["quantity"] * df["price"])
    ranking = (df.groupby("product", observed=True).agg(qty=("quantity", "sum"), revenue=("revenue", "sum"))
               .sort_values("qty", ascending=False).reset_index())
    ranking_total = len(ranking)
    ranking = ranking.head(RANKING_MAKS)

    rows = [{"label": d.strftime(fmt), "qty": float(v), "ma": float(m)}
            for d, v, m in zip(agg.index, agg.values, ma.values)][::-1]
    ctx["data"] = {
        "labels": [d.strftime(fmt) for d in agg.index],
        "qty_values": [float(v) for v in agg.values],
        "ma":[round(float(v), 2) for v in ma.values],
        "ma_win": ma_win,
        "dow_labels": ml.HARI,
        "dow_values": [round(float(v), 2) for v in dow.values],
        "best_dow": ml.HARI[int(dow.values.argmax())],
        "total": float(series.sum()),
        "avg": float(series.mean()),
        "peak_date": series.idxmax(),
        "peak_val": float(series.max()),
        "growth": growth,
        "revenue": float(df["revenue"].sum()),
        "ranking": ranking.to_dict("records"),
        "ranking_total": ranking_total,
        "rows": rows,
        "first": series.index[0],
        "last": series.index[-1],
    }
    return render_template("tren.html", **ctx)


# ------------------------------------------------------------------ alerts
@app.route("/alerts")
def alerts_page():
    alerts = query_sesi("SELECT * FROM alerts WHERE session_id = ? ORDER BY id DESC LIMIT 200", (current_sid(),))
    return render_template("alerts.html", alerts=alerts)


@app.route("/alerts/check", methods=["POST"])
def alerts_check():
    n = safe_check_alerts(current_sid())
    flash(f"Pengecekan selesai: {n} alert baru." if n else "Pengecekan selesai: tidak ada alert baru.",
          "success" if n else "info")
    return redirect(url_for("alerts_page"))


@app.route("/alerts/read-all", methods=["POST"])
def alerts_read_all():
    execute_sesi("UPDATE alerts SET is_read = 1 WHERE session_id = ?", (current_sid(),))
    return redirect(url_for("alerts_page"))


@app.route("/alerts/clear", methods=["POST"])
def alerts_clear():
    execute_sesi("DELETE FROM alerts WHERE session_id = ?", (current_sid(),))
    return redirect(url_for("alerts_page"))


@app.route("/api/alerts/unread")
def api_unread():
    rows = query_sesi("SELECT id, created_at, product, level, title, message FROM alerts "
                      "WHERE session_id = ? AND is_read = 0 ORDER BY id DESC LIMIT 20", (current_sid(),))
    return jsonify({"count": len(rows), "alerts": [dict(r) for r in rows]})


@app.route("/api/alerts/<int:alert_id>/read", methods=["POST"])
def api_read(alert_id):
    if execute_sesi("UPDATE alerts SET is_read = 1 WHERE session_id = ? AND id = ?", (current_sid(), alert_id),
                    rowcount=True) == 0:
        abort(404)
    return jsonify({"ok": True})


# ------------------------------------------------------- hasil model ML (Python)
GAMBAR_MODEL = {"forecast_vs_actual.png", "feature_importance.png", "shap_bar.png", "shap_summary.png",
             "shap_contoh.png", "simulasi_stok_contoh.png"}
EKSPOR_MODEL = {"perbandingan_model": "perbandingan_model.csv", "cek_overfitting": "cek_overfitting.csv",
             "kebijakan_stok": "ringkasan_kebijakan_stok.csv", "simulasi_per_sku": "simulasi_per_sku.csv",
             "prediksi_contoh": "prediksi_contoh.csv", "shap": "shap_mean_abs.csv",
             "sensitivitas_biaya": "sensitivitas_biaya.csv",
             "akurasi_agregat": "akurasi_agregat.csv",
             "rolling_per_hari": "rolling_per_hari.csv", "rolling_ringkasan": "rolling_ringkasan.csv",
             "validasi_csv_internal": "validasi_csv_internal.csv"}


def baca_model(nama):
    path = os.path.join(HASIL_MODEL_DIR, nama)
    return pd.read_csv(path) if os.path.exists(path) else None


def hasil_model():
    """Membaca hasil pipeline Python (pipeline_model/latih_model.py, shap_analisis.py, optimasi_stok.py)."""
    perbandingan = baca_model("perbandingan_model.csv")
    if perbandingan is None:
        return None
    pred = baca_model("prediksi_contoh.csv")
    model_cols = [c for c in pred.columns if c not in ("seri", "dt", "sale_amount", "stock_hour6_22_cnt")]
    total = pred.groupby("dt")[["sale_amount"] + model_cols].sum().reset_index()
    per_sku = {s: g[["dt", "sale_amount"] + model_cols].round(2).to_dict("list") for s, g in pred.groupby("seri")}
    shap_df = baca_model("shap_mean_abs.csv")
    if shap_df is not None:
        shap_df.columns = ["fitur", "nilai"]
    stok = baca_model("ringkasan_kebijakan_stok.csv")
    overfit = baca_model("cek_overfitting.csv")
    sens = baca_model("sensitivitas_biaya.csv")
    agr = baca_model("akurasi_agregat.csv")
    agregat = None
    if agr is not None:
        p = agr.pivot(index="Level", columns="Model", values="Akurasi (%)")
        urut = [lv for lv in ("Harian per toko-produk (metrik resmi)", "Total 7 hari per toko-produk", "Harian per toko",
                              "Total 7 hari per toko") if lv in p.index]
        agregat = {"model": list(dict.fromkeys(agr["Model"])), "baris": [(lv, p.loc[lv].to_dict()) for lv in urut]}
    rph, rrs = baca_model("rolling_per_hari.csv"), baca_model("rolling_ringkasan.csv")
    validasi_csv = baca_model("validasi_csv_internal.csv")
    rolling = {"per_hari": rph.to_dict("records"), "ringkasan": rrs.to_dict("records")} if rph is not None and rrs is not None else None
    ens_path = os.path.join(HASIL_MODEL_DIR, "ensemble.json")
    ens = {}
    if os.path.exists(ens_path):
        with open(ens_path, encoding="utf-8") as fh:
            ens = json.load(fh)
    kita = perbandingan[perbandingan["Sumber"] != "Tabel 3 paper"]
    return {
        "perbandingan": perbandingan.fillna("").to_dict("records"),
        "overfitting": overfit.to_dict("records") if overfit is not None else [],
        "stok": stok.fillna("").to_dict("records") if stok is not None else [],
        "sensitivitas": sens.to_dict("records") if sens is not None else [],
        "shap": shap_df.head(12).to_dict("records") if shap_df is not None else [],
        "terbaik": kita.iloc[0]["Model"],
        "ensemble": ens,
        "agregat": agregat,
        "rolling": rolling,
        "validasi_csv": validasi_csv.to_dict("records") if validasi_csv is not None else [],
        "chart": {"total": total.round(2).to_dict("list"), "per_sku": per_sku, "models": model_cols},
        "periode": f"{pred['dt'].min()} s/d {pred['dt'].max()}",
        "n_sku": int(pred["seri"].nunique()),
    }


@app.route("/model-ml")
def model_ml():
    """Halaman Model ML sudah dihapus dari aplikasi; alamat lamanya diarahkan ke Dashboard."""
    return redirect(url_for("dashboard"))


@app.route("/hasil-model/<path:nama>")
def gambar_model(nama):
    if nama not in GAMBAR_MODEL:
        abort(404)
    return send_from_directory(HASIL_MODEL_DIR, nama)


@app.route("/ekspor/<nama>.csv")
def ekspor_csv(nama):
    if nama not in EKSPOR_MODEL:
        abort(404)
    return send_from_directory(HASIL_MODEL_DIR, EKSPOR_MODEL[nama], as_attachment=True,
                              download_name=f"stokpintar_{nama}.csv")


@app.route("/ekspor/laporan")
def ekspor_laporan():
    """Laporan ringkas siap cetak / simpan PDF (Ctrl+P di browser)."""
    hm = hasil_model()
    if hm is None:
        abort(404)
    return render_template("laporan_ekspor.html", hm=hm, dibuat=now_str())


# Bersihkan sisa ruang kerja dari proses sebelumnya, lalu jalankan penyapu berkala (tiap 60 detik).
sweep_workspaces()
threading.Thread(target=_sweeper, daemon=True).start()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
