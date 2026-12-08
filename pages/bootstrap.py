# Menjalankan app.py (Flask) di dalam browser lewat Pyodide, untuk versi GitHub Pages.
# app.py dan model.py dipakai apa adanya; file ini hanya menyesuaikan lingkungan browser:
#  - browser tidak bisa membuat thread, jadi pekerjaan latar dijalankan langsung (penyapu berkala dilewati,
#    karena data sesi memang hanya hidup selama tab browser terbuka);
#  - setiap permintaan halaman diteruskan ke Flask lewat test client.
import io
import os
import sys
import threading

os.environ.setdefault("STOKPINTAR_TMP", "/tmp")


def _jalankan_langsung(self):
    target = getattr(self, "_target", None)
    if getattr(target, "__name__", "") == "_sweeper":
        return
    try:
        self.run()
    except Exception:
        import traceback
        traceback.print_exc()


threading.Thread.start = _jalankan_langsung

os.chdir("/app")
sys.path.insert(0, "/app")

import app as _aplikasi  # noqa: E402
from js import Object  # noqa: E402
from pyodide.ffi import to_js  # noqa: E402
from werkzeug.datastructures import MultiDict  # noqa: E402

_klien = _aplikasi.app.test_client()
_BASE_URL = "https://localhost" + PREFIX.rstrip("/") + "/"  # noqa: F821 (PREFIX diisi dari worker.js)


def handle(method, path, items, headers, body):
    hdr = {} if headers is None else dict(headers.to_py())
    kw = {}
    if items is not None:
        data = MultiDict()
        for it in items:
            nama, nilai = it[0], it[1]
            if isinstance(nilai, str):
                data.add(nama, nilai)
            else:
                data.add(nama, (io.BytesIO(nilai.bytes.to_bytes()), nilai.filename))
        kw["data"] = data
    elif body is not None:
        kw["data"] = body if isinstance(body, str) else body.to_bytes()
    r = _klien.open(path, method=method, headers=hdr, base_url=_BASE_URL, **kw)
    hasil = {"status": r.status_code, "headers": [[k, v] for k, v in r.headers.items()], "body": r.get_data()}
    return to_js(hasil, dict_converter=Object.fromEntries)
