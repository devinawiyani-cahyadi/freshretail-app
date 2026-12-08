// Web Worker: memuat Python (Pyodide) + library, lalu menjalankan app.py untuk setiap permintaan halaman.
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.29.2/full/';
importScripts(PYODIDE + 'pyodide.js');

let py = null;
let handle = null;
const kirim = (m) => self.postMessage(m);
const progres = (text, pct) => kirim({ type: 'progress', text, pct });

async function mulai(base, prefix, versi) {
  progres('Memuat Python…', 5);
  py = await loadPyodide({ indexURL: PYODIDE });
  progres('Memuat pandas, scikit-learn, LightGBM…', 20);
  await py.loadPackage(['micropip', 'numpy', 'pandas', 'scikit-learn', 'scipy', 'lightgbm', 'sqlite3',
    'jinja2', 'markupsafe', 'click'], { messageCallback: () => {} });
  progres('Memuat Flask…', 65);
  const micropip = py.pyimport('micropip');
  await micropip.install(['flask>=3.0,<4', 'werkzeug>=3.0', 'itsdangerous', 'blinker']);
  progres('Memuat file aplikasi…', 78);
  const q = '?v=' + encodeURIComponent(versi);
  const daftar = await (await fetch(base + 'pages/files.json' + q)).json();
  await Promise.all(daftar.map(async (f) => {
    const r = await fetch(base + f + q);
    if (!r.ok) throw new Error('Gagal memuat ' + f + ' (' + r.status + ')');
    const isi = new Uint8Array(await r.arrayBuffer());
    const folder = '/app/' + f.split('/').slice(0, -1).join('/');
    py.FS.mkdirTree(folder);
    py.FS.writeFile('/app/' + f, isi);
  }));
  progres('Menyiapkan aplikasi…', 92);
  const boot = await (await fetch(base + 'pages/bootstrap.py' + q)).text();
  py.globals.set('PREFIX', prefix);
  await py.runPythonAsync(boot);
  handle = py.globals.get('handle');
  kirim({ type: 'ready' });
}

async function proses(m) {
  let items = null;
  if (m.items) {
    items = [];
    for (const [k, v] of m.items) {
      if (v instanceof Blob) items.push([k, { filename: v.name || 'file', bytes: new Uint8Array(await v.arrayBuffer()) }]);
      else items.push([k, String(v)]);
    }
  }
  let body = m.body ?? null;
  if (body instanceof Blob) body = new Uint8Array(await body.arrayBuffer());
  // null dari JavaScript tidak otomatis jadi None di Python, jadi kirim undefined.
  const res = handle(m.method, m.path, items ?? undefined, m.headers || {}, body ?? undefined);
  return { status: res.status, headers: res.headers, body: res.body };
}

let antrian = Promise.resolve();
self.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'init') {
    mulai(m.base, m.prefix, m.versi).catch((err) => kirim({ type: 'error', text: String(err && err.message || err) }));
    return;
  }
  if (m.type === 'req') {
    antrian = antrian.then(async () => {
      try {
        const r = await proses(m);
        self.postMessage({ type: 'res', id: m.id, ...r }, [r.body.buffer]);
      } catch (err) {
        kirim({ type: 'res', id: m.id, status: 500, headers: [['Content-Type', 'text/plain; charset=utf-8']],
          body: new TextEncoder().encode('Terjadi kesalahan: ' + String(err && err.message || err)) });
      }
    });
  }
};
