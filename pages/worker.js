// Web Worker: memuat Python (Pyodide) + library, lalu menjalankan app.py untuk setiap permintaan halaman.
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.29.2/full/';
importScripts(PYODIDE + 'pyodide.js');

let py = null;
let handle = null;
const kirim = (m) => self.postMessage(m);
// Progres dikirim ke halaman: langkah ke-berapa, persen total, dan keterangan (mis. MB yang sudah diunduh).
const LANGKAH = 5;
const progres = (langkah, label, pct, batas, detail) =>
  kirim({ type: 'progress', langkah, langkahTotal: LANGKAH, text: label, pct, batas, detail: detail || '' });
const PAKET = ['micropip', 'numpy', 'pandas', 'scikit-learn', 'scipy', 'lightgbm', 'sqlite3', 'jinja2', 'markupsafe', 'click'];
// Ukuran asli (setelah dibuka) file inti Pyodide 0.29.2. CDN mengirimnya terkompresi, jadi Content-Length lebih kecil.
const UKURAN = { 'pyodide.asm.wasm': 8647684, 'python_stdlib.zip': 2423988, 'pyodide.asm.js': 1074322 };
const mb = (n) => (n / 1048576).toLocaleString('id-ID', { minimumFractionDigits: 1, maximumFractionDigits: 1 });

// Langkah 1: unduh semua file Python & library sambil menghitung byte, supaya persentasenya nyata.
// File yang sudah diunduh disimpan cache browser, jadi langkah 2 tidak mengunduh ulang.
async function unduhSemua() {
  const lock = await (await fetch(PYODIDE + 'pyodide-lock.json')).json();
  const ada = new Set(), antre = [...PAKET];
  while (antre.length) {
    const n = antre.pop();
    if (ada.has(n) || !lock.packages[n]) continue;
    ada.add(n); antre.push(...(lock.packages[n].depends || []));
  }
  const url = ['pyodide.asm.wasm', 'python_stdlib.zip', 'pyodide.asm.js']
    .concat([...ada].map((n) => lock.packages[n].file_name)).map((f) => PYODIDE + f);
  const total = new Array(url.length).fill(0), dapat = new Array(url.length).fill(0);
  let terakhir = 0;
  const lapor = (paksa) => {
    const now = Date.now();
    if (!paksa && now - terakhir < 150) return;
    terakhir = now;
    const d = dapat.reduce((a, b) => a + b, 0), t = Math.max(total.reduce((a, b, i) => a + Math.max(b, dapat[i]), 0), 1);
    progres(1, 'Mengunduh Python & library', 2 + 63 * d / t, 65, mb(d) + ' / ' + mb(t) + ' MB');
  };
  await Promise.all(url.map(async (u, i) => {
    try {
      const r = await fetch(u);
      total[i] = UKURAN[u.split('/').pop()] || Number(r.headers.get('Content-Length')) || 1048576;
      if (!r.body) { dapat[i] = (await r.arrayBuffer()).byteLength; lapor(); return; }
      const baca = r.body.getReader();
      for (;;) {
        const { done, value } = await baca.read();
        if (done) break;
        dapat[i] += value.byteLength; lapor();
      }
    } catch (e) { /* kalau gagal di sini, langkah 2 akan mengunduh sendiri */ }
  }));
  lapor(true);
}

async function mulai(base, prefix, versi) {
  progres(1, 'Mengunduh Python & library', 1, 65);
  await unduhSemua();
  progres(2, 'Menyiapkan Python & library', 65, 80);
  py = await loadPyodide({ indexURL: PYODIDE });
  progres(2, 'Menyiapkan Python & library', 70, 80, 'pandas, scikit-learn, LightGBM');
  await py.loadPackage(PAKET, { messageCallback: () => {} });
  progres(3, 'Memuat Flask', 80, 84);
  const micropip = py.pyimport('micropip');
  await micropip.install(['flask>=3.0,<4', 'werkzeug>=3.0', 'itsdangerous', 'blinker']);
  const q = '?v=' + encodeURIComponent(versi);
  const daftar = await (await fetch(base + 'pages/files.json' + q)).json();
  let selesai = 0;
  progres(4, 'Memuat file aplikasi', 84, 88, '0 / ' + daftar.length + ' file');
  await Promise.all(daftar.map(async (f) => {
    const r = await fetch(base + f + q);
    if (!r.ok) throw new Error('Gagal memuat ' + f + ' (' + r.status + ')');
    const isi = new Uint8Array(await r.arrayBuffer());
    const folder = '/app/' + f.split('/').slice(0, -1).join('/');
    py.FS.mkdirTree(folder);
    py.FS.writeFile('/app/' + f, isi);
    selesai++;
    progres(4, 'Memuat file aplikasi', 84 + 4 * selesai / daftar.length, 88, selesai + ' / ' + daftar.length + ' file');
  }));
  progres(5, 'Menjalankan aplikasi', 88, 100, 'menyiapkan model & halaman');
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
      if (v instanceof Blob) items.push([k, { filename: (v.name !== undefined ? v.name : 'file'), bytes: new Uint8Array(await v.arrayBuffer()) }]);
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
