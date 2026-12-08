/* StokPintar — aplikasi web statis (GitHub Pages). Semua data disimpan di localStorage browser. */
(function () {
  'use strict';
  const $ = s => document.querySelector(s);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const pad = n => String(n).padStart(2, '0');
  const { toDay, toStr } = ML;

  // ------------------------------------------------------------------ format
  function num(v, d = 0) {
    if (v === null || v === undefined || isNaN(v)) return '-';
    return Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d });
  }
  function rpShort(v) {
    for (const [lim, suf] of [[1e12, 'T'], [1e9, 'M'], [1e6, 'jt'], [1e3, 'rb']])
      if (Math.abs(v) >= lim) return `Rp ${num(v / lim, 1)} ${suf}`;
    return 'Rp ' + num(v);
  }
  const dmy = d => { const s = toStr(d); return `${s.slice(8, 10)}-${s.slice(5, 7)}-${s.slice(0, 4)}`; };
  const tgl = d => (d === null || d === undefined) ? '-' : `${ML.HARI[ML.dateParts(d).dow]}, ${dmy(d)}`;
  function nowStr() {
    const t = new Date();
    return `${t.getFullYear()}-${pad(t.getMonth() + 1)}-${pad(t.getDate())} ${pad(t.getHours())}:${pad(t.getMinutes())}`;
  }
  function todayDay() { const t = new Date(); return toDay(`${t.getFullYear()}-${pad(t.getMonth() + 1)}-${pad(t.getDate())}`); }

  // ------------------------------------------------------------------- store
  const KEY = 'stokpintar_v1';
  let DB;
  function save() { try { localStorage.setItem(KEY, JSON.stringify(DB)); } catch (e) { /* storage penuh / diblokir */ } }
  function load() {
    try { DB = JSON.parse(localStorage.getItem(KEY)); } catch (e) { DB = null; }
    if (!DB || !Array.isArray(DB.sales)) DB = { sales: [], stock: {}, alerts: [], nextId: 1, imports: [] };
  }

  // ------------------------------------------- data asli + model terlatih (dari train.py)
  let TRAINED = null;      // isi docs/model/trained_model.json
  let REAL_ROWS = null;    // isi docs/data/penjualan_online_retail.csv
  async function loadAssets() {
    const [m, d] = await Promise.all([
      fetch('model/trained_model.json').then(r => r.ok ? r.json() : null).catch(() => null),
      fetch('data/penjualan_online_retail.csv').then(r => r.ok ? r.text() : null).catch(() => null),
    ]);
    TRAINED = m;
    if (d) {
      REAL_ROWS = d.trim().split(/\r?\n/).slice(1).map(l => {
        const [date, product, quantity, price] = l.split(',');
        return { date, product, quantity: Number(quantity), price: Number(price) };
      });
    }
  }
  // Data bawaan yang belum pernah diubah pengguna boleh diganti otomatis dengan data asli.
  const isUntouchedDefault = () => !DB.sales.length ||
    (!(DB.imports || []).length && DB.sales.every(s => !s.src || s.src === 'contoh' || s.src === 'asli'));
  function seedReal() {
    if (!REAL_ROWS) return false;
    DB.sales = REAL_ROWS.map((r, i) => ({ id: i + 1, ...r, src: 'asli' }));
    DB.nextId = REAL_ROWS.length + 1;
    DB.imports = [];
    DB.stock = {};
    const lastDay = Math.max(...REAL_ROWS.map(r => toDay(r.date)));
    for (const p of [...new Set(REAL_ROWS.map(r => r.product))]) {
      const recent = REAL_ROWS.filter(r => r.product === p && toDay(r.date) > lastDay - 28);
      const avg = recent.reduce((a, r) => a + r.quantity, 0) / 28;
      DB.stock[p] = { current_stock: Math.round(avg * 8), min_stock: Math.round(avg * 3), lead_time: 3, updated_at: nowStr() };
    }
    DB.alerts = [];
    DB.dataset = 'uci3';
    modelCache.clear();
    save();
    return true;
  }
  function seedSample() {
    const { rows, stocks } = ML.generateSample(todayDay() - 1);
    DB.sales = rows.map((r, i) => ({ id: i + 1, ...r, src: 'contoh' }));
    DB.imports = [];
    DB.nextId = rows.length + 1;
    DB.stock = {};
    for (const s of stocks) DB.stock[s.product] = { current_stock: s.stock, min_stock: s.min, lead_time: s.lead, updated_at: nowStr() };
    DB.alerts = [];
    DB.dataset = 'simulasi';
    modelCache.clear();
    save();
  }
  const products =() => [...new Set([...DB.sales.map(s => s.product), ...Object.keys(DB.stock)])].sort();
  const salesOf = p => p ? DB.sales.filter(s => s.product === p) : DB.sales;

  // ------------------------------------------------------- model (dengan cache)
  const modelCache = new Map();
  function getModel(product, series) {
    const sum = series.values.reduce((a, b) => a + b, 0);
    const key = `${product}|${series.start}|${series.values.length}|${sum}`;
    if (!modelCache.has(key)) {
      // Pakai model terlatih (train.py) kalau datanya sama persis dengan data training.
      const t = TRAINED && TRAINED.products[product];
      if (t && toDay(t.series.start) === series.start && t.series.length === series.values.length && Math.abs(t.series.sum - sum) < 1e-6) {
        modelCache.set(key, { model: ML.loadTrained(t), metrics: t.metrics, pretrained: true, info: t });
      } else {
        modelCache.set(key, { ...ML.trainAndEvaluate(series), pretrained: false });
      }
    }
    return modelCache.get(key);
  }

  // ------------------------------------------------------------------ alerts
  function addAlert(product, level, title, message, key) {
    if (DB.alerts.some(a => a.key === key)) return 0;
    const id = (DB.alerts.reduce((m, a) => Math.max(m, a.id), 0)) + 1;
    DB.alerts.push({ id, created_at: nowStr(), product, level, title, message, key, is_read: false });
    return 1;
  }
  function checkAlerts() {
    let created = 0;
    for (const product of products()) {
      const sales = salesOf(product);
      if (!sales.length) continue;
      const series = ML.dailySeries(sales);
      const v = series.values, last = series.start + v.length - 1, lastS = toStr(last);

      if (v.length >= 15) {
        const hist = v.slice(-31, -1);
        const mu = hist.reduce((a, b) => a + b, 0) / hist.length;
        const sd = Math.sqrt(hist.reduce((a, x) => a + (x - mu) ** 2, 0) / (hist.length - 1));
        const x = v[v.length - 1];
        if (sd > 0 && x > mu + 2 * sd)
          created += addAlert(product, 'info', `Lonjakan penjualan: ${product}`,
            `Penjualan ${lastS} = ${num(x)} unit, jauh di atas rata-rata (${num(mu, 1)}/hari).`, `spike|${product}|${lastS}`);
        else if (sd > 0 && x < mu - 2 * sd)
          created += addAlert(product, 'warning', `Penjualan turun drastis: ${product}`,
            `Penjualan ${lastS} = ${num(x)} unit, jauh di bawah rata-rata (${num(mu, 1)}/hari).`, `drop|${product}|${lastS}`);
      }

      const st = DB.stock[product];
      if (!st) continue;
      const cur = Number(st.current_stock);
      if (cur <= st.min_stock)
        created += addAlert(product, 'warning', `Stok menipis: ${product}`,
          `Stok saat ini ${num(cur)} unit, di bawah batas minimum ${num(st.min_stock)}.`, `min|${product}|${lastS}|${cur}`);

      if (v.length >= ML.MIN_DAYS) {
        const horizon = Number(st.lead_time) + 7;
        const { model, metrics } = getModel(product, series);
        const rec = ML.recommend(series, model, metrics, last + 1, horizon, cur);
        if (rec.stockout !== null) {
          const daysLeft = rec.stockout - last;
          created += addAlert(product, daysLeft <= Number(st.lead_time) + 1 ? 'danger' : 'warning',
            `Stok diprediksi habis: ${product}`,
            `Stok ${num(cur)} unit diperkirakan habis ${dmy(rec.stockout)} (${daysLeft} hari lagi). ` +
            `Disarankan pesan ±${num(rec.orderQty)} unit (lead time ${st.lead_time} hari).`,
            `stockout|${product}|${lastS}|${cur}`);
        }
      }
    }
    if (created) save();
    notifyAlerts();
    return created;
  }

  // ----------------------------------------------------- notifikasi & toast
  const SEEN_KEY = 'stokpintar_seen_alerts';
  function getSeen() { try { return new Set(JSON.parse(localStorage.getItem(SEEN_KEY) || '[]')); } catch (e) { return new Set(); } }
  function saveSeen(s) { try { localStorage.setItem(SEEN_KEY, JSON.stringify([...s].slice(-300))); } catch (e) { } }
  function showToast(a) {
    const el = document.createElement('div');
    el.className = 'toast border-' + a.level;
    el.innerHTML = `<div class="toast-header"><i class="bi bi-bell-fill text-${a.level} me-2"></i>
      <strong class="me-auto"></strong><small>${esc(a.created_at)}</small>
      <button type="button" class="btn-close" data-bs-dismiss="toast"></button></div><div class="toast-body"></div>`;
    el.querySelector('strong').textContent = a.title;
    el.querySelector('.toast-body').textContent = a.message;
    $('#toastBox').appendChild(el);
    new bootstrap.Toast(el, { delay: 9000 }).show();
  }
  function updateBadge() {
    const n = DB.alerts.filter(a => !a.is_read).length;
    const b = $('#alertBadge');
    b.textContent = n;
    b.classList.toggle('d-none', n === 0);
  }
  function notifyAlerts() {
    updateBadge();
    const seen = getSeen();
    DB.alerts.filter(a => !a.is_read && !seen.has(a.key)).slice(-3).forEach(a => {
      showToast(a);
      if ('Notification' in window && Notification.permission === 'granted') {
        try { new Notification(a.title, { body: a.message }); } catch (e) { }
      }
    });
    DB.alerts.forEach(a => seen.add(a.key));
    saveSeen(seen);
  }
  function refreshNotifBtn() {
    const lbl = $('#notifLabel');
    if (!('Notification' in window)) { lbl.textContent = 'Notif tidak didukung'; return; }
    lbl.textContent = Notification.permission === 'granted' ? 'Notif Aktif' : 'Aktifkan Notif';
  }
  $('#btnNotif').addEventListener('click', async () => {
    if ('Notification' in window) { try { await Notification.requestPermission(); } catch (e) { } refreshNotifBtn(); }
  });

  // ------------------------------------------------------------------ grafik
  const isMobile = window.matchMedia('(max-width: 575.98px)').matches;
  Chart.defaults.font.size = isMobile ? 10 : 12;
  Chart.defaults.plugins.legend.labels.boxWidth = isMobile ? 10 : 30;
  function xTicks(desktop) {
    return {
      maxTicksLimit: isMobile ? 5 : desktop, maxRotation: isMobile ? 0 : 50, autoSkip: true,
      callback: function (v) {
        const l = this.getLabelForValue(v);
        return (isMobile && /^\d{4}-\d{2}-\d{2}$/.test(l)) ? l.slice(8, 10) + '/' + l.slice(5, 7) : l;
      },
    };
  }
  let charts = [];
  function chart(id, cfg) { charts.push(new Chart(document.getElementById(id), cfg)); }

  // ------------------------------------------------------------ halaman/router
  let flashMsg = null;
  function flash(msg, cat = 'success') { flashMsg = { msg, cat }; }
  function render(html) {
    let f = '';
    if (flashMsg) {
      f = `<div class="alert alert-${flashMsg.cat} alert-dismissible fade show">${esc(flashMsg.msg)}
           <button type="button" class="btn-close" data-bs-dismiss="alert"></button></div>`;
      flashMsg = null;
    }
    $('#app').innerHTML = f + html;
  }
  const stat = (label, value, icon, sub = '') => `
    <div class="col-6 col-lg-3"><div class="card stat p-3 h-100 d-flex flex-row justify-content-between">
      <div><div class="label">${label}</div><div class="value">${value}</div>${sub ? `<div class="small text-muted">${sub}</div>` : ''}</div>
      ${icon ? `<i class="bi ${icon} icon"></i>` : ''}</div></div>`;
  const options = (list, sel) => list.map(p => `<option ${p === sel ? 'selected' : ''}>${esc(p)}</option>`).join('');
  const datalist = () => `<datalist id="productList">${products().map(p => `<option value="${esc(p)}">`).join('')}</datalist>`;

  // ---------------------------------------------------------------- dashboard
  function pageDashboard() {
    const sales = DB.sales;
    let html = `<div class="d-flex flex-wrap justify-content-between align-items-center mb-3 gap-1">
      <h4 class="mb-0 page-title">Dashboard</h4>`;
    if (!sales.length) {
      render(html + `</div><div class="card p-4 text-center">
        <i class="bi bi-database-add display-5 text-primary"></i><h5 class="mt-2">Belum ada data penjualan</h5>
        <p class="text-muted">Masukkan data penjualan sebelumnya atau coba dengan data contoh.</p>
        <div class="d-flex justify-content-center gap-2"><a href="#input" class="btn btn-primary">Input Data</a>
        <button class="btn btn-outline-primary" id="btnSample">Muat Data Contoh</button></div></div>`);
      $('#btnSample').onclick = () => { if (!seedReal()) seedSample(); checkAlerts(); flash('Data contoh dimuat.'); route(); };
      return;
    }
    const lastD = Math.max(...sales.map(s => toDay(s.date)));
    const last30 = sales.filter(s => toDay(s.date) > lastD - 30);
    const qty30 = last30.reduce((a, s) => a + s.quantity, 0);
    const rev30 = last30.reduce((a, s) => a + s.quantity * s.price, 0);
    const series = ML.dailySeries(sales);
    const n = series.values.length, k = Math.max(0, n - 90);

    const rows = products().map(p => {
      const ps = ML.dailySeries(salesOf(p)).values.slice(-14);
      const avg = ps.length ? ps.reduce((a, b) => a + b, 0) / ps.length : 0;
      const st = DB.stock[p];
      const cover = st && avg > 0 ? st.current_stock / avg : null;
      let status;
      if (!st) status = ['secondary', 'Belum diatur'];
      else if (st.current_stock <= st.min_stock || (cover !== null && cover < Number(st.lead_time) + 2)) status = ['danger', 'Kritis'];
      else if (cover !== null && cover < 14) status = ['warning', 'Waspada'];
      else status = ['success', 'Aman'];
      return `<tr><td>${esc(p)}</td><td class="text-end">${st ? num(st.current_stock) : '-'}</td>
        <td class="text-end d-none d-sm-table-cell">${num(avg, 1)}</td>
        <td class="text-end">${cover !== null ? num(cover, 1) + ' hari' : '-'}</td>
        <td><span class="badge text-bg-${status[0]}">${status[1]}</span></td>
        <td class="text-end d-none d-sm-table-cell"><a class="btn btn-sm btn-outline-primary" href="#prediksi?product=${encodeURIComponent(p)}">Prediksi</a></td></tr>`;
    }).join('');
    const alerts = DB.alerts.slice(-5).reverse().map(a => `
      <div class="alert-item ${a.level} ${a.is_read ? 'read' : ''} ps-2 mb-3">
        <div class="fw-semibold small">${esc(a.title)}</div><div class="small text-muted">${esc(a.message)}</div></div>`).join('')
      || '<p class="text-muted small mb-0">Belum ada alert.</p>';

    render(html + `<span class="text-muted small">Data terakhir: ${tgl(lastD)}</span></div>
      <div class="row g-3 mb-4">
        ${stat('Jumlah Produk', num(products().length), 'bi-tags')}
        ${stat('Total Transaksi', num(sales.length), 'bi-receipt')}
        ${stat('Terjual 30 Hari', num(qty30), 'bi-cart-check')}
        ${stat('Omzet 30 Hari', rpShort(rev30), 'bi-cash-coin')}
      </div>
      <div class="row g-3">
        <div class="col-lg-8"><div class="card h-100"><div class="card-header">Penjualan Harian (90 hari terakhir, semua produk)</div>
          <div class="card-body"><div class="chart-box"><canvas id="cDaily"></canvas></div></div></div></div>
        <div class="col-lg-4"><div class="card h-100"><div class="card-header d-flex justify-content-between">Alert Terbaru <a href="#alerts" class="small">Lihat semua</a></div>
          <div class="card-body">${alerts}</div></div></div>
      </div>
      <div class="card mt-4"><div class="card-header">Status Stok per Produk</div>
        <div class="card-body table-responsive"><table class="table table-sm table-nowrap mb-0">
          <thead><tr><th>Produk</th><th class="text-end">Stok</th><th class="text-end d-none d-sm-table-cell">Terjual/Hari</th>
          <th class="text-end">Cukup Untuk</th><th>Status</th><th class="d-none d-sm-table-cell"></th></tr></thead>
          <tbody>${rows}</tbody></table></div></div>`);

    chart('cDaily', {
      type: 'line',
      data: {
        labels: series.values.slice(k).map((_, i) => toStr(series.start + k + i)),
        datasets: [{ label: 'Unit terjual', data: series.values.slice(k), borderColor: '#2563eb', backgroundColor: 'rgba(37,99,235,.12)',
          fill: true, tension: .3, pointRadius: 0, borderWidth: 2 }],
      },
      options: { maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
        plugins: { legend: { display: false } }, scales: { x: { ticks: xTicks(10) } } },
    });
  }

  // ------------------------------------------------------------------- input
  let inputFilter = { product: '', src: '' };
  const srcOf = r => r.src || 'contoh';
  const SRC_BADGE = { csv: ['primary', 'CSV'], manual: ['success', 'Manual'], contoh: ['secondary', 'Simulasi'], asli: ['info', 'Data asli'] };

  function importHistory() {
    const imps = (DB.imports || []).slice().reverse();
    if (!imps.length) return '';
    const items = imps.map((im, i) => {
      const prods = Object.entries(im.products).map(([p, c]) =>
        `<a class="badge rounded-pill text-bg-light border text-decoration-none me-1" href="#tren" data-tren="${esc(p)}">${esc(p)} · ${num(c)} baris <i class="bi bi-graph-up"></i></a>`).join('');
      return `<div class="border rounded p-2 mb-2 ${i === 0 ? 'border-primary bg-primary-subtle' : ''}">
        <div class="d-flex flex-wrap justify-content-between gap-1">
          <div class="fw-semibold small"><i class="bi bi-file-earmark-check text-primary"></i> ${esc(im.file)} ${i === 0 ? '<span class="badge text-bg-primary">Terbaru</span>' : ''}</div>
          <div class="small text-muted">${esc(im.time)}</div></div>
        <div class="small mt-1"><span class="text-success fw-semibold">✓ ${num(im.ok)} baris masuk</span>
          ${im.bad ? `<span class="text-danger ms-2">✗ ${num(im.bad)} baris dilewati</span>` : ''}
          ${im.from ? `<span class="text-muted ms-2">· tanggal ${dmy(toDay(im.from))} s/d ${dmy(toDay(im.to))}</span>` : ''}</div>
        <div class="mt-1">${prods}</div>
        <div class="d-flex flex-wrap gap-2 mt-2">
          <button class="btn btn-sm btn-outline-primary" data-showimp="${im.id}"><i class="bi bi-table"></i> Lihat datanya</button>
          ${im.ok ? `<button class="btn btn-sm btn-outline-danger" data-undoimp="${im.id}"><i class="bi bi-arrow-counterclockwise"></i> Batalkan import ini</button>` : ''}
        </div></div>`;
    }).join('');
    return `<div class="card mt-4" id="impHistory"><div class="card-header"><i class="bi bi-clock-history"></i> Riwayat Import CSV
      <span class="small text-muted fw-normal">— cek di sini apakah file sudah masuk</span></div><div class="card-body">${items}</div></div>`;
  }

  function pageInput() {
    const today = toStr(todayDay());
    const stocks = Object.entries(DB.stock).map(([p, s]) => `<tr><td>${esc(p)}</td><td class="text-end">${num(s.current_stock)}</td>
      <td class="text-end">${num(s.min_stock)}</td><td class="text-end">${s.lead_time} hari</td>
      <td class="small text-muted d-none d-sm-table-cell">${esc(s.updated_at)}</td></tr>`).join('');
    const fl = inputFilter;
    const filtered = DB.sales.filter(r => (!fl.product || r.product === fl.product) &&
      (!fl.src || (fl.src.startsWith('imp:') ? r.imp === Number(fl.src.slice(4)) : srcOf(r) === fl.src)));
    const recs = filtered.slice().sort((a, b) => b.date.localeCompare(a.date) || b.id - a.id).slice(0, 100);
    const rows = recs.map(r => { const b = SRC_BADGE[srcOf(r)];
      return `<tr><td>${r.date}</td><td>${esc(r.product)}</td><td class="text-end">${num(r.quantity)}</td>
      <td class="text-end d-none d-sm-table-cell">${num(r.price)}</td><td class="text-end d-none d-sm-table-cell">${num(r.quantity * r.price)}</td>
      <td><span class="badge text-bg-${b[0]}">${b[1]}</span></td>
      <td class="text-end"><button class="btn btn-sm btn-link text-danger p-0" data-del="${r.id}" title="Hapus"><i class="bi bi-trash"></i></button></td></tr>`; }).join('')
      || '<tr><td colspan="7" class="text-center text-muted">Tidak ada data untuk filter ini.</td></tr>';
    const impOpts = (DB.imports || []).slice().reverse().map(im =>
      `<option value="imp:${im.id}" ${fl.src === 'imp:' + im.id ? 'selected' : ''}>CSV: ${esc(im.file)} (${esc(im.time)})</option>`).join('');
    const srcOpts = [['', 'Semua sumber'], ['csv', 'Semua dari CSV'], ['manual', 'Input manual'], ['asli', 'Data asli (UCI)'], ['contoh', 'Data simulasi']]
      .map(([v, l]) => `<option value="${v}" ${fl.src === v ? 'selected' : ''}>${l}</option>`).join('') + impOpts;

    render(`<h4 class="mb-3 page-title">Input Data Penjualan Sebelumnya</h4>${datalist()}
      <div class="row g-3">
        <div class="col-lg-6"><div class="card h-100"><div class="card-header"><i class="bi bi-pencil"></i> Input Manual</div><div class="card-body">
          <form id="fSale"><div class="row g-2">
            <div class="col-sm-6"><label class="form-label">Tanggal</label><input type="date" name="date" class="form-control" value="${today}" required></div>
            <div class="col-sm-6"><label class="form-label">Produk</label><input name="product" class="form-control" list="productList" placeholder="mis. Beras 5kg" required></div>
            <div class="col-sm-6"><label class="form-label">Jumlah Terjual (unit)</label><input type="number" name="quantity" class="form-control" min="0" step="any" required></div>
            <div class="col-sm-6"><label class="form-label">Harga Satuan (Rp)</label><input type="number" name="price" class="form-control" min="0" step="any" placeholder="opsional"></div>
          </div>
          <div class="form-check mt-3"><input class="form-check-input" type="checkbox" name="reduce" id="reduce" checked>
            <label class="form-check-label small" for="reduce">Kurangi stok produk ini secara otomatis</label></div>
          <button class="btn btn-primary mt-3"><i class="bi bi-save"></i> Simpan</button></form></div></div></div>
        <div class="col-lg-6"><div class="card h-100"><div class="card-header"><i class="bi bi-file-earmark-spreadsheet"></i> Upload CSV</div><div class="card-body">
          <form id="fCsv"><input type="file" name="file" accept=".csv,.txt" class="form-control mb-2" required>
            <input name="default_product" class="form-control mb-2" placeholder="Nama produk (jika CSV tidak punya kolom produk)">
            <button class="btn btn-primary"><i class="bi bi-upload"></i> Import</button></form>
          <p class="small text-muted mt-3 mb-1">Format kolom (pemisah <code>,</code> atau <code>;</code>):</p>
          <pre class="small bg-light p-2 rounded mb-2">tanggal,produk,jumlah,harga
2026-01-01,Beras 5kg,42,68000
2026-01-02,Beras 5kg,38,68000</pre>
          <a class="small" href="contoh_format.csv" download><i class="bi bi-download"></i> Unduh contoh CSV</a><hr>
          <div class="d-flex flex-wrap gap-2"><button class="btn btn-outline-primary btn-sm" id="btnReal"><i class="bi bi-database-check"></i> Muat Data Asli + Model Terlatih</button>
          <button class="btn btn-outline-secondary btn-sm" id="btnSample"><i class="bi bi-stars"></i> Muat Data Simulasi</button></div>
        </div></div></div>
      </div>
      ${importHistory()}
      <div class="card mt-4"><div class="card-header"><i class="bi bi-boxes"></i> Stok Saat Ini</div><div class="card-body">
        <form id="fStock" class="row g-2 align-items-end mb-3">
          <div class="col-md-4"><label class="form-label small">Produk</label><input name="product" class="form-control" list="productList" required></div>
          <div class="col-md-2"><label class="form-label small">Stok saat ini</label><input type="number" name="current_stock" class="form-control" min="0" step="any" required></div>
          <div class="col-md-2"><label class="form-label small">Stok minimum</label><input type="number" name="min_stock" class="form-control" min="0" step="any" value="0"></div>
          <div class="col-md-2"><label class="form-label small">Lead time (hari)</label><input type="number" name="lead_time" class="form-control" min="0" value="3"></div>
          <div class="col-md-2"><button class="btn btn-success w-100"><i class="bi bi-check2"></i> Simpan</button></div>
        </form>
        ${stocks ? `<div class="table-responsive"><table class="table table-sm table-nowrap mb-0"><thead><tr><th>Produk</th><th class="text-end">Stok</th>
          <th class="text-end">Minimum</th><th class="text-end">Lead time</th><th class="d-none d-sm-table-cell">Diperbarui</th></tr></thead>
          <tbody>${stocks}</tbody></table></div>` : ''}
      </div></div>
      <div class="card mt-4" id="salesCard"><div class="card-header d-flex flex-wrap justify-content-between align-items-center gap-2">
        <span><i class="bi bi-table"></i> Data Penjualan</span>
        ${DB.sales.length ? '<button class="btn btn-sm btn-outline-danger" id="btnClear">Hapus Semua</button>' : ''}</div>
        <div class="card-body pb-0"><div class="row g-2">
          <div class="col-sm-6"><select id="flSrc" class="form-select form-select-sm">${srcOpts}</select></div>
          <div class="col-sm-6"><select id="flProd" class="form-select form-select-sm"><option value="">Semua produk</option>${options(products(), fl.product)}</select></div>
        </div>
        <div class="small text-muted mt-2">Ditemukan <b>${num(filtered.length)}</b> dari ${num(DB.sales.length)} baris${filtered.length > 100 ? ' (tampil 100 tanggal terbaru)' : ''}.</div></div>
        <div class="card-body scroll-table"><table class="table table-sm table-hover table-nowrap mb-0">
          <thead class="sticky-top bg-white"><tr><th>Tanggal</th><th>Produk</th><th class="text-end">Jumlah</th>
          <th class="text-end d-none d-sm-table-cell">Harga</th><th class="text-end d-none d-sm-table-cell">Total</th><th>Sumber</th><th></th></tr></thead>
          <tbody>${rows}</tbody></table></div></div>`);

    $('#flSrc').onchange = e => { inputFilter.src = e.target.value; route(); $('#salesCard').scrollIntoView(); };
    $('#flProd').onchange = e => { inputFilter.product = e.target.value; route(); $('#salesCard').scrollIntoView(); };
    document.querySelectorAll('[data-showimp]').forEach(b => b.onclick = () => {
      inputFilter = { product: '', src: 'imp:' + b.dataset.showimp }; route(); $('#salesCard').scrollIntoView();
    });
    document.querySelectorAll('[data-undoimp]').forEach(b => b.onclick = () => {
      const id = Number(b.dataset.undoimp), im = DB.imports.find(x => x.id === id);
      if (!confirm(`Hapus semua data dari file "${im.file}" (${im.ok} baris)?`)) return;
      DB.sales = DB.sales.filter(s => s.imp !== id); im.ok = 0; im.products = {}; im.undone = true;
      modelCache.clear(); save(); inputFilter = { product: '', src: '' };
      flash(`Import "${im.file}" dibatalkan, datanya sudah dihapus.`, 'info'); route();
    });
    document.querySelectorAll('[data-tren]').forEach(a => a.onclick = () => {
      trenForm = { product: a.dataset.tren, period: 'harian', start: '', end: '' };
    });

    $('#fSale').onsubmit = e => {
      e.preventDefault();
      const f = new FormData(e.target);
      const product = String(f.get('product')).trim(), qty = Number(f.get('quantity')), price = Number(f.get('price') || 0);
      if (!product || !(qty >= 0) || !(price >= 0)) { flash('Data tidak valid.', 'danger'); return route(); }
      DB.sales.push({ id: DB.nextId++, date: f.get('date'), product, quantity: qty, price, src: 'manual' });
      if (f.get('reduce') && DB.stock[product]) {
        DB.stock[product].current_stock = Math.max(0, DB.stock[product].current_stock - qty);
        DB.stock[product].updated_at = nowStr();
      }
      save(); checkAlerts();
      flash(`Penjualan ${product} (${num(qty)} unit, ${f.get('date')}) berhasil disimpan.`);
      route();
    };
    $('#fCsv').onsubmit = e => {
      e.preventDefault();
      const f = new FormData(e.target), file = f.get('file');
      if (!file || !file.name) return;
      const reader = new FileReader();
      reader.onload = () => { importCsv(String(reader.result), String(f.get('default_product') || '').trim(), file.name); route(); const h = document.getElementById('impHistory'); if (h) h.scrollIntoView({ behavior: 'smooth' }); };
      reader.readAsText(file);
    };
    $('#fStock').onsubmit = e => {
      e.preventDefault();
      const f = new FormData(e.target), product = String(f.get('product')).trim();
      const cur = Number(f.get('current_stock')), mn = Number(f.get('min_stock') || 0), lt = parseInt(f.get('lead_time') || 3, 10);
      if (!product || !(cur >= 0) || !(mn >= 0) || !(lt >= 0)) { flash('Data stok tidak valid.', 'danger'); return route(); }
      DB.stock[product] = { current_stock: cur, min_stock: mn, lead_time: lt, updated_at: nowStr() };
      save(); checkAlerts();
      flash(`Stok ${product} diperbarui menjadi ${num(cur)} unit.`);
      route();
    };
    $('#btnSample').onclick = () => {
      if (!confirm('Semua data akan diganti dengan data simulasi. Lanjutkan?')) return;
      seedSample(); checkAlerts(); flash('Data simulasi dimuat: 3 produk, 1 tahun.'); route();
    };
    const br = $('#btnReal');
    if (br) br.onclick = () => {
      if (!confirm('Semua data akan diganti dengan data penjualan asli (UCI Online Retail). Lanjutkan?')) return;
      if (seedReal()) { checkAlerts(); flash('Data asli dimuat: 4 produk, Des 2009 – Des 2011 (2 tahun). Model terlatih siap dipakai.'); }
      else flash('Data asli gagal dimuat. Periksa koneksi internet.', 'danger');
      route();
    };
    const clr = $('#btnClear');
    if (clr) clr.onclick = () => {
      if (!confirm('Hapus SEMUA data penjualan?')) return;
      DB.sales = []; DB.imports = []; inputFilter = { product: '', src: '' }; modelCache.clear(); save(); flash('Semua data penjualan dihapus.', 'info'); route();
    };
    document.querySelectorAll('[data-del]').forEach(b => b.onclick = () => {
      DB.sales = DB.sales.filter(s => s.id !== Number(b.dataset.del)); save(); flash('Data penjualan dihapus.', 'info'); route();
    });
  }

  function parseDate(s) {
    s = String(s).trim();
    let m = s.match(/^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})/);
    if (m) return `${m[1]}-${pad(m[2])}-${pad(m[3])}`;
    m = s.match(/^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})/);   // DD/MM/YYYY
    if (m) return `${m[3]}-${pad(m[2])}-${pad(m[1])}`;
    return null;
  }
  function importCsv(text, defaultProduct, fileName) {
    const lines = text.replace(/^﻿/, '').split(/\r?\n/).filter(l => l.trim());
    if (lines.length < 2) { flash('CSV kosong.', 'warning'); return; }
    const sep = (lines[0].split(';').length > lines[0].split(',').length) ? ';' : ',';
    const head = lines[0].split(sep).map(h => h.trim().toLowerCase().replace(/^"|"$/g, ''));
    const find = names => head.findIndex(h => names.includes(h));
    const ci = {
      date: find(['tanggal', 'date', 'tgl']), product: find(['produk', 'product', 'nama_produk', 'barang', 'item']),
      qty: find(['jumlah', 'quantity', 'qty', 'terjual', 'penjualan']), price: find(['harga', 'price', 'harga_satuan']),
    };
    if (ci.date < 0 || ci.qty < 0) { flash("CSV wajib punya kolom 'tanggal' dan 'jumlah' (opsional: 'produk', 'harga').", 'danger'); return; }
    DB.imports = DB.imports || [];
    const impId = DB.imports.reduce((m, x) => Math.max(m, x.id), 0) + 1;
    const im = { id: impId, file: fileName || 'file.csv', time: nowStr(), ok: 0, bad: 0, badLines: [], products: {}, from: null, to: null };
    lines.slice(1).forEach((line, i) => {
      const c = line.split(sep).map(x => x.trim().replace(/^"|"$/g, ''));
      const date = parseDate(c[ci.date]), qty = Number(c[ci.qty]);
      const product = ci.product >= 0 ? c[ci.product] : (defaultProduct || 'Produk Utama');
      const price = ci.price >= 0 ? Number(c[ci.price]) || 0 : 0;
      if (!date || !(qty >= 0) || !product || isNaN(toDay(date))) { im.bad++; if (im.badLines.length < 5) im.badLines.push(i + 2); return; }
      DB.sales.push({ id: DB.nextId++, date, product, quantity: qty, price, src: 'csv', imp: impId });
      im.ok++;
      im.products[product] = (im.products[product] || 0) + 1;
      if (!im.from || date < im.from) im.from = date;
      if (!im.to || date > im.to) im.to = date;
    });
    DB.imports.push(im);
    modelCache.clear();
    save(); checkAlerts();
    inputFilter = { product: '', src: im.ok ? 'imp:' + impId : '' };
    flash(`File "${im.file}": ${im.ok} baris berhasil diimpor` +
      (im.bad ? `, ${im.bad} baris dilewati karena formatnya salah (baris ke-${im.badLines.join(', ')}${im.bad > 5 ? ', …' : ''}).` : '.') +
      (im.ok ? ' Lihat ringkasannya di "Riwayat Import CSV" di bawah.' : ''), im.ok ? 'success' : 'warning');
  }

  // ---------------------------------------------------------------- prediksi
  let predForm = null;
  function pagePrediksi(params) {
    const prods = products();
    const lastAll = DB.sales.length ? Math.max(...DB.sales.map(s => toDay(s.date))) : todayDay() - 1;
    const nextOpen = ML.dateParts(lastAll + 1).dow === 5 ? lastAll + 2 : lastAll + 1;   // lewati Sabtu (toko data asli tutup)
    if (!predForm) predForm = { product: prods[0] || '', target: toStr(String(DB.dataset).startsWith('uci') ? nextOpen : lastAll + 1), coverage: 7, service: '1.65', stock: '' };
    if (params.get('product')) { predForm.product = params.get('product'); predForm.stock = ''; }
    if (predForm.stock === '' && DB.stock[predForm.product]) predForm.stock = DB.stock[predForm.product].current_stock;
    const svc = [['1.28', '90%'], ['1.65', '95%'], ['2.33', '99%']];

    render(`<h4 class="mb-3 page-title">Prediksi Penjualan &amp; Rekomendasi Stok</h4>
      <div class="card mb-4"><div class="card-body">
        <form id="fPred" class="row g-2 align-items-end">
          <div class="col-md-3"><label class="form-label small">Produk</label><select name="product" class="form-select" required>${options(prods, predForm.product)}</select></div>
          <div class="col-md-2"><label class="form-label small">Tanggal yang diprediksi</label><input type="date" name="tdate" class="form-control" value="${predForm.target}" required></div>
          <div class="col-md-2"><label class="form-label small">Stok untuk berapa hari</label><input type="number" name="coverage" class="form-control" min="1" max="90" value="${predForm.coverage}"></div>
          <div class="col-md-2"><label class="form-label small">Stok saat ini</label><input type="number" name="stock" class="form-control" min="0" step="any" value="${predForm.stock}" placeholder="opsional"></div>
          <div class="col-md-2"><label class="form-label small">Tingkat layanan</label><select name="service" class="form-select">
            ${svc.map(([z, l]) => `<option value="${z}" ${predForm.service === z ? 'selected' : ''}>${l}</option>`).join('')}</select></div>
          <div class="col-md-1"><button class="btn btn-primary w-100" ${prods.length ? '' : 'disabled'}><i class="bi bi-magic"></i><span class="d-md-none"> Prediksi Sekarang</span></button></div>
        </form>
        ${prods.length ? '' : '<p class="text-muted small mt-2 mb-0">Belum ada data. <a href="#input">Input data dulu</a>.</p>'}
      </div></div><div id="predResult"></div>`);

    const form = $('#fPred');
    form.product.onchange = () => { const s = DB.stock[form.product.value]; form.stock.value = s ? s.current_stock : ''; };
    form.onsubmit = e => {
      e.preventDefault();
      predForm = { product: form.product.value, target: form.tdate.value, coverage: form.coverage.value || 7,
        service: form.service.value, stock: form.stock.value };
      $('#predResult').innerHTML = '<div class="text-center py-4"><div class="spinner-border text-primary"></div><p class="small text-muted mt-2">Melatih model Machine Learning…</p></div>';
      setTimeout(runPrediction, 30);
    };
    if (params.get('run') === '1' && prods.length) form.requestSubmit();
  }

  function runPrediction() {
    charts.forEach(c => c.destroy()); charts = [];
    const f = predForm, box = $('#predResult');
    const series = ML.dailySeries(salesOf(f.product));
    const target = toDay(f.target);
    const coverage = Math.min(Math.max(parseInt(f.coverage, 10) || 7, 1), 90);
    const z = Number(f.service) || 1.65;
    const cur = f.stock === '' || f.stock === null ? null : Number(f.stock);
    const warn = m => { box.innerHTML = `<div class="alert alert-warning">${esc(m)}</div>`; };
    if (isNaN(target)) return warn('Tanggal tidak valid.');
    if (series.values.length < ML.MIN_DAYS) return warn(`Data ${f.product} kurang. Minimal ${ML.MIN_DAYS} hari data penjualan.`);
    const last = series.start + series.values.length - 1;
    if (target > last + 365) return warn('Tanggal prediksi maksimal 1 tahun setelah data terakhir.');

    const mdl = getModel(f.product, series);
    const { model, metrics: m } = mdl;
    const r = ML.recommend(series, model, m, target, coverage, cur, z);
    const service = { 1.28: '90%', 1.65: '95%', 2.33: '99%' }[z] || `z=${z}`;

    if (r.stockout !== null && r.stockout <= r.end) {
      addAlert(f.product, 'danger', `Stok diprediksi habis: ${f.product}`,
        `Berdasarkan prediksi, stok ${num(cur)} unit akan habis ${dmy(r.stockout)}. Rekomendasi pesan ${num(r.orderQty)} unit sebelum ${dmy(target)}.`,
        `pred|${f.product}|${toStr(target)}|${cur}`);
      save(); notifyAlerts();
    }

    const status = r.stockout !== null
      ? `<div class="alert alert-danger small mt-3 mb-0 py-2"><i class="bi bi-exclamation-octagon"></i> Stok saat ini diperkirakan <b>habis ${tgl(r.stockout)}</b>.</div>`
      : (cur !== null ? '<div class="alert alert-success small mt-3 mb-0 py-2"><i class="bi bi-check-circle"></i> Stok saat ini masih cukup sampai akhir periode.</div>' : '');
    const stockRows = r.projected !== null
      ? `<tr><td>Stok saat ini</td><td class="text-end text-nowrap">${num(cur)} unit</td></tr>
         <tr><td>Prediksi terjual sebelum tanggal target</td><td class="text-end text-nowrap">− ${num(r.preDemand, 1)} unit</td></tr>
         <tr><td>Perkiraan sisa stok pada tanggal target</td><td class="text-end text-nowrap">${num(Math.max(r.projected, 0), 1)} unit</td></tr>`
      : '<tr><td colspan="2" class="small text-muted">Isi "Stok saat ini" agar rekomendasi dikurangi stok yang masih ada.</td></tr>';
    const metric = (l, v) => `<div class="col-6 col-sm-3"><div class="small text-muted">${l}</div><div class="fw-bold fs-5">${v}</div></div>`;

    box.innerHTML = `
      <div class="row g-3 mb-4">
        <div class="col-lg-4"><div class="card h-100 p-3 border border-primary">
          <div class="text-muted small">Rekomendasi pesan / restock</div>
          <div class="rec-big my-2">${num(r.orderQty)} <span class="fs-5">unit</span></div>
          <div class="small">Untuk <b>${esc(f.product)}</b> agar stok cukup <b>${coverage} hari</b><br>mulai ${tgl(target)} s/d ${tgl(r.end)}</div>
          ${status}</div></div>
        <div class="col-lg-8"><div class="card h-100"><div class="card-header">Rincian Perhitungan</div><div class="card-body">
          <table class="table table-sm mb-0">
            <tr><td>Prediksi penjualan pada ${tgl(target)}</td><td class="text-end fw-bold text-nowrap">${num(r.predOnTarget, 1)} unit</td></tr>
            <tr><td>Total prediksi permintaan ${coverage} hari</td><td class="text-end text-nowrap">${num(r.demand, 1)} unit</td></tr>
            ${mdl.pretrained && model.grosirRate ? `
            <tr class="small text-muted"><td class="ps-3">• Eceran (prediksi model ML)</td><td class="text-end text-nowrap">${num(r.demand - model.grosirRate * coverage, 1)} unit</td></tr>
            <tr class="small text-muted"><td class="ps-3">• Grosir (cadangan: ${esc((mdl.info.grosir && mdl.info.grosir.method) || 'rata-rata 12 minggu').toLowerCase()})</td><td class="text-end text-nowrap">${num(model.grosirRate * coverage, 1)} unit</td></tr>` : ''}
            <tr><td>Safety stock (layanan ${service})</td><td class="text-end text-nowrap">+ ${num(r.safety, 1)} unit</td></tr>
            <tr class="table-light"><td><b>Level stok yang disarankan</b></td><td class="text-end fw-bold text-nowrap">${num(r.recommendedLevel)} unit</td></tr>
            ${stockRows}</table></div></div></div>
      </div>
      <div class="card mb-4"><div class="card-header">Histori &amp; Hasil Prediksi — ${esc(f.product)}</div>
        <div class="card-body"><div class="chart-box"><canvas id="cPred"></canvas></div></div></div>
      <div class="row g-3">
        <div class="col-lg-5"><div class="card h-100"><div class="card-header">Prediksi Harian Periode Rekomendasi</div>
          <div class="card-body scroll-table"><table class="table table-sm mb-0">
            <thead><tr><th>Tanggal</th><th class="text-end">Prediksi (unit)</th></tr></thead>
            <tbody>${r.window.map(w => `<tr><td>${tgl(w.d)}</td><td class="text-end">${num(w.v, 1)}</td></tr>`).join('')}</tbody>
            <tfoot><tr class="fw-bold"><td>Total</td><td class="text-end">${num(r.demand, 1)}</td></tr></tfoot></table></div></div></div>
        <div class="col-lg-7"><div class="card h-100"><div class="card-header d-flex flex-wrap justify-content-between gap-1">
          Evaluasi Model Machine Learning
          ${mdl.pretrained
            ? `<span class="badge text-bg-success"><i class="bi bi-patch-check"></i> Model terlatih (${esc(TRAINED.meta.trained_at.slice(0, 10))})</span>`
            : '<span class="badge text-bg-secondary"><i class="bi bi-cpu"></i> Dilatih langsung di browser</span>'}</div><div class="card-body">
          <div class="row text-center g-2 mb-3">
            ${metric(m.total ? 'Eceran: akurasi harian' : 'Akurasi harian', m.accuracy !== null ? num(m.accuracy, 1) + '%' : '-')}${metric('MAE', num(m.mae, 2))}
            ${metric('RMSE', num(m.rmse, 2))}${metric('R²', m.r2 !== null ? num(m.r2, 3) : '-')}</div>
          ${mdl.pretrained && m.weekly ? `<div class="row text-center g-2 mb-3">
            ${metric(m.total ? 'Eceran: akurasi 7 hari' : 'Akurasi total 7 hari', num(m.weekly.accuracy, 1) + '%')}
            ${metric('Baseline 7 hari', num(m.weeklyBaseline.accuracy, 1) + '%')}
            ${m.total ? metric('Total + grosir: 7 hari', num(m.total.acc_7d, 1) + '%') : metric('MAE baseline', num(m.baseline.mae, 2))}
            ${metric('Error harian vs baseline', (m.improvement >= 0 ? '−' : '+') + num(Math.abs(m.improvement), 1) + '%')}</div>
            ${mdl.info.model_name ? `<div class="small mb-2"><span class="text-muted">Model terpilih otomatis (dari ${Object.keys(m.candidates_val).length} kandidat):</span>
              <b>${esc(mdl.info.model_name)}</b></div>` : ''}` : ''}
          <div class="chart-box sm"><canvas id="cEval"></canvas></div>
          <p class="small text-muted mt-2 mb-0">${mdl.pretrained
            ? (m.total
              ? `Dilatih dengan <b>data penjualan asli</b> (${esc(TRAINED.meta.dataset)}, produk asli: <i>${esc(mdl.info.original_name)}</i>) di <code>train.py</code>.
                 Permintaan dipisah: <b>eceran</b> (pesanan ≤ ${mdl.info.grosir.retail_max} unit, ${num(mdl.info.grosir.retail_share, 0)}% volume) diprediksi model ML;
                 <b>grosir</b> yang datang mendadak dihitung sebagai cadangan stok. Model dipilih otomatis dari LR+RF, AutoETS, Chronos-Bolt (Amazon) dan ensemble-nya
                 lewat backtest di periode validasi, lalu diuji di periode uji terpisah (${m.testDays} hari terakhir). Grafik = eceran pada periode uji.
                 Baseline = rata-rata hari yang sama 4 minggu sebelumnya.`
              : `Dilatih dengan <b>data penjualan asli</b> (${esc(TRAINED.meta.dataset)}, produk asli: <i>${esc(mdl.info.original_name)}</i>) memakai scikit-learn di <code>train.py</code>.
               Linear Regression (tren) + Random Forest 100 pohon, min_samples_leaf = ${mdl.info.min_samples_leaf} (hasil tuning).
               Latih ${m.trainDays} hari, uji ${m.testDays} hari terakhir. Baseline = rata-rata hari yang sama 4 minggu sebelumnya.`)
            : `Model: Linear Regression (tren) + Random Forest 100 pohon (pola musiman), dilatih dari data di browser ini. Latih ${m.trainDays} hari,
               uji ${m.testDays} hari terakhir.`} Tren: ${m.slope >= 0 ? '+' : ''}${num(m.slope, 3)} unit/hari. Akurasi = 1 − MAE / rata-rata penjualan aktual.</p>
        </div></div></div>
      </div>`;

    const startHist = Math.min(last - 59, target - 14);
    const fc = new Map(r.forecast.map(x => [x.d, x.v]));
    const labels = [], actual = [], pred = [], win = [];
    for (let d = Math.max(startHist, series.start); d <= r.end; d++) {
      labels.push(toStr(d));
      actual.push(d <= last ? series.values[d - series.start] : null);
      const p = fc.has(d) ? Math.round(fc.get(d) * 100) / 100 : null;
      pred.push(p !== null && d > last ? p : null);
      win.push(p !== null && d >= target ? p : null);
    }
    chart('cPred', {
      type: 'line',
      data: { labels, datasets: [
        { label: 'Penjualan aktual', data: actual, borderColor: '#64748b', pointRadius: 0, borderWidth: 2, tension: .25 },
        { label: 'Prediksi ML', data: pred, borderColor: '#2563eb', borderDash: [6, 4], pointRadius: 0, borderWidth: 2, tension: .25 },
        { label: 'Periode rekomendasi stok', data: win, borderColor: '#f59e0b', backgroundColor: 'rgba(245,158,11,.2)', fill: true, pointRadius: 3, borderWidth: 2, tension: .25 },
      ] },
      options: { maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
        scales: { x: { ticks: xTicks(12) }, y: { beginAtZero: true } } },
    });
    chart('cEval', {
      type: 'line',
      data: { labels: m.testDates, datasets: [
        { label: m.total ? 'Aktual eceran (data uji)' : 'Aktual (data uji)', data: m.testActual, borderColor: '#64748b', pointRadius: 0, borderWidth: 2 },
        { label: 'Prediksi model', data: m.testPred, borderColor: '#2563eb', pointRadius: 0, borderWidth: 2 },
      ] },
      options: { maintainAspectRatio: false, interaction: { mode: 'index', intersect: false }, scales: { x: { ticks: xTicks(6) } } },
    });
  }

  // -------------------------------------------------------------------- tren
  let trenForm = { product: '', period: 'harian', start: '', end: '' };
  function pageTren() {
    const f = trenForm, prods = products();
    let sales = salesOf(f.product);
    if (f.start) sales = sales.filter(s => s.date >= f.start);
    if (f.end) sales = sales.filter(s => s.date <= f.end);
    const periods = ['harian', 'mingguan', 'bulanan'];
    let html = `<h4 class="mb-3 page-title">Riwayat Tren Penjualan</h4>
      <div class="card mb-4"><div class="card-body"><form id="fTren" class="row g-2 align-items-end">
        <div class="col-md-3"><label class="form-label small">Produk</label><select name="product" class="form-select">
          <option value="">Semua produk</option>${options(prods, f.product)}</select></div>
        <div class="col-md-2"><label class="form-label small">Periode</label><select name="period" class="form-select">
          ${periods.map(p => `<option value="${p}" ${p === f.period ? 'selected' : ''}>${p[0].toUpperCase() + p.slice(1)}</option>`).join('')}</select></div>
        <div class="col-md-2"><label class="form-label small">Dari</label><input type="date" name="start" value="${f.start}" class="form-control"></div>
        <div class="col-md-2"><label class="form-label small">Sampai</label><input type="date" name="end" value="${f.end}" class="form-control"></div>
        <div class="col-md-3 d-flex gap-2 btn-row"><button class="btn btn-primary flex-fill"><i class="bi bi-funnel"></i> Tampilkan</button>
          <button type="button" id="btnReset" class="btn btn-outline-secondary">Reset</button></div>
      </form></div></div>`;

    const bind = () => {
      const form = $('#fTren');
      form.onsubmit = e => { e.preventDefault(); trenForm = { product: form.product.value, period: form.period.value, start: form.start.value, end: form.end.value }; route(); };
      $('#btnReset').onclick = () => { trenForm = { product: '', period: 'harian', start: '', end: '' }; route(); };
    };
    if (!sales.length) { render(html + '<div class="card p-4 text-center text-muted">Tidak ada data untuk filter ini.</div>'); return bind(); }

    const series = ML.dailySeries(sales), v = series.values, n = v.length;
    // agregasi
    const groups = new Map();
    v.forEach((q, i) => {
      const d = series.start + i, s = toStr(d);
      let key = s;
      if (f.period === 'mingguan') key = toStr(d - ML.dateParts(d).dow);   // awal minggu (Senin)
      else if (f.period === 'bulanan') key = s.slice(0, 7);
      groups.set(key, (groups.get(key) || 0) + q);
    });
    const labels = [...groups.keys()], vals = [...groups.values()];
    const maWin = { harian: 7, mingguan: 4, bulanan: 3 }[f.period];
    const ma = vals.map((_, i) => { const w = vals.slice(Math.max(0, i - maWin + 1), i + 1); return Math.round(w.reduce((a, b) => a + b, 0) / w.length * 100) / 100; });

    const dowSum = Array(7).fill(0), dowCnt = Array(7).fill(0);
    v.forEach((q, i) => { const w = ML.dateParts(series.start + i).dow; dowSum[w] += q; dowCnt[w]++; });
    const dow = dowSum.map((s, i) => dowCnt[i] ? Math.round(s / dowCnt[i] * 100) / 100 : 0);
    const best = ML.HARI[dow.indexOf(Math.max(...dow))];
    const total = v.reduce((a, b) => a + b, 0);
    const sum = a => a.reduce((x, y) => x + y, 0);
    const last30 = sum(v.slice(-30)), prev30 = sum(v.slice(-60, -30));
    const growth = n >= 60 && prev30 > 0 ? (last30 - prev30) / prev30 * 100 : null;
    const peakI = v.indexOf(Math.max(...v));

    const rank = new Map();
    for (const s of sales) {
      const r = rank.get(s.product) || { qty: 0, rev: 0 };
      r.qty += s.quantity; r.rev += s.quantity * s.price; rank.set(s.product, r);
    }
    const rankRows = [...rank.entries()].sort((a, b) => b[1].qty - a[1].qty).map(([p, r], i) =>
      `<tr><td>${i + 1}</td><td>${esc(p)}</td><td class="text-end">${num(r.qty)}</td><td class="text-end">${num(r.rev)}</td></tr>`).join('');
    const histRows = labels.map((l, i) => `<tr><td>${l}</td><td class="text-end">${num(vals[i])}</td><td class="text-end">${num(ma[i], 1)}</td></tr>`).reverse().join('');
    const cap = f.period[0].toUpperCase() + f.period.slice(1);
    const gHtml = growth !== null
      ? `<span class="${growth >= 0 ? 'text-success' : 'text-danger'}"><i class="bi ${growth >= 0 ? 'bi-arrow-up-right' : 'bi-arrow-down-right'}"></i> ${num(growth, 1)}%</span>` : '-';

    render(html + `
      <div class="row g-3 mb-4">
        ${stat('Total Terjual', num(total), '', `${dmy(series.start)} – ${dmy(series.start + n - 1)}`)}
        ${stat('Rata-rata / Hari', num(total / n, 1), '', `Hari terlaris: ${best}`)}
        ${stat('Pertumbuhan 30 Hari', gHtml, '', 'vs 30 hari sebelumnya')}
        ${stat('Penjualan Tertinggi', num(v[peakI]), '', tgl(series.start + peakI))}
      </div>
      <div class="card mb-4"><div class="card-header">Tren Penjualan ${cap} — ${esc(f.product || 'Semua produk')}</div>
        <div class="card-body"><div class="chart-box"><canvas id="cTrend"></canvas></div></div></div>
      <div class="row g-3">
        <div class="col-lg-6"><div class="card h-100"><div class="card-header">Rata-rata Penjualan per Hari</div>
          <div class="card-body"><div class="chart-box sm"><canvas id="cDow"></canvas></div></div></div></div>
        <div class="col-lg-6"><div class="card h-100"><div class="card-header">Ranking Produk</div><div class="card-body table-responsive">
          <table class="table table-sm table-nowrap mb-0"><thead><tr><th>#</th><th>Produk</th><th class="text-end">Unit Terjual</th><th class="text-end">Omzet (Rp)</th></tr></thead>
          <tbody>${rankRows}</tbody></table></div></div></div>
      </div>
      <div class="card mt-4"><div class="card-header">Tabel Riwayat (${f.period})</div><div class="card-body scroll-table">
        <table class="table table-sm table-hover table-nowrap mb-0"><thead class="sticky-top bg-white"><tr><th>Periode</th>
        <th class="text-end">Terjual</th><th class="text-end">Rata-rata bergerak (${maWin})</th></tr></thead><tbody>${histRows}</tbody></table></div></div>`);
    bind();

    chart('cTrend', {
      data: { labels, datasets: [
        { type: 'bar', label: 'Unit terjual', data: vals, backgroundColor: 'rgba(37,99,235,.35)', borderRadius: 3 },
        { type: 'line', label: `Rata-rata bergerak (${maWin})`, data: ma, borderColor: '#f59e0b', pointRadius: 0, borderWidth: 2.5, tension: .3 },
      ] },
      options: { maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
        scales: { x: { ticks: xTicks(14) }, y: { beginAtZero: true } } },
    });
    chart('cDow', {
      type: 'bar',
      data: { labels: ML.HARI, datasets: [{ label: 'Rata-rata unit', data: dow, backgroundColor: '#2563eb', borderRadius: 4 }] },
      options: { maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true } } },
    });
  }

  // ------------------------------------------------------------------ alerts
  function pageAlerts() {
    const label = { danger: 'Kritis', warning: 'Peringatan', info: 'Info' };
    const list = DB.alerts.slice().reverse().map(a => `
      <div class="card alert-item ${a.level} ${a.is_read ? 'read' : ''} mb-2">
        <div class="card-body py-2 d-flex flex-column flex-sm-row justify-content-between align-items-sm-start gap-1 gap-sm-3">
          <div><div class="fw-semibold"><span class="badge text-bg-${a.level} me-1">${label[a.level]}</span>${esc(a.title)}</div>
            <div class="small text-muted">${esc(a.message)}</div></div>
          <div class="text-sm-end small text-nowrap d-flex d-sm-block gap-3"><div class="text-muted">${esc(a.created_at)}</div>
            ${a.is_read ? '' : `<button class="btn btn-link btn-sm p-0" data-read="${a.id}">Tandai dibaca</button>`}</div>
        </div></div>`).join('') || '<div class="card p-4 text-center text-muted">Belum ada alert.</div>';

    render(`<div class="d-flex flex-wrap justify-content-between align-items-center mb-3 gap-2">
        <h4 class="mb-0 page-title">Alert &amp; Notifikasi</h4>
        <div class="d-flex gap-2 btn-row">
          <button class="btn btn-primary btn-sm" id="btnCheck"><i class="bi bi-arrow-repeat"></i> Cek Sekarang</button>
          <button class="btn btn-outline-secondary btn-sm" id="btnReadAll"><i class="bi bi-check2-all"></i> Tandai Semua Dibaca</button>
          <button class="btn btn-outline-danger btn-sm" id="btnClearA"><i class="bi bi-trash"></i></button></div></div>
      <div class="alert alert-light small"><i class="bi bi-robot"></i> Sistem mengecek otomatis saat website dibuka, setiap ada data/stok baru,
        dan setiap 30 menit: (1) stok diprediksi habis dalam <i>lead time + 7 hari</i> (pakai model ML), (2) stok di bawah batas minimum,
        (3) lonjakan / penurunan penjualan yang tidak wajar. Klik <b>Aktifkan Notif</b> di atas agar muncul notifikasi browser.</div>
      ${list}`);

    $('#btnCheck').onclick = () => { const n = checkAlerts(); flash(n ? `Pengecekan selesai: ${n} alert baru.` : 'Pengecekan selesai: tidak ada alert baru.', n ? 'success' : 'info'); route(); };
    $('#btnReadAll').onclick = () => { DB.alerts.forEach(a => a.is_read = true); save(); updateBadge(); route(); };
    $('#btnClearA').onclick = () => { if (confirm('Hapus semua alert?')) { DB.alerts = []; save(); updateBadge(); route(); } };
    document.querySelectorAll('[data-read]').forEach(b => b.onclick = () => {
      const a = DB.alerts.find(x => x.id === Number(b.dataset.read)); if (a) a.is_read = true; save(); updateBadge(); route();
    });
  }

  // ------------------------------------------------------------------ router
  const routes = { dashboard: pageDashboard, input: pageInput, prediksi: pagePrediksi, tren: pageTren, alerts: pageAlerts };
  function route() {
    const [name0, q] = (location.hash.slice(1) || 'dashboard').split('?');
    const name = routes[name0] ? name0 : 'dashboard';
    charts.forEach(c => c.destroy()); charts = [];
    document.querySelectorAll('.nav-link[data-page]').forEach(a => a.classList.toggle('active', a.dataset.page === name));
    const nav = document.getElementById('nav');
    if (nav.classList.contains('show')) bootstrap.Collapse.getOrCreateInstance(nav).hide();
    try { routes[name](new URLSearchParams(q || '')); }
    catch (e) { console.error(e); $('#app').innerHTML = `<div class="alert alert-danger">Terjadi kesalahan: ${esc(e.message)}</div>`; }
    updateBadge();
  }
  window.addEventListener('hashchange', () => { route(); window.scrollTo(0, 0); });

  load();
  refreshNotifBtn();
  loadAssets().then(() => {
    // Pengunjung baru / data bawaan yang belum diubah -> pakai data asli + model terlatih.
    if (DB.dataset !== 'uci3' && isUntouchedDefault()) { if (!seedReal() && !DB.sales.length) seedSample(); }
    route();
    setTimeout(() => { checkAlerts(); if (location.hash.startsWith('#alerts') || !location.hash || location.hash === '#dashboard') route(); }, 50);
  });
  setInterval(checkAlerts, 30 * 60 * 1000);
})();
