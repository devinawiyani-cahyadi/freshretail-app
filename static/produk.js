// Pencarian produk untuk data besar: daftar di halaman cuma sebagian kecil, sisanya dicari ke server saat mengetik.
(function () {
  document.querySelectorAll('input[data-cari-produk]').forEach(function (inp) {
    var dl = document.getElementById(inp.getAttribute('list'));
    if (!dl) return;
    var t = null;
    inp.addEventListener('input', function () {
      clearTimeout(t);
      t = setTimeout(function () {
        fetch('/api/produk?q=' + encodeURIComponent(inp.value.trim()))
          .then(function (r) { return r.json(); })
          .then(function (nama) {
            dl.innerHTML = '';
            nama.forEach(function (n) { var o = document.createElement('option'); o.value = n; dl.appendChild(o); });
          }).catch(function () {});
      }, 200);
    });
  });
})();
