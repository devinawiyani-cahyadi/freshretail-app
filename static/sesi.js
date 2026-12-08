// Siklus sesi: detak tiap 20 detik selama halaman terbuka; saat halaman ditutup, minta server menjadwalkan penghapusan data sesi.
(function () {
  setInterval(function () {
    fetch('/sesi/detak', { method: 'POST', headers: { 'X-CSRF-Token': window.CSRF_TOKEN } }).catch(function () {});
  }, 20000);
  window.addEventListener('pagehide', function () {
    var fd = new FormData();
    fd.append('csrf_token', window.CSRF_TOKEN);
    navigator.sendBeacon('/sesi/akhiri', fd);
  });
})();
