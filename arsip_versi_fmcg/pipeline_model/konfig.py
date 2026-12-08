"""Konfigurasi bersama pipeline: satu sumber untuk konstanta dan kolom yang dilarang masuk model."""
MULAI_UJI = "2024-07-01"  # awal periode uji walk-forward
BLOK = 7                  # panjang blok walk-forward (hari)
JEDA = 7                  # fitur masa lalu minimal berumur 7 hari (= horizon prediksi)
L_RATA = 3                # rata-rata lead time (hari), dipakai untuk jumlah prediksi selama lead time
TARGET = "units_sold"
KATEGORI = ["sku", "brand", "category"]
# Baru diketahui setelah hari berjalan (bocor) atau hanya informasi pendukung -> tidak boleh jadi fitur.
BUKAN_FITUR = ["date", TARGET, "stok_tersedia", "jumlah_stockout", "tanggal_bolong", "jumlah_baris",
               "rata_terjual_per_baris", "barang_dikirim", "rata_lead_time"]


def pilih_fitur(df):
    """Daftar kolom fitur yang aman dipakai model."""
    return [c for c in df.columns if c not in BUKAN_FITUR]
