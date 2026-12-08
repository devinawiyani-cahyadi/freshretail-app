"""Konfigurasi bersama pipeline FreshRetailNet-50K: satu sumber untuk konstanta dan kolom yang dilarang jadi fitur."""
# Setup resmi paper (Wang dkk., 2025) dan kode baseline Dingdong-Inc/frn-50k-baseline:
# data latih 90 hari s/d 2024-06-25, ramal 7 hari sekaligus 2024-06-26 s/d 2024-07-02.
ASAL_UJI = "2024-06-25"        # hari terakhir yang penjualannya diketahui saat meramal minggu uji
ASAL_VALIDASI = "2024-06-18"   # minggu validasi 19-25 Jun: dipakai untuk MEMILIH model/bobot (bukan minggu uji)
HORIZON = 7                    # 7 model: model hari ke-h hanya memakai penjualan berumur >= h hari
TARGET = "sale_amount"
K = ["store_id", "product_id"]   # satu seri = satu produk di satu toko
KATEGORI = ["city_id", "store_id", "management_group_id", "first_category_id",
            "second_category_id", "third_category_id", "product_id"]
# Diketahui di muka (direncanakan / prakiraan), sama seperti TFT/DLinear di paper.
DIKETAHUI = ["discount", "activity_flag", "holiday_flag", "precpt", "avg_temperature",
             "avg_humidity", "avg_wind_level"]
# Baru diketahui setelah hari berjalan -> tidak boleh jadi fitur hari itu (hanya boleh lewat lag >= h).
BUKAN_FITUR = ["dt", TARGET, "stock_hour6_22_cnt", "hours_sale", "hours_stock_status", "jam_stockout_sore"]

# Angka Tabel 3 paper (arXiv:2505.16319 v6), WAPE / WPE overall, low sale, high sale (%).
PAPER = [
    ("Paper: SSA (penjualan mentah)", 31.97, 38.33, 27.40, -10.50),
    ("Paper: DLinear (penjualan mentah)", 31.56, 39.78, 25.68, -4.90),
    ("Paper: TFT (penjualan mentah)", 31.75, 37.04, 27.95, -7.40),
    ("Paper: TFT + TimesNet (de-censoring, terbaik)", 29.02, 37.33, 23.03, 2.60),
    ("Paper: TFT + iTransformer (de-censoring)", 29.26, 37.04, 23.66, 0.60),
]


def pilih_fitur(df):
    """Daftar kolom fitur yang aman dipakai model."""
    return [c for c in df.columns if c not in BUKAN_FITUR]
