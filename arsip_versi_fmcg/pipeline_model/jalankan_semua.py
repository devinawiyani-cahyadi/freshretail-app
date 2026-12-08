"""
jalankan_semua.py - Menjalankan seluruh pipeline model sekaligus, lalu menyalin hasilnya ke aplikasi web.

Cara pakai (dari folder pipeline_model):
    python jalankan_semua.py path/ke/FMCG_2022_2024.csv          # data mentah per transaksi
    python jalankan_semua.py ../data_contoh/fmcg_sku_harian.csv  # data yang sudah per SKU per hari

Urutan: bersihkan data (dilewati kalau CSV sudah per SKU per hari) -> buat fitur
        -> latih & bandingkan model (±3-10 menit) -> SHAP -> simulasi stok
Hasil akhir disalin ke folder ../hasil_model yang dibaca halaman "Model ML" di aplikasi.
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TUJUAN = os.path.join(HERE, "..", "hasil_model")
SALIN = {
    "hasil_model": ["perbandingan_model.csv", "cek_overfitting.csv", "prediksi_walkforward.csv",
                    "feature_importance_xgboost.csv", "forecast_vs_actual.png", "feature_importance.png"],
    "hasil_shap": ["shap_bar.png", "shap_summary.png", "shap_contoh.png", "shap_mean_abs.csv", "shap_contoh.csv"],
    "hasil_stok": ["ringkasan_kebijakan_stok.csv", "simulasi_per_sku.csv", "simulasi_stok_contoh.png",
                   "sensitivitas_biaya.csv"],
}


def jalankan(*args):
    print("\n>>> python " + " ".join(args))
    subprocess.run([sys.executable, *args], cwd=HERE, check=True)


def main(csv):
    csv = os.path.abspath(csv)
    with open(csv, encoding="utf-8-sig") as f:
        header = f.readline()
    if "porsi_promo" in header and "harga_rata" in header:   # sudah per SKU per hari (mis. data_contoh)
        jalankan("buat_fitur.py", csv)
    else:
        jalankan("bersihkan_data.py", csv)
        jalankan("buat_fitur.py", os.path.join("hasil", "fmcg_bersih_sku_harian.csv"))
    jalankan("latih_model.py", os.path.join("hasil", "fitur_sku_harian.csv"))
    jalankan("shap_analisis.py", os.path.join("hasil", "fitur_sku_harian.csv"))
    jalankan("optimasi_stok.py", os.path.join("hasil_model", "prediksi_walkforward.csv"),
             os.path.join("hasil", "fitur_sku_harian.csv"))
    os.makedirs(TUJUAN, exist_ok=True)
    for folder, files in SALIN.items():
        for f in files:
            shutil.copy2(os.path.join(HERE, folder, f), os.path.join(TUJUAN, f))
    print(f"\nSELESAI. Hasil disalin ke {os.path.abspath(TUJUAN)}. Jalankan aplikasi lalu buka menu 'Model ML'.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Cara pakai: python jalankan_semua.py path/ke/FMCG_2022_2024.csv")
    main(sys.argv[1])
