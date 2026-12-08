"""
jalankan_semua.py - Menjalankan seluruh pipeline model sekaligus, lalu menyalin hasilnya ke aplikasi web.

Cara pakai (dari folder pipeline_model):
    python jalankan_semua.py ../data_contoh/frn_contoh.parquet           # data contoh 2.000 seri (±10 menit)
    python jalankan_semua.py train.parquet eval.parquet                  # data lengkap 50.000 seri (±2,5 jam, 4 core)
    python jalankan_semua.py train.parquet eval.parquet --tanpa-catboost # data lengkap, lebih cepat

Urutan: bersihkan data -> cek fitur -> latih & bandingkan model (minggu validasi lalu minggu uji)
        -> akurasi per level keputusan stok -> SHAP -> simulasi pesanan stok
Hasil akhir disalin ke folder ../hasil_model yang dibaca halaman "Model ML" di aplikasi.
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TUJUAN = os.path.join(HERE, "..", "hasil_model")
SALIN = {
    "hasil_model": ["perbandingan_model.csv", "cek_overfitting.csv", "prediksi_contoh.csv", "ensemble.json", "akurasi_agregat.csv",
                    "feature_importance_xgboost.csv", "forecast_vs_actual.png", "feature_importance.png"],
    "hasil_shap": ["shap_bar.png", "shap_summary.png", "shap_contoh.png", "shap_mean_abs.csv", "shap_contoh.csv"],
    "hasil_stok": ["ringkasan_kebijakan_stok.csv", "simulasi_per_sku.csv", "simulasi_stok_contoh.png",
                   "sensitivitas_biaya.csv"],
}


def jalankan(*args):
    print("\n>>> python " + " ".join(args))
    subprocess.run([sys.executable, *args], cwd=HERE, check=True)


def main(args):
    opsi = [a for a in args if a.startswith("--")]
    files = [os.path.abspath(a) for a in args if not a.startswith("--")]
    panel = os.path.join("hasil", "panel_bersih.parquet")
    jalankan("bersihkan_data.py", *files)
    jalankan("buat_fitur.py", panel)
    jalankan("latih_model.py", panel, *opsi)
    jalankan("akurasi_agregat.py", "hasil_model")
    jalankan("shap_analisis.py", "hasil_model")
    jalankan("optimasi_stok.py", os.path.join("hasil_model", "prediksi_harian_h1.csv"))
    os.makedirs(TUJUAN, exist_ok=True)
    for folder, files in SALIN.items():
        for f in files:
            shutil.copy2(os.path.join(HERE, folder, f), os.path.join(TUJUAN, f))
    print(f"\nSELESAI. Hasil disalin ke {os.path.abspath(TUJUAN)}. Jalankan aplikasi lalu buka menu 'Model ML'.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Cara pakai: python jalankan_semua.py train.parquet eval.parquet  (atau ../data_contoh/frn_contoh.parquet)")
    main(sys.argv[1:])
