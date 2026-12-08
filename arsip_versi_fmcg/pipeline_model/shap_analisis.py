"""
shap_analisis.py - penjelasan model: menjelaskan prediksi CatBoost dengan SHAP.

Cara pakai:
    pip install shap
    python shap_analisis.py hasil/fitur_sku_harian.csv

SHAP memberi tahu SETIAP fitur menambah / mengurangi prediksi sebanyak berapa unit.
Output (folder hasil_shap):
    shap_bar.png          -> fitur paling berpengaruh secara rata-rata (global)
    shap_summary.png      -> arah pengaruh tiap fitur (merah = nilai fitur tinggi)
    shap_contoh.png       -> penjelasan 1 prediksi (lokal), dari rata-rata dasar ke hasil akhir
    shap_mean_abs.csv     -> angka rata-rata |SHAP| per fitur
    shap_contoh.csv       -> rincian kontribusi untuk contoh prediksi
"""
import os
import sys

import numpy as np
import pandas as pd
import shap
from catboost import CatBoostRegressor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from konfig import KATEGORI, MULAI_UJI, pilih_fitur  # noqa: E402


def main(path):
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hasil_shap")
    os.makedirs(folder, exist_ok=True)
    df = pd.read_csv(path, parse_dates=["date"])
    kolom = pilih_fitur(df)
    latih, uji = df[df["date"] < MULAI_UJI], df[df["date"] >= MULAI_UJI].reset_index(drop=True)
    model = CatBoostRegressor(iterations=500, learning_rate=0.05, depth=6, random_seed=42, verbose=0)
    model.fit(latih[kolom], latih["units_sold"], cat_features=[kolom.index(k) for k in KATEGORI])

    explainer = shap.TreeExplainer(model)
    sv = explainer(uji[kolom])
    mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=kolom).sort_values(ascending=False)
    mean_abs.round(3).to_csv(os.path.join(folder, "shap_mean_abs.csv"), header=["rata_rata_abs_shap_unit"])

    plt.figure()
    shap.plots.bar(sv, max_display=15, show=False)
    plt.title("Rata-rata pengaruh fitur (|SHAP|, unit terjual)")
    plt.tight_layout(); plt.savefig(os.path.join(folder, "shap_bar.png"), dpi=130, bbox_inches="tight"); plt.close("all")

    num = [i for i, k in enumerate(kolom) if k not in KATEGORI]
    sv_num = shap.Explanation(sv.values[:, num], sv.base_values, data=uji[[kolom[i] for i in num]].to_numpy(float),
                              feature_names=[kolom[i] for i in num])
    plt.figure()
    shap.plots.beeswarm(sv_num, max_display=15, show=False)
    plt.title("Arah pengaruh fitur (merah = nilai fitur tinggi)")
    plt.tight_layout(); plt.savefig(os.path.join(folder, "shap_summary.png"), dpi=130, bbox_inches="tight"); plt.close("all")

    # contoh lokal: hari promo dengan prediksi tertinggi
    pred = model.predict(uji[kolom])
    i = int(np.argmax(np.where(uji["ada_promo"] == 1, pred, -1)))
    data_kode = uji[kolom].copy()
    for k in KATEGORI:
        data_kode[k] = data_kode[k].astype("category").cat.codes
    sv_semua = shap.Explanation(sv.values, sv.base_values, data=data_kode.to_numpy(float), feature_names=kolom)
    plt.figure()
    shap.plots.waterfall(sv_semua[i], max_display=10, show=False)
    plt.title(f"Kenapa prediksi {uji.loc[i, 'sku']} tgl {uji.loc[i, 'date'].date()} = {pred[i]:.0f} unit?")
    plt.tight_layout(); plt.savefig(os.path.join(folder, "shap_contoh.png"), dpi=130, bbox_inches="tight"); plt.close("all")
    pd.DataFrame({"fitur": kolom, "nilai": uji.loc[i, kolom].astype(str).values, "kontribusi_unit": sv.values[i].round(2)}) \
        .sort_values("kontribusi_unit", key=np.abs, ascending=False).to_csv(os.path.join(folder, "shap_contoh.csv"), index=False)

    print("10 fitur paling berpengaruh (rata-rata |SHAP| dalam unit):")
    print(mean_abs.head(10).round(2).to_string())
    print(f"\nContoh lokal: {uji.loc[i, 'sku']} {uji.loc[i, 'date'].date()}, nilai dasar {float(sv.base_values[i]):.1f}, "
          f"prediksi {pred[i]:.1f}, aktual {uji.loc[i, 'units_sold']:.0f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Cara pakai: python shap_analisis.py hasil/fitur_sku_harian.csv")
    main(sys.argv[1])
