"""
shap_analisis.py - penjelasan model: menjelaskan prediksi model XGBoost hari ke-1 dengan SHAP.

Cara pakai (setelah latih_model.py):
    python shap_analisis.py hasil_model

Memakai model XGBoost hari ke-1 (asal 25 Jun 2024, meramal 26 Jun) yang disimpan latih_model.py dan
fitur baris ujinya. SHAP memberi tahu SETIAP fitur menambah / mengurangi prediksi sebanyak berapa
(satuan sale_amount yang sudah dinormalisasi penyedia data).
Output (folder hasil_shap):
    shap_bar.png, shap_summary.png, shap_contoh.png, shap_mean_abs.csv, shap_contoh.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from konfig import KATEGORI  # noqa: E402

N_SAMPEL = 5000


def main(folder_model):
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hasil_shap")
    os.makedirs(folder, exist_ok=True)
    kolom = json.load(open(os.path.join(folder_model, "fitur_h1.json")))
    model = XGBRegressor(); model.load_model(os.path.join(folder_model, "xgb_h1.json"))
    uji = pd.read_parquet(os.path.join(folder_model, "fitur_uji_h1.parquet"))
    uji = uji.sample(min(N_SAMPEL, len(uji)), random_state=42).reset_index(drop=True)
    sv = shap.TreeExplainer(model)(uji[kolom])
    mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=kolom).sort_values(ascending=False)
    mean_abs.round(4).to_csv(os.path.join(folder, "shap_mean_abs.csv"), header=["rata_rata_abs_shap"])

    plt.figure()
    shap.plots.bar(sv, max_display=15, show=False)
    plt.title("Rata-rata pengaruh fitur (|SHAP|), model hari ke-1")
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
    i = int(np.argmax(np.where(uji["activity_flag"] == 1, pred, -1)))
    plt.figure()
    shap.plots.waterfall(sv[i], max_display=10, show=False)
    plt.title(f"Kenapa prediksi toko {uji.loc[i, 'store_id']} produk {uji.loc[i, 'product_id']} "
              f"tgl {uji.loc[i, 'dt']} = {pred[i]:.2f}?")
    plt.tight_layout(); plt.savefig(os.path.join(folder, "shap_contoh.png"), dpi=130, bbox_inches="tight"); plt.close("all")
    pd.DataFrame({"fitur": kolom, "nilai": uji.loc[i, kolom].astype(str).values, "kontribusi": sv.values[i].round(4)}) \
        .sort_values("kontribusi", key=np.abs, ascending=False).to_csv(os.path.join(folder, "shap_contoh.csv"), index=False)

    print("10 fitur paling berpengaruh (rata-rata |SHAP|):")
    print(mean_abs.head(10).round(4).to_string())
    print(f"\nContoh lokal: toko {uji.loc[i, 'store_id']} produk {uji.loc[i, 'product_id']} {uji.loc[i, 'dt']}, "
          f"nilai dasar {float(sv.base_values[i]):.3f}, prediksi {pred[i]:.3f}, aktual {uji.loc[i, 'sale_amount']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "hasil_model"))
