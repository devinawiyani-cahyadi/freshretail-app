"""Ubah FreshRetailNet-50K (train.parquet) jadi CSV untuk upload ke aplikasi StokPintar.

Format keluaran: tanggal,produk,jumlah   (kolom harga opsional di app, dan FreshRetailNet memang tidak punya harga)
Satu "produk" di app = satu seri toko-produk, contoh: T12-P345 (sama dengan satuan evaluasi di paper Wang dkk.).

Contoh:
  python frn_ke_csv_app.py train.parquet --jumlah 500
  python frn_ke_csv_app.py data_contoh/frn_contoh.parquet --jumlah 2000 --keluar csv_frn
  python frn_ke_csv_app.py train.parquet --jumlah 50000 --satu-file     (SEMUA seri jadi 1 CSV, ~115 MB)

Batas upload app 5 MB, jadi file dipecah otomatis (maks ~4,5 MB per file) dan dipecah per seri,
sehingga satu seri tidak pernah terbelah. Upload semua file satu per satu ke menu Input Data
(setiap upload menambah data ke sesi yang sama).

Catatan: sale_amount di data ini sudah dinormalisasi dan hari stockout (stock_hour6_22_cnt > 0) nilainya
tersensor (lebih rendah dari permintaan asli). Hari itu DIPERTAHANKAN, karena app mengisi tanggal yang
hilang dengan 0 sehingga membuangnya akan membuat nol palsu. Pakai --tandai-stockout kalau mau file
terpisah berisi daftar hari stockout sebagai bahan analisis sendiri.
"""
import argparse, os, sys
import numpy as np
import pandas as pd

MAKS_BYTE = 4_500_000   # di bawah batas 5 MB milik app

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--jumlah", type=int, default=500, help="jumlah seri toko-produk yang diambil (acak)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keluar", default="csv_untuk_app")
    ap.add_argument("--satu-file", action="store_true",
                    help="jangan dipecah, semua jadi 1 CSV (bisa >5 MB; naikkan MAX_CONTENT_LENGTH di app.py)")
    ap.add_argument("--tandai-stockout", action="store_true", help="simpan juga stockout_hari.csv")
    a = ap.parse_args()

    kol = ["store_id", "product_id", "dt", "sale_amount", "stock_hour6_22_cnt"]
    df = pd.read_parquet(a.parquet, columns=kol)
    df["produk"] = "T" + df.store_id.astype(str) + "-P" + df.product_id.astype(str)

    # hanya seri dengan riwayat lengkap
    n_hari = df.dt.nunique()
    lengkap = df.groupby("produk").size()
    lengkap = lengkap[lengkap == n_hari].index.to_numpy()
    rng = np.random.default_rng(a.seed)
    pilih = rng.choice(lengkap, size=min(a.jumlah, len(lengkap)), replace=False)
    df = df[df.produk.isin(pilih)].sort_values(["produk", "dt"])

    out = pd.DataFrame({"tanggal": df.dt.astype(str), "produk": df.produk,
                        "jumlah": df.sale_amount.round(4)})
    os.makedirs(a.keluar, exist_ok=True)

    # pecah per seri, tiap file < MAKS_BYTE
    file_ke, buf, ukuran = 1, [], 0
    def tulis():
        nonlocal file_ke, buf, ukuran
        if buf:
            p = os.path.join(a.keluar, f"frn_bagian{file_ke:02d}.csv")
            pd.concat(buf).to_csv(p, index=False)
            print(f"{p}: {os.path.getsize(p)/1e6:.2f} MB, {sum(len(b) for b in buf):,} baris, {len(buf)} seri")
            file_ke += 1; buf = []; ukuran = 0
    for _, g in out.groupby("produk", sort=False):
        kira = len(g) * 26          # perkiraan byte per baris
        if not a.satu_file and ukuran + kira > MAKS_BYTE:
            tulis()
        buf.append(g); ukuran += kira
    tulis()

    if a.tandai_stockout:
        s = df[df.stock_hour6_22_cnt > 0][["dt", "produk"]].rename(columns={"dt": "tanggal"})
        s.to_csv(os.path.join(a.keluar, "stockout_hari.csv"), index=False)
        print(f"stockout_hari.csv: {len(s):,} baris ({len(s)/len(df):.1%} dari hari)")

    print(f"\nSeri: {len(pilih)} | hari: {n_hari} | periode {df.dt.min()} s/d {df.dt.max()}")

if __name__ == "__main__":
    main()
