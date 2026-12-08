"""m5_eval.py - Menghitung WRMSSE resmi M5 (12 level agregasi, bobot resmi weights_evaluation.csv)."""
import numpy as np
import pandas as pd
from scipy import sparse

LEVELS = {
    "Level1": [], "Level2": ["state_id"], "Level3": ["store_id"], "Level4": ["cat_id"], "Level5": ["dept_id"],
    "Level6": ["state_id", "cat_id"], "Level7": ["state_id", "dept_id"], "Level8": ["store_id", "cat_id"],
    "Level9": ["store_id", "dept_id"], "Level10": ["item_id"], "Level11": ["state_id", "item_id"],
    "Level12": ["item_id", "store_id"],
}


class Evaluator:
    def __init__(self, folder):
        tr = pd.read_csv(f"{folder}/sales_train_evaluation.csv")
        te = pd.read_csv(f"{folder}/sales_test_evaluation.csv")
        assert (tr["item_id"].values == te["item_id"].values).all() and (tr["store_id"].values == te["store_id"].values).all()
        self.ids = tr[["item_id", "dept_id", "cat_id", "store_id", "state_id"]].copy()
        self.train = tr.filter(like="d_").values.astype(np.float64)
        self.test = te.filter(like="d_").values.astype(np.float64)
        w = pd.read_csv(f"{folder}/weights_evaluation.csv")
        self.blocks = []
        for lv, cols in LEVELS.items():
            if cols:
                key = self.ids[cols].astype(str).agg("|".join, axis=1)
            else:
                key = pd.Series(["Total"] * len(self.ids))
            codes, uniq = pd.factorize(key)
            M = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(uniq), len(codes)))
            ww = w[w["Level_id"] == lv].copy()
            if lv == "Level1":
                ww["k"] = "Total"
            elif len(cols) == 1:
                ww["k"] = ww["Agg_Level_1"]
            else:
                ww["k"] = ww["Agg_Level_1"] + "|" + ww["Agg_Level_2"]
            wt = pd.Series(ww["weight"].values, index=ww["k"]).reindex(uniq).values
            assert not np.isnan(wt).any(), lv
            hist = M @ self.train
            scale = np.empty(hist.shape[0])
            for i, h in enumerate(hist):
                nz = np.argmax(h != 0)
                d = np.diff(h[nz:])
                scale[i] = np.mean(d ** 2)
            self.blocks.append((lv, M, wt, scale, M @ self.test))

    def score(self, pred):
        """pred: array (30490, 28) urut sama dengan sales_train_evaluation.csv"""
        out = {}
        for lv, M, wt, scale, act in self.blocks:
            p = M @ pred
            rmsse = np.sqrt(np.mean((act - p) ** 2, axis=1) / scale)
            out[lv] = float(np.sum(wt * rmsse))
        out["Avg"] = float(np.mean(list(out.values())))
        return out
