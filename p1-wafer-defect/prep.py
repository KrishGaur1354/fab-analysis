#!/usr/bin/env python3
"""Turn WM-811K (LSWMD.pkl from Kaggle "qingyi/wm811k-wafer-map") into a 64x64 npz.

  python prep.py --pkl LSWMD.pkl --out wm811k_64.npz [--size 64] [--max_none 20000]

Keeps the ~173k labeled wafers, 9 classes. 'none' (no pattern) dominates (~147k), so by default
it keeps a random 20k of them to keep training fast today; test set keeps the natural mix of
what's left. Split is stratified 70/15/15 with a fixed seed.

If loading fails with a pandas module error: the pickle was made with an old pandas.
Make a venv with `pip install "pandas<2" numpy` and run this script there.
"""
import argparse, sys
import numpy as np
import pandas as pd

CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]


def load_pkl(path):
    try:
        import pandas.core.indexes as idx
        sys.modules.setdefault("pandas.indexes", idx)
        sys.modules.setdefault("pandas.indexes.base", idx.base)
    except Exception:
        pass
    return pd.read_pickle(path)


def label_of(v):
    a = np.asarray(v, dtype=object).ravel()
    return str(a[0]) if a.size else None


def resize_nn(m, s):
    m = np.asarray(m)
    r = (np.arange(s) * m.shape[0] / s).astype(int); c = (np.arange(s) * m.shape[1] / s).astype(int)
    return m[r][:, c].astype(np.uint8)          # 0 = off-wafer, 1 = pass die, 2 = fail die


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--out", default="wm811k_64.npz")
    ap.add_argument("--size", type=int, default=64); ap.add_argument("--max_none", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    df = load_pkl(a.pkl)
    df["label"] = df["failureType"].map(label_of)
    df = df[df["label"].isin(CLASSES)].reset_index(drop=True)
    print("labeled wafers:", len(df)); print(df["label"].value_counts().to_string())
    none_idx = np.where(df["label"] == "none")[0]
    if len(none_idx) > a.max_none:
        drop = rng.choice(none_idx, len(none_idx) - a.max_none, replace=False)
        df = df.drop(index=drop).reset_index(drop=True)
    X = np.stack([resize_nn(m, a.size) for m in df["waferMap"]])
    y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy(np.int64)
    split = np.empty(len(y), dtype="<U5")
    for c in range(len(CLASSES)):
        i = rng.permutation(np.where(y == c)[0]); n = len(i)
        split[i[:int(.7 * n)]] = "train"; split[i[int(.7 * n):int(.85 * n)]] = "val"; split[i[int(.85 * n):]] = "test"
    np.savez_compressed(a.out, X=X, y=y, split=split, classes=np.array(CLASSES))
    for s in ("train", "val", "test"):
        print(s, int((split == s).sum()))


if __name__ == "__main__":
    main()
