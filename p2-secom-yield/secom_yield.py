#!/usr/bin/env python3
"""SECOM yield prediction + SPC (UCI SECOM, 1,567 lots x 591 sensor signals, pass/fail).

Usage:
  python secom_yield.py --data secom.data --labels secom_labels.data --out results/

What it does (all numbers it prints are yours to put on the resume):
  1. Time-ordered split (first 70% of lots train, last 30% test), like a real fab would deploy it.
  2. Cleans sensors: drops >50% missing, constant and near-duplicate signals; median imputes.
  3. Ranks sensors by mutual information on the train split only.
  4. Trains logistic regression, random forest and gradient boosting with class weighting
     for the ~6.6% fail rate; reports ROC-AUC, PR-AUC, fail recall at 10% false-alarm rate.
  5. SPC: Shewhart individuals charts for the top sensors, limits from train PASS lots only,
     Western Electric rules 1-4 on the test lots; reports how many FAIL lots the charts flag.
"""
import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, balanced_accuracy_score


def load(data_path, label_path):
    X = pd.read_csv(data_path, sep=r"\s+", header=None, na_values=["NaN"])
    X.columns = [f"s{i:03d}" for i in range(X.shape[1])]
    lab = pd.read_csv(label_path, sep=r"\s+", header=None, names=["y", "date", "time"])
    ts = pd.to_datetime(lab["date"].astype(str).str.strip('"') + " " + lab["time"].astype(str).str.strip('"'),
                        dayfirst=True, errors="coerce")
    y = (lab["y"].values == 1).astype(int)          # 1 = fail, -1 = pass
    order = np.argsort(ts.values, kind="stable") if ts.notna().all() else np.arange(len(y))
    return X.iloc[order].reset_index(drop=True), y[order]


def clean(Xtr, Xte, miss=0.5, corr=0.98):
    keep = Xtr.columns[Xtr.isna().mean() <= miss]
    Xtr, Xte = Xtr[keep], Xte[keep]
    keep = Xtr.columns[Xtr.std(skipna=True) > 1e-9]
    Xtr, Xte = Xtr[keep], Xte[keep]
    c = Xtr.corr().abs().to_numpy(copy=True)
    np.fill_diagonal(c, 0)
    drop = set()
    for i in range(c.shape[0]):
        if Xtr.columns[i] in drop:
            continue
        for j in np.where(c[i, i + 1:] > corr)[0] + i + 1:
            drop.add(Xtr.columns[j])
    keep = [k for k in Xtr.columns if k not in drop]
    return Xtr[keep], Xte[keep]


def recall_at_fpr(y, p, fpr_max=0.10):
    fpr, tpr, _ = roc_curve(y, p)
    return float(tpr[fpr <= fpr_max].max()) if (fpr <= fpr_max).any() else 0.0


def western_electric(z):
    """z: standardized test values. Returns bool array, True where any WE rule 1-4 fires."""
    n = len(z); flag = np.zeros(n, bool)
    for i in range(n):
        if abs(z[i]) > 3: flag[i] = True                                   # rule 1
        for s in (1, -1):
            w = z[max(0, i - 2):i + 1] * s
            if len(w) == 3 and (w > 2).sum() >= 2: flag[i] = True          # rule 2
            w = z[max(0, i - 4):i + 1] * s
            if len(w) == 5 and (w > 1).sum() >= 4: flag[i] = True          # rule 3
            w = z[max(0, i - 7):i + 1] * s
            if len(w) == 8 and (w > 0).all(): flag[i] = True               # rule 4
    return flag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="results"); ap.add_argument("--topk", type=int, default=40)
    ap.add_argument("--spc_k", type=int, default=10); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    X, y = load(a.data, a.labels)
    n_tr = int(0.7 * len(y))
    Xtr, Xte, ytr, yte = X.iloc[:n_tr], X.iloc[n_tr:], y[:n_tr], y[n_tr:]
    Xtr, Xte = clean(Xtr, Xte)
    imp = SimpleImputer(strategy="median").fit(Xtr)
    Atr, Ate = imp.transform(Xtr), imp.transform(Xte)
    sc = StandardScaler().fit(Atr)
    Atr, Ate = sc.transform(Atr), sc.transform(Ate)
    mi = mutual_info_classif(Atr, ytr, random_state=a.seed)
    top = np.argsort(mi)[::-1][:a.topk]
    names = list(Xtr.columns[top])

    models = {
        "logreg": LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000),
        "random_forest": RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample",
                                                min_samples_leaf=3, random_state=a.seed, n_jobs=-1),
        "grad_boost": HistGradientBoostingClassifier(class_weight="balanced", max_depth=3,
                                                     learning_rate=0.05, random_state=a.seed),
    }
    res = {"n_lots": int(len(y)), "fail_rate": float(y.mean()), "n_train": int(n_tr), "n_test": int(len(yte)),
           "test_fails": int(yte.sum()), "sensors_after_cleaning": int(Xtr.shape[1]), "topk": a.topk, "models": {}}
    for k, m in models.items():
        m.fit(Atr[:, top], ytr)
        p = m.predict_proba(Ate[:, top])[:, 1]
        res["models"][k] = {
            "roc_auc": round(float(roc_auc_score(yte, p)), 3),
            "pr_auc": round(float(average_precision_score(yte, p)), 3),
            "fail_recall_at_10pct_far": round(recall_at_fpr(yte, p, 0.10), 3),
            "balanced_acc_at_0.5": round(float(balanced_accuracy_score(yte, p >= 0.5)), 3),
        }

    # SPC on top sensors: limits from train PASS lots, individuals chart (sigma from moving range)
    spc = {}; any_flag = np.zeros(len(yte), bool)
    raw_tr, raw_te = imp.transform(Xtr), imp.transform(Xte)
    for idx in top[:a.spc_k]:
        base = raw_tr[ytr == 0, idx]
        mu = base.mean(); sigma = np.abs(np.diff(base)).mean() / 1.128
        if sigma <= 0: continue
        z = (raw_te[:, idx] - mu) / sigma
        f = western_electric(z); any_flag |= f
        spc[Xtr.columns[idx]] = {"flagged_lots": int(f.sum()), "flagged_fail_lots": int((f & (yte == 1)).sum())}
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(9, 2.6))
            ax.plot(z, lw=0.8, color="0.3"); ax.scatter(np.where(yte == 1)[0], z[yte == 1], s=12, c="r", label="fail lot")
            for h in (3, -3): ax.axhline(h, ls="--", c="k", lw=0.8)
            ax.set_title(f"Individuals chart, sensor {Xtr.columns[idx]} (test lots, z-score)"); ax.legend(loc="upper right")
            fig.tight_layout(); fig.savefig(os.path.join(a.out, f"spc_{Xtr.columns[idx]}.png"), dpi=120); plt.close(fig)
        except Exception:
            pass
    res["spc"] = {"sensors": spc, "lots_flagged_any": int(any_flag.sum()),
                  "fail_lots_flagged_any": int((any_flag & (yte == 1)).sum()),
                  "pass_lots_flagged_any": int((any_flag & (yte == 0)).sum())}
    res["top_sensors"] = names[:a.spc_k]
    json.dump(res, open(os.path.join(a.out, "report.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
