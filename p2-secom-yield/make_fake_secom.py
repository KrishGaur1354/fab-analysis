"""Stand-in data with SECOM's shape and file format, for testing the script only."""
import numpy as np, sys
rng = np.random.default_rng(1); n, d = 1567, 591
X = rng.normal(size=(n, d)); y = np.where(rng.random(n) < 0.066, 1, -1)
X[y == 1, :5] += 1.2; X[rng.random((n, d)) < 0.05] = np.nan; X[:, 10:20] = 3.0
out = sys.argv[1]
with open(f"{out}/secom.data", "w") as f:
    for r in X: f.write(" ".join("NaN" if np.isnan(v) else f"{v:.4f}" for v in r) + "\n")
with open(f"{out}/secom_labels.data", "w") as f:
    for i, v in enumerate(y): f.write(f'{v} "{(i % 28) + 1:02d}/07/2008 {i % 24:02d}:00:00"\n')
