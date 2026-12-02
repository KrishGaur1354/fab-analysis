#!/usr/bin/env python3
"""Small CNN for 9-class wafer-map defect patterns, then ONNX export for Jetson TensorRT.

  python train.py --npz wm811k_64.npz --epochs 15 --out runs/cnn
  (GPU strongly recommended: Nano 5 dev partition or any CUDA box; ~10-20 min on one GPU)

Reports on the held-out test split: accuracy, macro-F1, per-class recall, confusion matrix.
Saves best.pt, model.onnx (1x3x64x64, opset 17) and metrics.json.
"""
import argparse, json, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F


def onehot(X):                                  # uint8 map {0,1,2} -> 3 channels
    return np.stack([(X == k) for k in (0, 1, 2)], 1).astype(np.float32)


class Net(nn.Module):
    def __init__(self, n=9):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                                            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(3, 32), blk(32, 64), blk(64, 128), blk(128, 128))
        self.h = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n))
    def forward(self, x): return self.h(self.f(x))


def augment(x):                                 # wafer patterns are rotation/flip invariant
    k = np.random.randint(4); x = torch.rot90(x, k, (2, 3))
    if np.random.rand() < .5: x = torch.flip(x, (3,))
    return x


def evaluate(model, X, y, dev, bs=512):
    model.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            P.append(model(torch.from_numpy(onehot(X[i:i+bs])).to(dev)).argmax(1).cpu().numpy())
    p = np.concatenate(P); n = int(y.max()) + 1
    cm = np.zeros((n, n), int)
    for a, b in zip(y, p): cm[a, b] += 1
    rec = cm.diagonal() / np.maximum(cm.sum(1), 1); prec = cm.diagonal() / np.maximum(cm.sum(0), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return {"acc": float((p == y).mean()), "macro_f1": float(f1.mean()), "recall": rec.round(3).tolist(), "cm": cm.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=256); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="runs/cnn"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    d = np.load(a.npz); classes = [str(c) for c in d["classes"]]
    X, y, s = d["X"], d["y"], d["split"]            # keep uint8; one-hot per batch (full float32 copy ran out of RAM)
    Xtr, ytr, Xva, yva, Xte, yte = X[s == "train"], y[s == "train"], X[s == "val"], y[s == "val"], X[s == "test"], y[s == "test"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Net(len(classes)).to(dev)
    cnt = np.bincount(ytr, minlength=len(classes)); w = torch.tensor((cnt.sum() / cnt) ** 0.5, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * (len(ytr) // a.bs + 1))
    best = -1
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(len(ytr)); t0 = time.time()
        for i in range(0, len(perm), a.bs):
            j = perm[i:i+a.bs]
            xb = augment(torch.from_numpy(onehot(Xtr[j])).to(dev)); yb = torch.from_numpy(ytr[j]).to(dev)
            loss = F.cross_entropy(model(xb), yb, weight=w, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        m = evaluate(model, Xva, yva, dev)
        print(f"epoch {ep+1}: val acc {m['acc']:.4f} macro-F1 {m['macro_f1']:.4f} ({time.time()-t0:.0f}s)")
        if m["macro_f1"] > best:
            best = m["macro_f1"]; torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
    model.load_state_dict(torch.load(os.path.join(a.out, "best.pt"), map_location=dev))
    te = evaluate(model, Xte, yte, dev)
    te["classes"] = classes; te["params"] = sum(p.numel() for p in model.parameters())
    json.dump(te, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    print(f"TEST acc {te['acc']:.4f} macro-F1 {te['macro_f1']:.4f}")
    for c, r in zip(classes, te["recall"]): print(f"  recall {c:10s} {r:.3f}")
    model.eval().cpu()
    torch.onnx.export(model, torch.zeros(1, 3, 64, 64), os.path.join(a.out, "model.onnx"),
                      input_names=["wafer"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"wafer": {0: "batch"}, "logits": {0: "batch"}})
    np.save(os.path.join(a.out, "calib_1k.npy"), onehot(Xtr[np.random.choice(len(Xtr), 1000, replace=False)]))
    print("saved", os.path.join(a.out, "model.onnx"))


if __name__ == "__main__":
    main()
