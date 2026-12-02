#!/usr/bin/env python3
"""Check the exported ONNX gives the same test accuracy (run on PC or the Jetson).
  python eval_onnx.py --onnx runs/cnn/model.onnx --npz wm811k_64.npz
"""
import argparse, numpy as np, onnxruntime as ort
ap = argparse.ArgumentParser(); ap.add_argument("--onnx", required=True); ap.add_argument("--npz", required=True); a = ap.parse_args()
d = np.load(a.npz); s = d["split"] == "test"
X = np.stack([(d["X"][s] == k) for k in (0, 1, 2)], 1).astype(np.float32); y = d["y"][s]
sess = ort.InferenceSession(a.onnx, providers=ort.get_available_providers())
p = np.concatenate([sess.run(None, {"wafer": X[i:i+512]})[0].argmax(1) for i in range(0, len(X), 512)])
print(f"ONNX test acc {(p == y).mean():.4f} on {len(y)} wafers")
