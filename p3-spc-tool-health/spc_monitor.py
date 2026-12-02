#!/usr/bin/env python3
"""SPC tool-health monitor for a power/clock signal stream (treat the Jetson as a "tool").

Reads the CSV your jpower sampler writes (t_mono_s, <RAIL>_mV, <RAIL>_mA, <RAIL>_mW, clocks...),
or a CSV with any numeric column. Phase I: set control limits from a known-good baseline run.
Phase II: run Shewhart (Western Electric rules 1-4), EWMA and CUSUM on a new run and report
when each one first alarms, plus false alarms on a fault-free run.

  # 1) baseline + limits from a healthy run (e.g. TensorRT engine at a fixed fps)
  python spc_monitor.py fit   --csv healthy.csv --col VDD_IN_mW --win 1.0 --limits limits.json
  # 2) score a run with a fault injected at a known time (see README for fault ideas)
  python spc_monitor.py score --csv fault.csv --col VDD_IN_mW --win 1.0 --limits limits.json --fault_t 60
  # 3) score a second healthy run to measure the false-alarm rate
  python spc_monitor.py score --csv healthy2.csv --col VDD_IN_mW --win 1.0 --limits limits.json

Signals are averaged into --win second subgroups first (raw 10 ms samples are too noisy and autocorrelated).
"""
import argparse, csv, json
import numpy as np


def read(path, col):
    with open(path) as f:
        r = csv.DictReader(f)
        rows = [(float(d["t_mono_s"]) if "t_mono_s" in d else i, float(d[col])) for i, d in enumerate(r) if d.get(col) not in (None, "")]
    t, x = np.array(rows).T
    return t - t[0], x


def subgroup(t, x, win):
    b = np.floor(t / win).astype(int)
    idx = np.unique(b)
    return idx * win, np.array([x[b == i].mean() for i in idx])


def fit(a):
    t, x = read(a.csv, a.col); tg, g = subgroup(t, x, a.win)
    if a.tmax is not None: g = g[tg < a.tmax]       # fit on the pre-fault part of a run only
    g = g[int(a.warmup / a.win):]
    mu = float(g.mean())
    # moving-range sigma (default) assumes independent subgroups; --sigma std uses the overall std, which
    # includes slow wander in the baseline (needed for the Jetson power rail, which is autocorrelated)
    sigma = float(g.std(ddof=1)) if a.sigma == "std" else float(np.abs(np.diff(g)).mean() / 1.128)
    lim = {"col": a.col, "win": a.win, "mu": mu, "sigma": sigma, "n": int(len(g)),
           "ucl": mu + 3 * sigma, "lcl": mu - 3 * sigma, "ewma_lambda": a.lam, "cusum_k": 0.5, "cusum_h": 5.0}
    json.dump(lim, open(a.limits, "w"), indent=2); print(json.dumps(lim, indent=2))


def we_rules(z):
    alarms = []
    for i in range(len(z)):
        hit = abs(z[i]) > 3
        for s in (1, -1):
            w3, w5, w8 = s * z[max(0, i-2):i+1], s * z[max(0, i-4):i+1], s * z[max(0, i-7):i+1]
            hit |= len(w3) == 3 and (w3 > 2).sum() >= 2
            hit |= len(w5) == 5 and (w5 > 1).sum() >= 4
            hit |= len(w8) == 8 and bool((w8 > 0).all())
        alarms.append(bool(hit))
    return np.array(alarms)


def ewma(z, lam):
    e, out = 0.0, []
    L = 3 * np.sqrt(lam / (2 - lam))
    for v in z:
        e = lam * v + (1 - lam) * e; out.append(abs(e) > L)
    return np.array(out)


def cusum(z, k, h):
    hi = lo = 0.0; out = []
    for v in z:
        hi = max(0.0, hi + v - k); lo = max(0.0, lo - v - k); out.append(hi > h or lo > h)
    return np.array(out)


def score(a):
    lim = json.load(open(a.limits))
    t, x = read(a.csv, lim["col"]); tg, g = subgroup(t, x, lim["win"])
    tg, g = tg[tg >= a.warmup], g[tg >= a.warmup]      # skip the start-up ramp, as fit() does
    z =(g - lim["mu"]) / lim["sigma"]
    res = {"col": lim["col"], "subgroups": int(len(z))}
    for name, al in (("shewhart_we", we_rules(z)), ("ewma", ewma(z, lim["ewma_lambda"])),
                     ("cusum", cusum(z, lim["cusum_k"], lim["cusum_h"]))):
        if a.fault_t is None:
            res[name] = {"false_alarms": int(al.sum()), "false_alarm_rate": round(float(al.mean()), 4)}
        else:
            end = tg + lim["win"]                      # an alarm is only known once its subgroup closes
            pre = al[end <= a.fault_t]; first = np.where(al & (end > a.fault_t))[0]
            res[name] = {"false_alarms_before_fault": int(pre.sum()), "subgroups_before_fault": int(len(pre)),
                         "detection_delay_s": (round(float(end[first[0]] - a.fault_t), 2) if len(first) else None)}
    print(json.dumps(res, indent=2))
    if a.plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 2.8)); ax.plot(tg, g, lw=0.9, c="0.3")
        for v in (lim["ucl"], lim["lcl"]): ax.axhline(v, ls="--", c="k", lw=0.8)
        ax.axhline(lim["mu"], c="k", lw=0.5)
        if a.fault_t is not None: ax.axvline(a.fault_t, c="r", lw=1, label="fault injected"); ax.legend()
        ax.set_xlabel("time (s)"); ax.set_ylabel(lim["col"]); fig.tight_layout(); fig.savefig(a.plot, dpi=120)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit"); f.add_argument("--csv", required=True); f.add_argument("--col", required=True)
    f.add_argument("--win", type=float, default=1.0); f.add_argument("--warmup", type=float, default=10.0)
    f.add_argument("--lam", type=float, default=0.2); f.add_argument("--sigma", choices=["mr", "std"], default="mr"); f.add_argument("--tmax", type=float); f.add_argument("--limits", default="limits.json")
    s = sp.add_parser("score"); s.add_argument("--csv", required=True); s.add_argument("--col")
    s.add_argument("--win", type=float); s.add_argument("--limits", default="limits.json")
    s.add_argument("--fault_t", type=float); s.add_argument("--plot"); s.add_argument("--warmup", type=float, default=10.0)
    a = ap.parse_args(); fit(a) if a.cmd == "fit" else score(a)


if __name__ == "__main__":
    main()
