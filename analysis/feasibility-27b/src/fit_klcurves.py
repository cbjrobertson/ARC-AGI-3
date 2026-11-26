"""Exploratory (post hoc): learning curves of in-context prediction.
Per-token restricted KL is averaged in 40 log-spaced bins over t in [100, 20000), then over the 8 sequences.
Fit KL(t) = a * (t/1000)^(-b) + c to the mean curve; 95% intervals from 2,000 bootstrap resamples of sequences.
t_sustained_2hmm: first bin centre after which the mean curve stays below the 2-symbol-memory baseline.
Usage: python fit_klcurves.py <tag> [<tag> ...]  -> results/klcurve_fits.json
"""
import json, os, sys
import numpy as np
from scipy.optimize import curve_fit
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
E = np.unique(np.geomspace(100, 20000, 41).astype(int)); C = np.sqrt(E[:-1] * E[1:])
f = lambda t, a, b, c: a * (t / 1000.0) ** (-b) + c
rng = np.random.default_rng(0)

def binned(v):
    return np.array([v[..., a:b].mean(-1) for a, b in zip(E[:-1], E[1:])]).T

def fit(y):
    try:
        p, _ = curve_fit(f, C, y, p0=(max(y[0] - y[-1], 1e-4), 0.5, min(max(y[-1], 1e-6), 0.99)),
                         bounds=([0, 0, 0], [10, 5, 1]), maxfev=20000)
        return p
    except RuntimeError:
        return np.full(3, np.nan)

def sustained(y, base):
    below = y < base
    for i in range(len(y)):
        if below[i:].all():
            return float(C[i])
    return float("nan")

res = {}
for tag in sys.argv[1:]:
    p = os.path.join(R, tag, "kl_per_token.npz")
    if not os.path.exists(p):
        continue
    z = np.load(p); res[tag] = {}
    for proc in ("Wing", "Arch"):
        Y = binned(z[f"{proc}_kl_restr"].astype(np.float64)); K2 = binned(z[f"{proc}_khmm_k2"].astype(np.float64))
        y, k2 = Y.mean(0), K2.mean(0)
        a, b, c = fit(y)
        boot = []
        for _ in range(2000):
            i = rng.integers(0, len(Y), len(Y))
            boot.append(list(fit(Y[i].mean(0))) + [sustained(Y[i].mean(0), K2[i].mean(0))])
        boot = np.array(boot)
        ci = lambda j: [float(np.nanpercentile(boot[:, j], 2.5)), float(np.nanpercentile(boot[:, j], 97.5))]
        res[tag][proc] = {"a": float(a), "b": float(b), "c": float(c), "t_sustained_2hmm": sustained(y, k2),
                          "ci95": {"a": ci(0), "b": ci(1), "c": ci(2), "t_sustained_2hmm": ci(3)},
                          "binned_mean": y.tolist(), "binned_2hmm": k2.tolist(),
                          "binned_per_seq": Y.tolist()}
json.dump({"bin_centres": C.tolist(), "models": res}, open(os.path.join(R, "klcurve_fits.json"), "w"), indent=1)
for tag, d in res.items():
    for proc, r in d.items():
        print(f"{tag:11s} {proc:4s} a {r['a']:.4f}  b {r['b']:.3f} [{r['ci95']['b'][0]:.3f},{r['ci95']['b'][1]:.3f}]  "
              f"c {r['c']:.4f} [{r['ci95']['c'][0]:.4f},{r['ci95']['c'][1]:.4f}]  "
              f"t<2HMM {r['t_sustained_2hmm']:.0f} [{r['ci95']['t_sustained_2hmm'][0]:.0f},{r['ci95']['t_sustained_2hmm'][1]:.0f}]")
