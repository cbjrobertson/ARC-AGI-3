"""Exploratory (after Shuhul's analytic check): split held-out Wing probe accuracy into two belief directions.
  prediction direction u1: centred P(next = F | state), the only direction that moves next-symbol probabilities;
  emission-null direction u0: (1, 0, -1)/sqrt(2), state 0 vs state 2 (identical emission rows).
Uses results/<tag>/Wing_belief_preds.npz (held-out predictions, every 5th position of t in [15000, 20000)).
Usage: python wing_directions.py <tag> [<tag> ...]  -> results/wing_directions.json
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..", "results")
sys.path.insert(0, os.path.join(HERE, "..", "..", "cognitive-map-derisk"))
from cmlib.hmm import wing  # noqa: E402
m = wing(alpha=0.98, x=0.4).M[:, 0]
u1 = (m - m.mean()) / np.linalg.norm(m - m.mean())
u0 = np.array([1.0, 0.0, -1.0]) / np.sqrt(2)
r2 = lambda y, p: float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
out = {"u_prediction": u1.tolist(), "u_null": u0.tolist(), "models": {}}
for tag in sys.argv[1:]:
    z = np.load(os.path.join(R, tag, "Wing_belief_preds.npz"))
    folds = sorted(k.split("_")[1] for k in z.files if k.startswith("pred_"))
    rec = {"prediction_dir": [], "null_dir": [], "full": []}
    for f in folds:
        P, T = z["pred_" + f], z["true_" + f]
        rec["prediction_dir"].append(r2(T @ u1, P @ u1)); rec["null_dir"].append(r2(T @ u0, P @ u0))
        rec["full"].append(float(1 - ((T - P) ** 2).sum() / ((T - T.mean(0)) ** 2).sum()))
    T = np.vstack([z["true_" + f] for f in folds])
    rec["null_variance_share"] = float(np.var(T @ u0) / (np.var(T @ u0) + np.var(T @ u1)))
    out["models"][tag] = rec
    print(f"{tag:11s} full {np.mean(rec['full']):.4f}  prediction {np.mean(rec['prediction_dir']):.4f}  "
          f"null {np.mean(rec['null_dir']):.4f} [{min(rec['null_dir']):.3f},{max(rec['null_dir']):.3f}]")
json.dump(out, open(os.path.join(R, "wing_directions.json"), "w"), indent=1)
