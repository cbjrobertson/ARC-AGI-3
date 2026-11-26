"""Exploratory: map formation (dR2_NTP) and KL over context, Arch, all models; plus their relation."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
M = [("qwen35_08b", "Qwen3.5-0.8B", "#257de0"), ("qwen35_4b", "Qwen3.5-4B", "#f47230"),
     ("qwen35_9b", "Qwen3.5-9B", "#00b894"), ("qwen38_27b", "Qwen3.8-27B", "#f2a600"),
     ("qwen35_27b", "Qwen3.5-27B", "#ee7fac")]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
xs_all, ys_all = [], []
for tag, lab, col in M:
    d = json.load(open(f"{R}/{tag}/map_trajectory.json"))["processes"]["Arch"][1:]  # drop [100,300): too short for Arch
    x = [np.sqrt(w["window"][0] * w["window"][1]) for w in d]
    dn = [w["delta_ntp"] for w in d]; kl = [w["kl_restr"] for w in d]
    ax[0].plot(x, dn, color=col, lw=2, marker="o", ms=4, label=lab)
    ax[1].plot(x, kl, color=col, lw=2, marker="o", ms=4)
    ax[2].plot(dn, kl, color=col, lw=1, marker="o", ms=5)
    xs_all += dn; ys_all += list(np.log(kl))
for a in ax[:2]:
    a.set_xscale("log"); a.set_xlabel("token position (window centre)"); a.grid(axis="y", color="#e5e5e5", lw=0.6)
ax[0].axhline(0, color="#999999", lw=0.8)
ax[0].set_title("a. Map: belief decoded beyond NTP", fontsize=9)
ax[0].set_ylabel("ΔR²_NTP (higher = more map)")
ax[1].set_yscale("log"); ax[1].set_title("b. Prediction: KL to ideal predictor", fontsize=9)
ax[1].set_ylabel("KL, nats (log scale; lower = better)")
ax[2].set_yscale("log"); ax[2].set_xlabel("ΔR²_NTP (from a)"); ax[2].set_ylabel("KL, nats (from b)")
r = np.corrcoef(xs_all, ys_all)[0, 1]
ax[2].set_title(f"c. Map vs prediction (dot = model × window); r = {r:.2f}", fontsize=9)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=5)
fig.suptitle("Arch process, by context window", fontsize=10)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{R}/figures/map_vs_kl_over_context.png", dpi=200)
print("r =", round(r, 3), "n =", len(xs_all))
