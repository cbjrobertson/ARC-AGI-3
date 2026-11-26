"""Exploratory: binned per-token KL curves (mean over 8 sequences, shaded = min-max over sequences)."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
d = json.load(open(f"{R}/klcurve_fits.json")); C = np.array(d["bin_centres"])
M = [("qwen35_08b", "Qwen3.5-0.8B", "#257de0"), ("qwen35_4b", "Qwen3.5-4B", "#f47230"),
     ("qwen35_9b", "Qwen3.5-9B", "#00b894"), ("qwen38_27b", "Qwen3.8-27B", "#f2a600"),
     ("qwen35_27b", "Qwen3.5-27B", "#ee7fac")]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, proc in zip(axes, ("Wing", "Arch")):
    for tag, lab, col in M:
        r = d["models"][tag][proc]; Y = np.array(r["binned_per_seq"])
        ax.fill_between(C, Y.min(0), Y.max(0), color=col, alpha=0.15, lw=0)
        ax.plot(C, r["binned_mean"], color=col, lw=2, label=lab)
    ax.plot(C, d["models"]["qwen35_27b"][proc]["binned_2hmm"], color="#999999", lw=1, ls="--")
    ax.text(C[-1], d["models"]["qwen35_27b"][proc]["binned_2hmm"][-1], "2-symbol memory", color="#666666",
            fontsize=7, ha="right", va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(f"{proc}: KL to ideal predictor over context", fontsize=9)
    ax.set_xlabel("token position"); ax.grid(axis="y", color="#e5e5e5", lw=0.6)
axes[0].set_ylabel("KL per token (nats)")
fig.suptitle("line = mean of 8 sequences; band = range across sequences", fontsize=8, color="#666666")
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{R}/figures/kl_per_token_curves.png", dpi=200)
