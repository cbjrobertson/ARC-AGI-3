"""KL to the ideal predictor over context, per model (window means from convergence.json)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
M = [("qwen35_08b", "Qwen3.5-0.8B", "#257de0"), ("qwen35_4b", "Qwen3.5-4B", "#f47230"),
     ("qwen35_9b", "Qwen3.5-9B", "#00b894"), ("qwen38_27b", "Qwen3.8-27B", "#f2a600"),
     ("qwen35_27b", "Qwen3.5-27B", "#ee7fac")]
W = ["[100,1000)", "[1000,5000)", "[5000,10000)", "[10000,15000)", "[15000,20000)"]
X = [550, 3000, 7500, 12500, 17500]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, proc in zip(axes, ("Wing", "Arch")):
    for tag, lab, col in M:
        w = json.load(open(f"{R}/{tag}/convergence.json"))["processes"][proc]["windows"]
        y = [w[k]["kl_restr"]["mean"] for k in W]
        ax.plot(X, y, color=col, lw=2, marker="o", ms=5, label=lab)
    kh = json.load(open(f"{R}/qwen35_27b/convergence.json"))["processes"][proc]["windows"]["[15000,20000)"]["khmm_kl"]
    for k in ("1", "2"):
        ax.axhline(kh[k], color="#999999", lw=0.8, ls="--")
        ax.text(19500, kh[k], f"{k}-symbol memory", color="#666666", fontsize=7, va="bottom", ha="right")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(f"{proc}: KL to ideal predictor (lower = better)", fontsize=9)
    ax.set_xlabel("token position (window midpoint)")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
axes[0].set_ylabel("mean KL per token (nats)")
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); os.makedirs(f"{R}/figures", exist_ok=True)
fig.savefig(f"{R}/figures/kl_over_context.png", dpi=200)
