"""Figures for results.md. Usage: python figures.py <tag> [<tag> ...]
1. Wing belief simplex: true beliefs (grey) and held-out probe predictions (model colour), per model.
2. Belief R2 and dNTP by relative depth, per process, one line per model.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
FIG = os.path.join(RES, "figures")
COLORS = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, fixed order
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
LABEL = {"qwen35_9b": "Qwen3.5-9B", "qwen35_4b": "Qwen3.5-4B", "qwen35_08b": "Qwen3.5-0.8B", "qwen35_27b": "Qwen3.5-27B", "qwen38_27b": "Qwen3.8-27B"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})


def simplex_xy(P):
    """3-state belief -> 2-D barycentric coordinates (corners: state 0 bottom-left, 1 bottom-right, 2 top)."""
    P = np.clip(P, 0, None)
    P = P / P.sum(1, keepdims=True)
    return P[:, 1] + 0.5 * P[:, 2], np.sqrt(3) / 2 * P[:, 2]


def main(tags):
    os.makedirs(FIG, exist_ok=True)
    fig, axes = plt.subplots(1, len(tags), figsize=(3.4 * len(tags), 3.3), squeeze=False)
    for ax, tag, col in zip(axes[0], tags, COLORS):
        z = np.load(os.path.join(RES, tag, "Wing_belief_preds.npz"))
        p = json.load(open(os.path.join(RES, tag, "probes.json")))["processes"]["Wing"]
        true = np.vstack([z[k] for k in z.files if k.startswith("true")])
        pred = np.vstack([z[k] for k in z.files if k.startswith("pred")])
        ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color=TEXT2, lw=0.8)
        ax.scatter(*simplex_xy(true), s=6, color="#b3b3b3", lw=0, label="true belief")
        ax.scatter(*simplex_xy(pred), s=6, color=col, lw=0, alpha=0.6, label="probe prediction")
        b = p["acts"]["belief"]
        ax.set_title(f"{LABEL.get(tag, tag)}\nWing, held-out R² {b['r2']:.3f}, ΔR²_NTP {p['delta_ntp']:+.3f}",
                     color=TEXT, fontsize=9)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.legend(loc="upper left", frameon=False, fontsize=7, markerscale=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "wing_simplex.png"), dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.2), sharex=True)
    for j, proc in enumerate(("Wing", "Arch")):
        for tag, col in zip(tags, COLORS):
            p = json.load(open(os.path.join(RES, tag, "probes.json")))
            nb = max(p["rows"])
            q = p["processes"][proc]
            rows = sorted(int(r) for r in q["acts"]["belief"]["by_row"])
            x = [r / nb for r in rows]
            axes[0, j].plot(x, [q["acts"]["belief"]["by_row"][str(r)] for r in rows], color=col, lw=2,
                            marker="o", ms=4, label=LABEL.get(tag, tag))
            axes[0, j].plot(x, [q["zero_hmm"]["by_row"][str(r)] for r in rows], color=col, lw=1, ls="--")
            axes[1, j].plot(x, [q["delta_ntp_by_row"][str(r)] for r in rows], color=col, lw=2, marker="o", ms=4)
        axes[0, j].set_title(f"{proc}: belief R² (dashed: 0-HMM control)",
                             fontsize=8, color=TEXT)
        axes[1, j].set_title(f"{proc}: ΔR²_NTP (acts minus exact NTP)",
                             fontsize=8, color=TEXT)
        axes[1, j].axhline(0, color=TEXT2, lw=0.8)
        axes[1, j].set_xlabel("relative depth (0 = embeddings, 1 = last block)")
        for i in range(2):
            axes[i, j].grid(axis="y", color=GRID, lw=0.6)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "r2_by_layer.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1:])
