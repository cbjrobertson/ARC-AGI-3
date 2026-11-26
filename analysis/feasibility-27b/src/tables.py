"""Print the map-formation tables for results.md from results/<tag>/*.json (no GPU needed).
Usage: python tables.py <tag> [<tag> ...]"""
import json
import os
import sys

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
LABEL = {"qwen35_9b": "Qwen3.5-9B", "qwen35_4b": "Qwen3.5-4B", "qwen35_08b": "Qwen3.5-0.8B", "qwen35_27b": "Qwen3.5-27B", "qwen38_27b": "Qwen3.8-27B"}


def k(x):
    return f"{x:.1f}" if isinstance(x, float) else str(x)


def main(tags):
    C = {t: json.load(open(os.path.join(RES, t, "convergence.json"))) for t in tags}
    P = {t: json.load(open(os.path.join(RES, t, "probes.json"))) for t in tags}
    print("### Convergence gate (restricted KL in nats, mean over 8 sequences)\n")
    print("| model | process | [100,1k) | [1k,5k) | [5k,10k) | [10k,15k) | [15k,20k) | off-alphabet mass, [15k,20k) | k_eff, [15k,20k) | gate (k_eff ≥ 2) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for t in tags:
        for n, g in C[t]["processes"].items():
            w = g["windows"]
            last = w["[15000,20000)"]
            cells = " | ".join(f"{w[x]['kl_restr']['mean']:.4f}" for x in w)
            print(f"| {LABEL.get(t, t)} | {n} | {cells} | {last['off_alpha_mass']['mean']:.4f} | "
                  f"{k(last['k_eff_restr'])} | {'pass' if g['gate_pass'] else 'FAIL'} |")
    print("\nk-HMM baselines on the same sequences, [15k,20k): " + "; ".join(
        f"{n}: " + ", ".join(f"k={kk} {v:.4f}" for kk, v in g["windows"]["[15000,20000)"]["khmm_kl"].items()
                             if kk in ("0", "1", "2", "4", "8", "16"))
        for n, g in C[tags[0]]["processes"].items()))
    print("\n### Probes (t ∈ [15000, 20000), nested leave-one-sequence-out ridge; mean over 8 outer folds)\n")
    print("| model | process | selected row (of n_blocks) | belief R² (range over folds) | NTP → belief R² | ΔR²_NTP | 0-HMM belief R² | ΔR²_0HMM | 50-step window frequency R² | shuffled-belief R² | Balcells protocol peak OLS R² |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for t in tags:
        nb = max(P[t]["rows"])
        for n, q in P[t]["processes"].items():
            b = q["acts"]["belief"]
            print(f"| {LABEL.get(t, t)} | {n} | {b['sel_row_mode']} / {nb} | {b['r2']:.3f} ({b['r2_min']:.3f}–{b['r2_max']:.3f}) | "
                  f"{q['ntp']['r2']:.3f} | **{q['delta_ntp']:+.3f}** | {q['zero_hmm']['r2']:.3f} | {q['delta_0hmm']:+.3f} | "
                  f"{q['acts']['win_freq_50']['r2']:.3f} | {q['acts']['shuffled_belief']['r2']:.3f} | {q['balcells_repro_peak_ols']:.3f} |")
    print("\n### Map-formation score (ΔR²_NTP on Wing; Arch alongside)\n")
    print("| model | Wing gate | Wing score | Arch gate | Arch ΔR²_NTP |")
    print("|---|---|---|---|---|")
    for t in tags:
        g, q = C[t]["processes"], P[t]["processes"]
        ws = f"{q['Wing']['delta_ntp']:+.3f}" if g["Wing"]["gate_pass"] else "no converged map"
        a = f"{q['Arch']['delta_ntp']:+.3f}" if g["Arch"]["gate_pass"] else "no converged map"
        print(f"| {LABEL.get(t, t)} | {'pass' if g['Wing']['gate_pass'] else 'FAIL'} | {ws} | "
              f"{'pass' if g['Arch']['gate_pass'] else 'FAIL'} | {a} |")


if __name__ == "__main__":
    main(sys.argv[1:])
