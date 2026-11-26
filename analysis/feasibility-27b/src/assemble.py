"""Assemble results.md = header + committed prediction block + body with ARC numbers filled in.
Usage: python assemble.py <prediction_block.md>"""
import csv
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "arc.csv"))))
by = {}
for r in rows:
    by.setdefault(r["model"], []).append(r)
A, B = "Qwen/Qwen3.5-27B", "Qwen/Qwen3.8-27B"


def lv(m):
    return [int(r["levels_completed"]) for r in by.get(m, [])]


def apl(m):
    v = []
    for r in by.get(m, []):
        n = int(r["levels_completed"])
        v += [int(x.split("/")[0]) for x in r["per_level_actions_vs_human_baseline"].split(",")[:n]]
    return v


def fmt_lv(m):
    x = lv(m)
    return f"{', '.join(map(str, x))} ({sum(x) / len(x):.2f} of 8)" if x else "pending"


def fmt_apl(m):
    v = apl(m)
    if not v:
        return "no level completed"
    return f"{sum(v) / len(v):.0f} (range {min(v)}–{max(v)}, {len(v)} levels)"


def table_rows():
    out = []
    for m in (A, B):
        for r in by.get(m, []):
            n = int(r["levels_completed"])
            per = r["per_level_actions_vs_human_baseline"].split(",")[:n]
            out.append(f"| {m.split('/')[1]} | {r['finish_order']} | {n} | {r['actions']} | {r['generated_tokens']} | "
                       f"{', '.join(per) if per else 'none'} | {float(r['score']):.2f} |")
    return "\n".join(out)


la, lb = lv(A), lv(B)
ma, mb = sum(la) / len(la), sum(lb) / len(lb)
overlap = not (min(la) > max(lb) or min(lb) > max(la))
if ma > mb and not overlap:
    verdict, held = "Qwen3.5-27B completed more levels than Qwen3.8-27B in every seed.", "Yes"
elif ma > mb:
    verdict, held = (f"Qwen3.5-27B completed more levels on average ({ma:.2f} vs {mb:.2f}), but the seed ranges overlap "
                     f"({min(la)}–{max(la)} vs {min(lb)}–{max(lb)}), so the difference is unresolved."), "Direction matches; unresolved"
elif ma < mb:
    verdict = (f"No. Qwen3.8-27B, the model with the lower map-formation score, completed more levels on average "
               f"({mb:.2f} vs {ma:.2f} of 8; seed ranges {min(lb)}–{max(lb)} vs {min(la)}–{max(la)})"
               + (". The ranges meet at 1 level, so under the pre-set rule the difference is formally unresolved, "
                  "but it points against the prediction." if overlap else ", in every seed."))
    held = "No"
else:
    va, vb = apl(A), apl(B)
    verdict = f"Both models completed {ma:.2f} levels on average; ranked by actions per completed level: Qwen3.5-27B {sum(va)/max(len(va),1):.0f}, Qwen3.8-27B {sum(vb)/max(len(vb),1):.0f}."
    held = "Tie on levels"
wall_b = by[B][0]["run_wallclock_s"] if by.get(B) else "pending"
toks_b = [int(r["generated_tokens"]) for r in by.get(B, [])]
acts_b = [int(r["actions"]) for r in by.get(B, [])]

acts_a = [int(r["actions"]) for r in by.get(A, [])]
toks_a = [int(r["generated_tokens"]) for r in by.get(A, [])]
tpa_a, tpa_b = sum(toks_a) / sum(acts_a), sum(toks_b) / sum(acts_b)
pred_outcome = (
    f"**{held}.** The map-formation score favours Qwen3.5-27B: by +0.001 on Wing (7 of 8 folds; at the ceiling) and by "
    f"+0.029 on Arch (8 of 8 folds). On sb26: {verdict.removeprefix('No. ')}\n\n"
    f"The budget differed in what bound it. Qwen3.5-27B used all 150 actions in every seed, with 34–57K generated tokens. "
    f"Qwen3.8-27B generated about {tpa_b / tpa_a:.0f} times more tokens per action ({tpa_b:.0f} vs {tpa_a:.0f}) and "
    f"stopped at the 300K generated-token cap in every seed, after {', '.join(map(str, acts_b))} actions. It completed "
    "more levels despite using fewer actions, so the token cap, not the action cap, limited it. Both caps were fixed "
    "before any run and are identical for both models. A run under an action-only budget was not done.\n\n"
    "With two models, three seeds and one game, this outcome shows that the pipeline runs end to end. It is not evidence "
    "for or against the hypothesis.")

body = open(os.path.join(ROOT, "results_body.md")).read()
tables = subprocess.run([sys.executable, os.path.join(HERE, "tables.py"), "qwen35_9b", "qwen35_27b", "qwen38_27b"],
                        capture_output=True, text=True, check=True).stdout
body = (body.replace("__ARC_B__", fmt_lv(B)).replace("__APL_B__", fmt_apl(B)).replace("__VERDICT__", verdict)
        .replace("__TABLES__", tables).replace("__ARC_ROWS__", table_rows()).replace("__WALL_B__", f"{int(wall_b):,}" if wall_b != "pending" else wall_b)
        .replace("__PREDICTION_OUTCOME__", pred_outcome))
body = body.replace("| Actions per completed level (mean over completed levels) | 23 (28 and 18) |",
                    f"| Actions per completed level (mean over completed levels) | {fmt_apl(A)} |")
head = ("# Feasibility test: map formation and ARC-AGI-3 in two 27B models\n\n"
        "One-day sense check for a BlueDot Rapid Grant application, run on 2026-11-25 on one A100 80GB. "
        "This is not a statistical test. Brief: `CLAUDE.md`. Code: `src/`, `arc/`. Settings: `configs/`. Raw outputs: `results/`.\n\n")
pred = open(sys.argv[1]).read().rstrip() + "\n\n"
open(os.path.join(ROOT, "results.md"), "w").write(head + pred + body)
print("results.md written")
