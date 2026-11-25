# Feasibility test: map formation and ARC-AGI-3 in two 27B models

_Work in progress. This file is filled in as results arrive._

## Prediction (recorded before any ARC-AGI-3 game was played)

Recorded 2026-11-25T16:41:25Z. Neither 27B model had been probed and no ARC-AGI-3 game had been played by either model.

> Of Qwen/Qwen3.5-27B and Qwen/Qwen3.8-27B, the model with the higher map-formation score (ΔR²_NTP on Wing at the selected layer, computed under the honest protocol) will complete more levels, or, if levels are tied, use fewer actions per completed level, on the chosen ARC-AGI-3 game, averaged over seeds. A difference smaller than the run-to-run range across seeds counts as unresolved, not as support. If neither model passes the convergence gate, this is reported and the game is still run.

The game is chosen by a one-seed screen of Qwen3.5-27B before either model's map-formation score is known to the ARC runs. The rule above does not depend on which model scores higher.
