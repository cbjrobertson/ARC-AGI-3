#!/bin/bash
# Map-formation pipeline for one model: forward -> convergence gate -> probes. Notifies on finish or crash.
# Usage: run_model.sh <tag> <model_id> <revision>
set -euo pipefail
TAG=$1; MID=$2; REV=$3
D=/workspace/ARC-AGI-3/analysis/feasibility-27b
cd $D/src && . ./env.sh
LOG=$D/results/pipeline_$TAG.log
trap 'rc=$?; [ $rc -ne 0 ] && ./notify.sh "CRASH in map-formation pipeline for $TAG (exit $rc); see results/pipeline_$TAG.log" high' EXIT
{
  echo "== forward $(date -u +%FT%TZ)"; python forward.py "$TAG" "$MID" "$REV"
  echo "== convergence $(date -u +%FT%TZ)"; python convergence.py "$TAG"
  echo "== probes $(date -u +%FT%TZ)"; python probes.py "$TAG"
  echo "== done $(date -u +%FT%TZ)"
} >> "$LOG" 2>&1
python - "$TAG" <<'PY' > $D/results/$TAG/headline.txt
import json, sys
t = sys.argv[1]; R = "/workspace/ARC-AGI-3/analysis/feasibility-27b/results/" + t
c = json.load(open(R + "/convergence.json")); p = json.load(open(R + "/probes.json"))
for n in ("Wing", "Arch"):
    g = c["processes"][n]; q = p["processes"][n]; b = q["acts"]["belief"]
    k = g["gate_k_eff"]; k = f"{k:.1f}" if isinstance(k, float) else k
    print(f"{n}: gate {'PASS' if g['gate_pass'] else 'FAIL'} (k_eff {k}); R2 {b['r2']:.3f} @row {b['sel_row_mode']}; dNTP {q['delta_ntp']:+.3f}; d0HMM {q['delta_0hmm']:+.3f}")
PY
./notify.sh "Map formation done for $TAG: $(tr '\n' ' ' < $D/results/$TAG/headline.txt)"
