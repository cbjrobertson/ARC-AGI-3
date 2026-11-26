#!/bin/bash
# Size ladder: map formation for 4B and 0.8B, then 3 sb26 seeds each for 9B, 4B, 0.8B (same harness and budget).
set -euo pipefail
D=/workspace/ARC-AGI-3/analysis/feasibility-27b
cd $D
trap 'rc=$?; [ $rc -ne 0 ] && src/notify.sh "CRASH in size-ladder chain (exit $rc)" high' EXIT
[ -s results/qwen35_4b/headline.txt ] || src/run_model.sh qwen35_4b Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
[ -s results/qwen35_08b/headline.txt ] || src/run_model.sh qwen35_08b Qwen/Qwen3.5-0.8B 2fc06364715b967f1860aea9cf38778875588b17
rm -rf /dev/shm/fz27b/*
# vLLM runs offline (HF_HUB_OFFLINE=1), so fetch the full snapshot at the pinned revision first.
(. src/env.sh >/dev/null 2>&1; python3 - <<'PY'
from huggingface_hub import snapshot_download
for m, r in [("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
             ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
             ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17")]:
    print(snapshot_download(m, revision=r), flush=True)
PY
)
for spec in "qwen35_9b Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a" \
            "qwen35_4b Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a" \
            "qwen35_08b Qwen/Qwen3.5-0.8B 2fc06364715b967f1860aea9cf38778875588b17"; do
  set -- $spec
  t0=$(date +%s)
  arc/run_arc.sh $1 $2 $3 sb26 3 150 seeds_$1_sb26 300000 2 > /workspace/fz_seeds_$1.log 2>&1
  L=/workspace/fz_arc_runs/logs/seeds_$1_sb26.run.log
  w=$(grep -o 'wallclock_s=[0-9]*' $L | tail -1 | cut -d= -f2)
  python3 arc/collect.py $2 seeds_$1_sb26 $L ${w:-$(( $(date +%s) - t0 ))}
  cp "$(ls -d /workspace/fz_arc_runs/*_seeds_$1_sb26 | tail -1)/summary.txt" results/arc_summary_$1_sb26.txt
  lv=$(grep -o 'level=[0-9]*/8' $L | cut -d= -f2 | tr '\n' ' ')
  src/notify.sh "ARC sb26 done for $1: levels per seed $lv"
done
src/notify.sh "Size ladder finished (map formation + ARC for 9B, 4B, 0.8B)." high
