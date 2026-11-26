#!/bin/bash
# Map formation over context for all five models: download, run, delete (disk holds one 27B at a time).
set -euo pipefail
D=/workspace/ARC-AGI-3/analysis/feasibility-27b
cd $D/src && . ./env.sh
trap 'rc=$?; [ $rc -ne 0 ] && ./notify.sh "CRASH in map-trajectory chain (exit $rc)" high' EXIT
hub=/workspace/.hf_home/hub
for spec in "qwen35_08b Qwen/Qwen3.5-0.8B 2fc06364715b967f1860aea9cf38778875588b17" \
            "qwen35_4b Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a" \
            "qwen35_9b Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a" \
            "qwen35_27b Qwen/Qwen3.5-27B 81a287ca484a5e71148f5beb7f367bb5286d70f9" \
            "qwen38_27b Qwen/Qwen3.8-27B 37561816e66b5b9153b1b64c10968c18c1e6f4a0"; do
  set -- $spec
  python -c "from huggingface_hub import snapshot_download as s; s('$2', revision='$3')"
  python map_trajectory.py $1 $2 $3
  rm -rf "$hub/models--${2/\//--}"
  python - <<'PY'
import os
hub="/workspace/.hf_home/hub"; ref=set()
for d,_,fs in os.walk(hub):
    if "/blobs" in d: continue
    for f in fs:
        p=os.path.join(d,f)
        if os.path.islink(p): ref.add(os.path.realpath(p))
for d,_,fs in os.walk(hub+"/blobs"):
    for f in fs:
        p=os.path.join(d,f)
        if os.path.realpath(p) not in ref: os.remove(p)
PY
done
./notify.sh "Map-formation-over-context runs done for all 5 models"
