# Source before any job: loads /workspace/.env and maps the user's key names to the standard ones.
set -a; . /workspace/.env 2>/dev/null; set +a
export HF_TOKEN="${HF_TOKEN:-$HT_TOKEN}"
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=0
. /workspace/venvs/fz27b/bin/activate
