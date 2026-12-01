#!/bin/bash
# Runs inside the DSMLP GPU pod: smoke test, then the full training.
cd "$HOME/cse258_ass2" || exit 1
exec > job.log 2>&1
set -x
date; nvidia-smi -L; nvidia-smi --query-gpu=memory.total,memory.free --format=csv
python --version
python -m venv --system-site-packages venv && . venv/bin/activate
python -c "import numba" || pip install -q numba
python -c "import torch, pandas, scipy, numba; print(torch.__version__, torch.cuda.is_available())"
export PYTHONWARNINGS=ignore
SMOKE=1 python -u run_models.py $MODELS > smoke.log 2>&1
grep -q FAILED smoke.log && { echo SMOKE_FAILED; tail -40 smoke.log; exit 1; }
echo SMOKE_OK
python -u run_models.py $MODELS > models.log 2>&1
echo JOB_DONE; date
