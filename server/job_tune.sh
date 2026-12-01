#!/bin/bash
cd "$HOME/cse258_ass2" || exit 1
exec > job_tune.log 2>&1
date; nvidia-smi -L
. venv/bin/activate
export PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u run_tune.py LiveRec-drop35-lr5e4 DIN-drop35-lr5e4 LiveRec-d256 DIN-d256 LiveRec-K128 > tune.log 2>&1
echo JOB_DONE; date
