#!/bin/bash
# Base-model ablations on val (local GPU). Each run writes results/models_abl/*.csv
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore
run() { echo "== $*"; env "${@:2}" TAG="$1" caffeinate -i python -u run_models.py $MODEL 2>&1 | grep -v OMP | grep -E "ep[0-9]+ |FAILED|Error"; }
MODEL=SASRec run _nogap NO_GAP=1
MODEL=SASRec run _h8 HIST_LEN=8
MODEL=SASRec run _h16 HIST_LEN=16
MODEL=SASRec run _h64 HIST_LEN=64
MODEL=LiveRec run _noTI NO_CAND_TI=1
MODEL=SASRec run _raw DATA_FILE=$PWD/data/100k_a.csv
echo ABL_DONE
