#!/bin/bash
# Fusion, reranker comparison, tuning and ablations on val (needs results/scores).
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore
BASE="LiveRec RepeatNet DIN FMLP-Rec SASRec NARM GRU4Rec LightGCN MF-BPR"
run() { python -u "$@" 2>&1 | grep -v OMP; }
run fusion.py $BASE > results/logs/fusion_run.log
run rerank_models.py > results/logs/rerank_run.log
run tune_rerank.py > results/logs/tune_rerank.log
run ablate_rerank.py > results/logs/ablate_rerank.log
