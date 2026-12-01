#!/bin/bash
# Runs on the DSMLP login node: starts one background 1-GPU pod.
export MODELS="DIN LiveRec LightGCN"
cd "$HOME/cse258_ass2" || exit 1
launch-scipy-ml.sh -g 1 -c 8 -m 32 -b -N cse258-ass2 bash -c "MODELS='$MODELS' bash \$HOME/cse258_ass2/job.sh"
kubectl get pods
