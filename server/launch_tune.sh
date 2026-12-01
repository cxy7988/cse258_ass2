#!/bin/bash
cd "$HOME/cse258_ass2" || exit 1
launch-scipy-ml.sh -g 1 -c 8 -m 32 -b -N cse258-tune bash -c "bash \$HOME/cse258_ass2/job_tune.sh"
sleep 10; kubectl get pods
