#!/bin/bash
# Live 2-epoch EviDTI run in your own terminal (inside an interactive GPU session), output in runs_demo/.
# 1) on the login node:  qsub -I -q interactive_gpu -P your_project_code -l select=1:ncpus=36:mpiprocs=1:ompthreads=36:ngpus=1 -l walltime=01:00:00
# 2) once the prompt shows a GPU node:  bash /scratch/$(whoami)/evidti/code/scripts/server/demo_live.sh
source /scratch/$(whoami)/evidti/code/scripts/server/env.sh
cd $REPO
stage
export OMP_NUM_THREADS=36
echo "host: $(hostname)   user: $(whoami)   $(date '+%Y-%m-%d %H:%M:%S')"
nvidia-smi --query-gpu=name,memory.total,utilization.gpu --format=csv
tag=demo_$(date +%m%d_%H%M)
pyrun step3_train.py --encoder prottrans --split_file splits/random.json --fold 0 --seed 7 --epochs 2 \
  --out_root runs_demo --tag $tag --num_workers 0 2>&1 | grep --line-buffered -v -i "warn"
echo "outputs: $REPO/runs_demo/$tag"; ls runs_demo/$tag
