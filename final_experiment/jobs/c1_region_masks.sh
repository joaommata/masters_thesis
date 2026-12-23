#!/bin/bash
#BSUB -J c1_region_masks
#BSUB -o /zhome/d0/a/221493/thesis/logs/c1_region_masks_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c1_region_masks_%J.err
#BSUB -q gpul40s
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=4GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 6:00
#
# NOTE: rusage[mem=X] is PER SLOT on DTU HPC, so the reservation is X * (-n).

# PSPNet organ regions of every C2_dataset image, reduced to 49-vectors on the
# Grad-CAM grid (c1_region_masks.py). Disease-independent: run once. Resume-safe,
# so a killed job is simply resubmitted.
#
#     bsub -env "all" < final_experiment/jobs/c1_region_masks.sh

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

python -u "$FE/code/c1_region_masks.py" --batch-size 32 --num-workers 8

echo "Finished: $(date)"
