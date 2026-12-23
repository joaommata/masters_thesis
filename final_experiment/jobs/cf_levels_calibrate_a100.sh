#!/bin/bash
#BSUB -J cf_lvlA_cal
#BSUB -o /zhome/d0/a/221493/thesis/logs/cf_lvlA_cal_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/cf_lvlA_cal_%J.err
#BSUB -q gpua100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 1:00

# Calibration sweep: find the (tau, scale) that actually separates the three
# levels, and measure per-image wall time for the real run's estimate.
#
#     bsub < final_experiment/jobs/cf_levels_calibrate.sh

set -u
echo "Host: $(hostname)  Start: $(date)"
source /work3/s251710/thesis_env/bin/activate || { echo "env failed"; exit 1; }
nvidia-smi -L

python /zhome/d0/a/221493/thesis/final_experiment/code/cf_levels_calibrate.py

echo "End: $(date)"
