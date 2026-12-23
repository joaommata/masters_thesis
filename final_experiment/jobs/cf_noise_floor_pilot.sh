#!/bin/bash
#BSUB -J cf_noise_floor
#BSUB -o /zhome/d0/a/221493/thesis/logs/cf_noise_floor_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/cf_noise_floor_%J.err
#BSUB -q gpul40s
#BSUB -gpu "num=1"
#BSUB -n 4
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 10:00
#
# Pilot: unguided ("noise floor") diffusion runs, C0 prob tracked at every step
# (cf_noise_floor_pilot.py). Default: cardiomegaly, 250 images per TN/FP/TP/FN cell,
# depths 50/100/150/250 x 4 seeds + one run matched to the stored CFs' seed and depth.
# Estimate ~10 s/image on an A100/L40s -> ~3 h for 1,000 images.
#
#     bsub -env "all" < final_experiment/jobs/cf_noise_floor_pilot.sh
#     bsub -env "all, DISEASE=atelectasis, N_PER_CELL=100" < final_experiment/jobs/cf_noise_floor_pilot.sh
#
# -env is needed: DTU esub.dcc forces `-env none` otherwise, which drops these variables.
# Resumable: finished images are skipped, so just resubmit if it runs out of time.

set -o pipefail
FE=/zhome/d0/a/221493/thesis/final_experiment
mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

DISEASE="${DISEASE:-cardiomegaly}"
N_PER_CELL="${N_PER_CELL:-250}"
echo "Disease: $DISEASE | per cell: $N_PER_CELL"

python -u "$FE/code/cf_noise_floor_pilot.py" --disease "$DISEASE" --n-per-cell "$N_PER_CELL"

echo "End: $(date)"
