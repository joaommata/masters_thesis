#!/bin/bash
#BSUB -J cf_levels_smoke
#BSUB -o /zhome/d0/a/221493/thesis/logs/cf_levels_smoke_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/cf_levels_smoke_%J.err
#BSUB -q gpuv100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 0:30

# Smoke test for cf_generate_levels.py: 4 images, verbose per-image detail.
# Writes into a scratch output dir so it cannot pollute a real run.
#
#     bsub < final_experiment/jobs/cf_levels_smoke.sh

set -u
echo "Host: $(hostname)  Start: $(date)"
source /work3/s251710/thesis_env/bin/activate || { echo "env failed"; exit 1; }
nvidia-smi -L

python /zhome/d0/a/221493/thesis/final_experiment/code/cf_generate_levels.py \
    --disease cardiomegaly \
    --n 4 --smoke \
    --out /work3/s251710/thesis_results/CF_levels/_smoke_cardiomegaly

echo "End: $(date)"
