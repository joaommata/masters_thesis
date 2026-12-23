#!/bin/bash
#BSUB -J cf_soft_smoke
#BSUB -o /zhome/d0/a/221493/thesis/logs/cf_soft_smoke_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/cf_soft_smoke_%J.err
#BSUB -q gpuv100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 0:30
set -u
echo "Host: $(hostname)  Start: $(date)"
source /work3/s251710/thesis_env/bin/activate || exit 1
rm -rf /work3/s251710/thesis_results/CF_levels/_smoke_soft
python /zhome/d0/a/221493/thesis/final_experiment/code/cf_generate_levels.py \
    --disease effusion --n 3 --smoke \
    --out /work3/s251710/thesis_results/CF_levels/_smoke_soft
echo "End: $(date)"
