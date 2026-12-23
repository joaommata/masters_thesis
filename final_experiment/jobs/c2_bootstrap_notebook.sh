#!/bin/bash
#BSUB -J c2_boot
#BSUB -o /zhome/d0/a/221493/thesis/logs/c2_boot_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c2_boot_%J.err
#BSUB -q hpc
#BSUB -n 4
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 2:00
set -e
source /work3/s251710/thesis_env/bin/activate
cd /zhome/d0/a/221493/thesis/final_experiment
echo "Start: $(date)"
jupyter nbconvert --to notebook --execute --inplace bootstrapping.ipynb --ExecutePreprocessor.timeout=-1
echo "Finished: $(date)"
