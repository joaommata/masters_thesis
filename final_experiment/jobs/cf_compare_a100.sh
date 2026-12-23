#!/bin/bash
#BSUB -J cf_compareA
#BSUB -o /zhome/d0/a/221493/thesis/logs/cf_compareA_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/cf_compareA_%J.err
#BSUB -q gpua100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 4:00

# Compare the three graded-CF approaches over a balanced sample, on two tasks
# with very different C0 operating ranges (effusion is confident, cardiomegaly
# is not). Single-image comparisons cannot tell a systematic bias from a hard
# image, which is the whole point of running this.
#
#     bsub < final_experiment/jobs/cf_compare.sh

set -u
echo "Host: $(hostname)  Start: $(date)"
source /work3/s251710/thesis_env/bin/activate || exit 1
nvidia-smi -L

python /zhome/d0/a/221493/thesis/final_experiment/code/cf_compare_approaches.py \
    --diseases effusion cardiomegaly \
    --n 12 --tau 150 --scale 150

echo "End: $(date)"
