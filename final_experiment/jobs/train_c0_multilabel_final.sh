#!/bin/bash
#BSUB -J c0_ml_final
#BSUB -o /zhome/d0/a/221493/thesis/logs/c0_ml_final_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c0_ml_final_%J.err
#BSUB -q gpuv100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 12:00

# Final multi-label C0 on the frontal-only, patient-disjoint split in
# final_experiment/. Uncertainty policy is the first argument (default: ignore),
# so the ablation is:
#     bsub < jobs/c0/train_c0_multilabel_final.sh          # U-Ignore
#     POLICY=hybrid bsub < jobs/c0/train_c0_multilabel_final.sh
#     POLICY=zeros  bsub < jobs/c0/train_c0_multilabel_final.sh
# Each policy writes to its own results dir, so runs never overwrite each other.

POLICY="${POLICY:-ignore}"

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"
echo "Start time: $(date)"
echo "Uncertainty policy: $POLICY"

source /work3/s251710/thesis_env/bin/activate || { echo "Env activation failed"; exit 1; }

# Stage CheXpert to node-local disk (86k frontal images x N epochs is far too
# many small reads for the shared filesystem). Falls back to work3 if it fails.
source /zhome/d0/a/221493/thesis/final_experiment/jobs/stage_chexpert.sh

python -u /zhome/d0/a/221493/thesis/final_experiment/code/c0_train_multilabel_final.py \
    --uncertainty "$POLICY" \
    --epochs 10 --batch-size 32 --lr 1e-4 --patience 3 --num-workers 8

echo "Finished at: $(date)"
