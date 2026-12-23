#!/bin/bash
#BSUB -J c0_vit
#BSUB -o /zhome/d0/a/221493/thesis/logs/c0_vit_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c0_vit_%J.err
#BSUB -q gpuv100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 24:00

# ViT-B/16 C0 for the architecture-generalisation experiment, trained with the
# Matsoukas et al. 2021 recipe (see c0_train_multilabel_final.py docstring):
# Adam 1e-4, 1k-iter warm-up, /10 on plateau to 1e-6, augmentation, 25 epochs,
# batch 64. Same split, labels, U-Ignore loss and selection rule as DenseNet.
# Writes C0_final_vit_b_16/multilabel_ignore.
#
#     bsub < jobs/train_c0_vit.sh

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"
echo "Start time: $(date)"

source /work3/s251710/thesis_env/bin/activate || { echo "Env activation failed"; exit 1; }

# Stage CheXpert to node-local disk; falls back to work3 if it fails.
source /zhome/d0/a/221493/thesis/final_experiment/jobs/stage_chexpert.sh

python -u /zhome/d0/a/221493/thesis/final_experiment/code/c0_train_multilabel_final.py \
    --arch vit_b_16 --num-workers 8

echo "Finished at: $(date)"
