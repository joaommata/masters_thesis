#!/bin/bash
#BSUB -J c0_resnet
#BSUB -o /zhome/d0/a/221493/thesis/logs/c0_resnet_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c0_resnet_%J.err
#BSUB -q gpuv100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 12:00

# ResNet-50 C0 for the architecture-generalisation experiment, trained with the
# same Irvin et al. 2019 recipe as the DenseNet121 C0 (Adam 1e-4, batch 32, no
# augmentation, up to 10 epochs, early stop after 3 without selection-AUC gain).
# Writes C0_final_resnet50/multilabel_ignore.
#
#     bsub < jobs/train_c0_resnet.sh

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"
echo "Start time: $(date)"

source /work3/s251710/thesis_env/bin/activate || { echo "Env activation failed"; exit 1; }

# Stage CheXpert to node-local disk; falls back to work3 if it fails.
source /zhome/d0/a/221493/thesis/final_experiment/jobs/stage_chexpert.sh

python -u /zhome/d0/a/221493/thesis/final_experiment/code/c0_train_multilabel_final.py \
    --arch resnet50 --num-workers 8

echo "Finished at: $(date)"
