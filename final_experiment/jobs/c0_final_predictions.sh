#!/bin/bash
#BSUB -J c0_final_pred
#BSUB -o /zhome/d0/a/221493/thesis/logs/c0_final_pred_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c0_final_pred_%J.err
#BSUB -q gpuv100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 12:00

# C0 inference + Grad-CAM + embeddings over the final_experiment splits, using
# the U-Ignore multi-label backbone in C0_final[_<arch>]/multilabel_ignore.
# ARCH defaults to densenet121 (the main C0); vit_b_16 / resnet50 are the
# architecture-generalisation C0s. -env is required (esub drops the env otherwise):
#
#     bsub -env "all, DISEASE=effusion" < final_experiment/jobs/c0_final_predictions.sh
#     for d in effusion cardiomegaly atelectasis consolidation edema; do
#         bsub -env "all, DISEASE=$d, ARCH=vit_b_16" < final_experiment/jobs/c0_final_predictions.sh
#     done
#
# NOT self-resubmitting, unlike the C1 job: this script has no resume, so a
# restart would redo everything. 12h is far more than the ~2h it needs.

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"
echo "Start time: $(date)"

: "${DISEASE:?must be set explicitly, e.g. bsub -env 'all, DISEASE=edema' < <this script>}"
POLICY="${POLICY:-ignore}"
ARCH="${ARCH:-densenet121}"
echo "Disease: $DISEASE | policy: $POLICY | arch: $ARCH"

# CAM_ONLY=1 rewrites just the Grad-CAM npz files, leaving the CSVs, embeddings
# and threshold.txt untouched. Use it when only the CAM recipe has changed: the
# 1.7GB per-disease CSV keeps its exact prob/correct columns, which the C2 folds
# and the CF level calibration are both keyed to.
EXTRA=""
if [ "${CAM_ONLY:-0}" = "1" ]; then
    EXTRA="--cam-only"
    echo "Mode: --cam-only (CAMs rewritten in place; CSVs untouched)"
fi

source /work3/s251710/thesis_env/bin/activate || { echo "Env activation failed"; exit 1; }

python /zhome/d0/a/221493/thesis/final_experiment/code/c0_final_predictions.py \
    --disease "$DISEASE" \
    --policy "$POLICY" \
    --arch "$ARCH" \
    --batch-size 32 \
    --num-workers 8 \
    $EXTRA

echo "End time: $(date)"
