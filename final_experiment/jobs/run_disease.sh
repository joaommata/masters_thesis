#!/bin/bash
#BSUB -J run_disease
#BSUB -o /zhome/d0/a/221493/thesis/logs/run_disease_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/run_disease_%J.err
#BSUB -q gpuv100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 12:00

# One disease, end to end: C0 predictions (stage 2) -> c2_data.csv (stage 4).
#
#     DISEASE=pneumothorax bsub < final_experiment/jobs/run_disease.sh
#     DISEASE=cardiomegaly bsub < final_experiment/jobs/run_disease.sh
#
# Stage 1 (train C0) and stage 3 (C1 attributes) are NOT here: both run once for
# every disease, not per disease. C1 attributes describe the image, not the
# question asked about it, so the same 95,825-row table is reused throughout.
#
# Diseases: effusion pneumothorax cardiomegaly atelectasis consolidation edema pneumonia
#
# Other C0 backbones: ARCH=vit_b_16|resnet50 with THESIS_RESULTS set to that arch's
# root (jobs/arch_setup.sh). submit_arch.sh does both.
# Skips prediction if its output already exists; pass FORCE=1 to redo it.

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
: "${DISEASE:?must be set explicitly, e.g. bsub -env 'all, DISEASE=edema' < <this script>}"
POLICY="${POLICY:-ignore}"
ARCH="${ARCH:-densenet121}"
RESULTS="${THESIS_RESULTS:-/work3/s251710/thesis_results}"

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"
echo "Start: $(date)"
echo "Disease: $DISEASE | policy: $POLICY | arch: $ARCH | results: $RESULTS"

source /work3/s251710/thesis_env/bin/activate || { echo "Env activation failed"; exit 1; }

PRED="$RESULTS/C0_final/multilabel_$POLICY/$DISEASE/C2_dataset_c0_$DISEASE.csv"

echo
echo "═══ stage 2: C0 predictions ═══"
if [[ -f "$PRED" && -z "$FORCE" ]]; then
    echo "already present, skipping: $PRED"
    echo "(set FORCE=1 to regenerate)"
else
    python -u "$FE/code/c0_final_predictions.py" \
        --disease "$DISEASE" --policy "$POLICY" --arch "$ARCH" \
        --batch-size 32 --num-workers 8
fi

echo
echo "═══ stage 4: build c2_data.csv ═══"
python -u "$FE/code/c2_build_dataset.py" --disease "$DISEASE"

echo
echo "Done: $(date)"
echo "Train C2 with:  --backbone final --disease $DISEASE"
