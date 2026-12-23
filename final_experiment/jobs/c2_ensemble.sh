#!/bin/bash
#BSUB -J c2_ensemble
#BSUB -o /zhome/d0/a/221493/thesis/logs/c2_ensemble_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c2_ensemble_%J.err
#BSUB -q hpc
#BSUB -n 4
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 1:00

# Stage 5d: ensemble the attribute and CNN predictions.
#
#     DISEASE=effusion bsub < final_experiment/jobs/c2_ensemble.sh
#
# Needs both c2_train_attributes.py and c2_train_images.py to have finished for
# the same (disease, cf-source, K) -- it joins their per-fold prediction files.
# Minutes of CPU, hence the 1h wall: short jobs backfill into gaps that a 12h
# reservation can never use.

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
: "${DISEASE:?must be set explicitly, e.g. bsub -env 'all, DISEASE=edema' < <this script>}"
CF_SOURCE="${CF_SOURCE:-knn}"
CF_STRATEGY="${CF_STRATEGY:-correct_cf}"
CF_COUNT="${CF_COUNT:-1}"
# SUBSET names a frozen path list under C2_final/<disease>/subsets/.
# It restricts the folds AND the CF pool to those rows, and appends
# _sub<name> to the source name, so a subset arm lands beside the
# full-set one instead of on top of it. Empty = the whole table.
SUBSET="${SUBSET:-}"
METHOD="${METHOD:-all}"

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
echo "Disease: $DISEASE | source: $CF_SOURCE/$CF_STRATEGY | K: $CF_COUNT"

source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

python -u "$FE/code/c2_ensemble.py" \
    --disease "$DISEASE" \
    --cf-source "$CF_SOURCE" \
    --cf-strategy "$CF_STRATEGY" \
    --cf-count "$CF_COUNT" \
    ${SUBSET:+--subset "$SUBSET"} \
    --method "$METHOD" \
    ${ATTR_MODEL:+--attr-model "$ATTR_MODEL"} \
    ${CNN_MODEL:+--cnn-model "$CNN_MODEL"}

echo "Finished: $(date)"
