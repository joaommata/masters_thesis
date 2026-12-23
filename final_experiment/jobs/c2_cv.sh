#!/bin/bash
#BSUB -J c2_cv
#BSUB -o /zhome/d0/a/221493/thesis/logs/c2_cv_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c2_cv_%J.err
#BSUB -q hpc
#BSUB -n 8
#BSUB -R "rusage[mem=12GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 24:00

# C2 cross-validation on the final_experiment cohort.
#
#     DISEASE=effusion bsub < final_experiment/jobs/c2_cv.sh
#
# Nearest-opposite-neighbour counterfactuals, k=1, correct-matching:
#   query pred=1 -> nearest TN (train pred=0, correct=1)
#   query pred=0 -> nearest TP (train pred=1, correct=1)
# Routing uses the QUERY'S PREDICTION ONLY -- never its ground truth or its
# correctness -- so it is computable at test time. The CF pool is restricted to
# correctly-classified TRAIN rows, which is what --correct_cf means.
#
# Runs the FULL 16-config ladder by default (B1-B5, M1-M6, MCF1-MCF5), so every
# model has its baseline on identical folds. Set CONFIGS=B1,B2,... to restrict.
#
# Runtime note: CF matching is ~2.3h and happens ONCE PER FOLD, before any model
# is fit -- config count does not affect it. Only model fitting scales with the
# ladder, and MCF4/MCF5 (3,434 / 4,458 dims) dominate that. If the 24h wall is
# hit, nothing is lost: per-fold predictions and model .pkl files are written as
# each fold finishes, and every AUC is printed to the log.

set -e
: "${DISEASE:?must be set explicitly, e.g. bsub -env 'all, DISEASE=edema' < <this script>}"
CF_COUNT="${CF_COUNT:-1}"
CONFIGS="${CONFIGS:-}"   # empty = all 16

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"
echo "Start: $(date)"
echo "Disease: $DISEASE | cf_count: $CF_COUNT | strategy: correct_cf | distance: l1"
echo "Configs: ${CONFIGS:-ALL 16 (B1-B5, M1-M6, MCF1-MCF5)}"
echo ""

source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

python -u /zhome/d0/a/221493/thesis/code/c2/c2_cv_pipeline_new_split.py \
    --backbone final \
    --disease "$DISEASE" \
    --cf_count "$CF_COUNT" \
    --correct_cf \
    --distance l1 \
    ${CONFIGS:+--configs "$CONFIGS"}

echo "Finished: $(date)"
