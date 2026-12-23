#!/bin/bash
# run_local.sh -- the final C2 system for one task, without the LSF queue.
#
#     ./final_experiment/jobs/run_local.sh cardiomegaly
#     STEPS="attributes ensemble" ./final_experiment/jobs/run_local.sh effusion
#     CF_COUNT=1 CNN_MODEL=cf_sal ./final_experiment/jobs/run_local.sh edema
#
# Runs, in order, the same job scripts the cluster chain uses (submit_chain.sh),
# as plain bash: their #BSUB lines are comments outside LSF.
#
#   folds       c2_folds.sh       CV folds + counterfactual pairing   CPU, ~11.5 h at K=10
#   attributes  c2_attributes.sh  attribute MLP (ATTR_CONFIG)         GPU (or CPU), minutes
#   images      c2_images.sh      image CNN (CNN_MODEL)               GPU, hours per task
#   ensemble    c2_ensemble.sh    combine the two                     CPU, minutes
#
# Every step skips work already on disk (folds per fold, models per config), so
# with the backup unpacked into $THESIS_RESULTS only what is missing runs.
# OVERWRITE=1 retrains the attribute MLP; to retrain a CNN, delete its folder
# (images/<model>/) first. Output goes to
#   $THESIS_RESULTS/C2_final_results/<task>/knn_correct_cf/cf_<K>/
#
# Defaults are the paper's final system: retrieved counterfactuals, K=10,
# attribute MLP I+C+D, CNN dual_sal (I+C+Sal). Run configure.sh first.
#
# To score saved CNN checkpoints instead of training (the K=1 checkpoint IS the
# K=10 model; only evaluation uses all K):
#   EVAL_FROM=$THESIS_RESULTS/C2_final_results/<task>/knn_correct_cf/cf_1 \
#       STEPS=images ./final_experiment/jobs/run_local.sh <task>

set -euo pipefail
JOBS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DISEASE="${1:?usage: run_local.sh <atelectasis|cardiomegaly|consolidation|edema|effusion>}"
STEPS="${STEPS:-folds attributes images ensemble}"
CF_COUNT="${CF_COUNT:-10}"
ATTR_CONFIG="${ATTR_CONFIG:-I+C+D}"
CNN_MODEL="${CNN_MODEL:-dual_sal}"

export DISEASE CF_COUNT
export CF_SOURCE="${CF_SOURCE:-knn}" POLICY="${POLICY:-ignore}" TRAIN_K="${TRAIN_K:-1}"
[[ -n "${THESIS_RESULTS:-}" ]] && export THESIS_RESULTS
[[ -n "${THESIS_DATA:-}" ]] && export THESIS_DATA

echo "task=$DISEASE  K=$CF_COUNT  steps: $STEPS"
echo "attribute MLP=$ATTR_CONFIG  CNN=$CNN_MODEL  results=${THESIS_RESULTS:-<script default>}"
for step in $STEPS; do
    echo; echo "════ $step  ($(date '+%F %T')) ════"
    case "$step" in
        folds)      bash "$JOBS/c2_folds.sh" ;;
        attributes) CONFIGS="$ATTR_CONFIG" bash "$JOBS/c2_attributes.sh" ;;
        images)     MODELS="$CNN_MODEL" bash "$JOBS/c2_images.sh" ;;
        ensemble)   ATTR_MODEL="MLP_$ATTR_CONFIG" CNN_MODEL="$CNN_MODEL" \
                        bash "$JOBS/c2_ensemble.sh" ;;
        *) echo "unknown step '$step' (folds attributes images ensemble)"; exit 1 ;;
    esac
done
echo; echo "done ($(date '+%F %T'))"
