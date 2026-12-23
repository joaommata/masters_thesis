#!/bin/bash
#BSUB -J c2_images
#BSUB -o /zhome/d0/a/221493/thesis/logs/c2_images_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c2_images_%J.err
#BSUB -q gpul40s
#
# gpul40s, not gpuv100. Two reasons, both measured on 2026-09-24:
#   * HPC support (ticket #42710) gave s251710 a DEDICATED but CAPPED V100
#     allocation -- `blimits -u s251710` shows limit_v_s251 ngpus_phys 3/4. Four
#     V100s are reserved, and a fifth job waits on one of our OWN jobs finishing,
#     not on general contention. gpul40s carries no such cap, so it is capacity
#     ON TOP of the four rather than competition for them.
#   * gpul40s is far less contended: 50 pending / 102 running against gpuv100's
#     358 / 238.
# The environment is known-good on L40S (sm_89) -- the packed CF generation jobs
# that produced these counterfactuals ran there without a CUDA issue.
# Override per submission with `bsub -q gpuv100 < this script`, which beats the
# directive, to use the reserved V100s when they are free.
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 24:00
#
# NOTE: rusage[mem=X] is PER SLOT on DTU HPC, so the reservation is X * (-n).
# gpuv100 hosts top out at 377GB, so `-n 8` with mem=48GB asks 384GB and can
# never be scheduled -- that is what stalled the CNN jobs on 2026-09-07/08.
# Measured peak for the heaviest job in this pipeline is ~19GB TOTAL.

# Stage 5c: CNN models on the cached folds. Needs a GPU and the Grad-CAMs.
#
#     DISEASE=effusion MODELS=dual_sal,dual_sal_scalars \
#         bsub < final_experiment/jobs/c2_images.sh
#
# Reads the SAME cached folds as c2_attributes.sh, so the two ladders are
# comparable and either may run first. Saliency configs need
# C0_final/multilabel_<policy>/<disease>/gradcam to exist; the script checks
# and exits early with the reason if it does not.

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
: "${DISEASE:?must be set explicitly, e.g. bsub -env 'all, DISEASE=edema' < <this script>}"
POLICY="${POLICY:-ignore}"
CF_SOURCE="${CF_SOURCE:-knn}"
CF_STRATEGY="${CF_STRATEGY:-correct_cf}"
CF_COUNT="${CF_COUNT:-1}"
# SUBSET names a frozen path list under C2_final/<disease>/subsets/.
# It restricts the folds AND the CF pool to those rows, and appends
# _sub<name> to the source name, so a subset arm lands beside the
# full-set one instead of on top of it. Empty = the whole table.
SUBSET="${SUBSET:-}"
MODELS="${MODELS:-xi,xi_sal,cf,cf_sal,dual,dual_sal,dual_sal_scalars}"
# A list may arrive PLUS-separated: LSF parses a comma inside a `bsub -env`
# value as the start of the next variable and rejects the whole submission, so
# a submitter that has to pass several models through -env sends them as
# a+b+c. Normalise here, once, rather than at every call site.
MODELS="${MODELS//+/,}"
EPOCHS="${EPOCHS:-10}"
TRAIN_K="${TRAIN_K:-1}"   # CFs per sample while training; eval always uses all K

# EVAL_FROM: a results root whose checkpoints to score instead of training.
# Training never sees more than the nearest counterfactual, so a K=1 checkpoint
# already IS the K=10 model -- retraining would spend ~30 GPU-hours per disease
# arriving at the same weights. Set it to the cf_1 tree to turn a K sweep into
# an inference pass.
#
#   DISEASE=effusion CF_COUNT=10 \
#   EVAL_FROM=$THESIS_RESULTS/C2_final_results/effusion/knn_correct_cf/cf_1 \
#       bsub < final_experiment/jobs/c2_images.sh
EVAL_FROM="${EVAL_FROM:-}"

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
echo "Disease: $DISEASE | source: $CF_SOURCE/$CF_STRATEGY | K: $CF_COUNT"
echo "Models: $MODELS | train_k: $TRAIN_K | eval_from: ${EVAL_FROM:-<train from scratch>}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

python -u "$FE/code/c2_train_images.py" \
    --disease "$DISEASE" --policy "$POLICY" \
    --cf-source "$CF_SOURCE" \
    --cf-strategy "$CF_STRATEGY" \
    --cf-count "$CF_COUNT" \
    ${SUBSET:+--subset "$SUBSET"} \
    --models "$MODELS" \
    --train-k "$TRAIN_K" \
    ${EVAL_FROM:+--eval-from "$EVAL_FROM"} \
    --epochs "$EPOCHS"

echo "Finished: $(date)"
