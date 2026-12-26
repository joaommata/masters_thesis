#!/bin/bash
#BSUB -J c2_attrs
#BSUB -o /zhome/d0/a/221493/thesis/logs/c2_attrs_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c2_attrs_%J.err
#BSUB -q gpul40s
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 6:00
#
# NOTE: rusage[mem=X] is PER SLOT on DTU HPC, so the reservation is X * (-n).

# Stage 5b: the block-ablation attribute MLPs (I, C, D, I+C, I+C+D, no prob) on
# the cached folds. torch, on the GPU.
#
#     bsub -env "all, DISEASE=effusion, CF_COUNT=10" < final_experiment/jobs/c2_attributes.sh
#     bsub -env "all, DISEASE=effusion, CF_COUNT=10, WITH_PROB=1" < final_experiment/jobs/c2_attributes.sh
#
# -env is not optional: DTU esub.dcc forces `-env none` when the submitter passes
# none. Use submit_attributes.sh / submit_attributes_20k.sh rather than typing this.
#
# Builds the folds first if they are not cached, which costs ~11.5h -- run
# c2_folds.sh first (or chain with -w "done(<folds job>)").
# Per-fold predictions are written as each fold finishes, so a wall-clock kill
# still leaves usable results.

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
# Comma-separated subset of I,C,D,I+C,I+C+D. Empty = all five. LSF rejects a comma
# inside a -env value, so a multi-config subset only works for a single config via -env.
CONFIGS="${CONFIGS:-}"
OVERWRITE="${OVERWRITE:-}"
# WITH_PROB=1: train I+C+D+P (ablation winner + the dual_sal_scalars C0 scalars) into
# attributes_prob/ instead of the probability-free ablation.
WITH_PROB="${WITH_PROB:-}"
# NO_EMB=1: the same configs without C0's embedding, into attributes_noemb/.
NO_EMB="${NO_EMB:-}"

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
echo "Disease: $DISEASE | source: $CF_SOURCE/$CF_STRATEGY${SUBSET:+/sub$SUBSET} | K: $CF_COUNT"
if [[ -n "$WITH_PROB" ]]; then DEFAULT_CONFIGS="I+C+D+P"
elif [[ -n "$NO_EMB" ]]; then DEFAULT_CONFIGS="I,C,D,I+C,I+C+D,S,I+S,I+C+D+S,I+Q,I+C+D+Q"
else DEFAULT_CONFIGS="I,C,D,I+C,I+C+D"; fi
echo "Configs: ${CONFIGS:-$DEFAULT_CONFIGS} | with prob: ${WITH_PROB:-no} | no emb: ${NO_EMB:-no} | overwrite: ${OVERWRITE:-no}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

python -u "$FE/code/c2_train_attributes.py" \
    --disease "$DISEASE" \
    --cf-source "$CF_SOURCE" \
    --cf-strategy "$CF_STRATEGY" \
    --cf-count "$CF_COUNT" \
    ${SUBSET:+--subset "$SUBSET"} \
    ${CONFIGS:+--configs "$CONFIGS"} \
    ${WITH_PROB:+--with-prob} \
    ${NO_EMB:+--no-emb} \
    ${OVERWRITE:+--overwrite}

echo "Finished: $(date)"
