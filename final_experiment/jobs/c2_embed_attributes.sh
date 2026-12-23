#!/bin/bash
#BSUB -J c2_embed
#BSUB -o /zhome/d0/a/221493/thesis/logs/c2_embed_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c2_embed_%J.err
#BSUB -q gpul40s
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 2:00
#
# NOTE: rusage[mem=X] is PER SLOT on DTU HPC, so the reservation is X * (-n).

# Hidden-layer embeddings of the attribute C2 MLP (I+C+D, full and attrs-only),
# fit on folds != FOLD and evaluated on FOLD's held-out queries.
#
#     bsub -env "all, DISEASE=cardiomegaly, CF_COUNT=10" < final_experiment/jobs/c2_embed_attributes.sh
#     bsub -env "all, DISEASE=cardiomegaly, CF_SOURCE=diffusion, SUBSET=20k, CF_COUNT=1" < final_experiment/jobs/c2_embed_attributes.sh

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
: "${DISEASE:?must be set explicitly, e.g. bsub -env 'all, DISEASE=edema' < <this script>}"
CF_SOURCE="${CF_SOURCE:-knn}"
CF_STRATEGY="${CF_STRATEGY:-correct_cf}"
CF_COUNT="${CF_COUNT:-10}"
SUBSET="${SUBSET:-}"          # e.g. 20k for diffusion_hml_sub20k
FOLD="${FOLD:-4}"

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
echo "Disease: $DISEASE | source: $CF_SOURCE/$CF_STRATEGY | subset: ${SUBSET:-none} | K: $CF_COUNT | fold: $FOLD"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

python -u "$FE/code/c2_embed_attributes.py" \
    --disease "$DISEASE" \
    --cf-source "$CF_SOURCE" \
    --cf-strategy "$CF_STRATEGY" \
    --cf-count "$CF_COUNT" \
    --subset "$SUBSET" \
    --fold "$FOLD"

echo "Finished: $(date)"
