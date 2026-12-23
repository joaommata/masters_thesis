#!/bin/bash
#BSUB -J c2_embed_img
#BSUB -o /zhome/d0/a/221493/thesis/logs/c2_embed_img_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c2_embed_img_%J.err
#BSUB -q gpul40s
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=4GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 2:00
#
# NOTE: rusage[mem=X] is PER SLOT on DTU HPC, so the reservation is X * (-n).

# Hidden-layer embeddings of the image C2 models: fold FOLD's published checkpoint
# run on that fold's held-out queries, nearest counterfactual only. No training.
# MODELS may be plus-separated (a comma inside -env starts the next variable).
#
#     bsub -env "all, DISEASE=cardiomegaly, CF_COUNT=10, MODELS=dual_sal" < final_experiment/jobs/c2_embed_images.sh

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
: "${DISEASE:?must be set explicitly, e.g. bsub -env 'all, DISEASE=edema' < <this script>}"
POLICY="${POLICY:-ignore}"
CF_SOURCE="${CF_SOURCE:-knn}"
CF_STRATEGY="${CF_STRATEGY:-correct_cf}"
CF_COUNT="${CF_COUNT:-10}"
FOLD="${FOLD:-4}"
MODELS="${MODELS:-dual_sal}"
MODELS="${MODELS//+/,}"

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
echo "Disease: $DISEASE | source: $CF_SOURCE/$CF_STRATEGY | K: $CF_COUNT | fold: $FOLD | models: $MODELS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

python -u "$FE/code/c2_embed_images.py" \
    --disease "$DISEASE" --policy "$POLICY" \
    --cf-source "$CF_SOURCE" \
    --cf-strategy "$CF_STRATEGY" \
    --cf-count "$CF_COUNT" \
    --fold "$FOLD" \
    --models "$MODELS"

echo "Finished: $(date)"
