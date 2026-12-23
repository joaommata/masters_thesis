#!/bin/bash
#BSUB -J c2_confidnet
#BSUB -o /zhome/d0/a/221493/thesis/logs/c2_confidnet_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c2_confidnet_%J.err
#BSUB -q hpc
#BSUB -n 8
#BSUB -R "rusage[mem=4GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 12:00

# Aim 2 baseline: ConfidNet on C0's frozen embeddings, on the ensemble's folds. CPU only.
#
#     bsub -env "all, DISEASE=edema" < final_experiment/jobs/c2_confidnet.sh
#
# EXTRA passes flags through, e.g. EXTRA="--overwrite" or EXTRA="--epochs 2 --patience 1"
# for a smoke run. All five diseases: final_experiment/jobs/submit_confidnet.sh.

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
: "${DISEASE:?must be set explicitly, e.g. bsub -env 'all, DISEASE=edema' < <this script>}"
CF_SOURCE="${CF_SOURCE:-knn}"
CF_STRATEGY="${CF_STRATEGY:-correct_cf}"
CF_COUNT="${CF_COUNT:-10}"

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
echo "Disease: $DISEASE | folds of $CF_SOURCE/$CF_STRATEGY K=$CF_COUNT | extra: ${EXTRA:-}"

source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

python -u "$FE/code/c2_confidnet.py" \
    --disease "$DISEASE" \
    --cf-source "$CF_SOURCE" \
    --cf-strategy "$CF_STRATEGY" \
    --cf-count "$CF_COUNT" \
    --threads "${LSB_DJOB_NUMPROC:-8}" \
    ${EXTRA:-}

echo "Finished: $(date)"
