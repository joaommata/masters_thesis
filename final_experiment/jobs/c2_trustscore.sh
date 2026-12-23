#!/bin/bash
#BSUB -J c2_trustscore
#BSUB -o /zhome/d0/a/221493/thesis/logs/c2_trustscore_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c2_trustscore_%J.err
#BSUB -q hpc
#BSUB -n 8
#BSUB -R "rusage[mem=4GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 12:00

# Aim 2 baseline: TrustScore on C0's frozen embeddings, on the ensemble's folds. CPU only.
#
#     bsub -env "all, DISEASE=edema" < final_experiment/jobs/c2_trustscore.sh
#
# EXTRA passes flags through, e.g. EXTRA="--overwrite". All five diseases:
# final_experiment/jobs/submit_trustscore.sh.

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
: "${DISEASE:?must be set explicitly, e.g. bsub -env 'all, DISEASE=edema' < <this script>}"
CF_SOURCE="${CF_SOURCE:-knn}"
CF_STRATEGY="${CF_STRATEGY:-correct_cf}"
CF_COUNT="${CF_COUNT:-10}"
NT="${LSB_DJOB_NUMPROC:-8}"
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
echo "Disease: $DISEASE | folds of $CF_SOURCE/$CF_STRATEGY K=$CF_COUNT | threads $NT | extra: ${EXTRA:-}"

source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

python -u "$FE/code/c2_trustscore.py" \
    --disease "$DISEASE" \
    --cf-source "$CF_SOURCE" \
    --cf-strategy "$CF_STRATEGY" \
    --cf-count "$CF_COUNT" \
    ${EXTRA:-}

echo "Finished: $(date)"
