#!/bin/bash
#BSUB -J c2_folds
#BSUB -o /zhome/d0/a/221493/thesis/logs/c2_folds_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c2_folds_%J.err
#BSUB -q hpc
#BSUB -n 8
#BSUB -R "rusage[mem=12GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 16:00
#
# NOTE: rusage[mem=X] is PER SLOT on DTU HPC, so the reservation is X * (-n).
# gpuv100 hosts top out at 377GB, so `-n 8` with mem=48GB asks 384GB and can
# never be scheduled -- that is what stalled the CNN jobs on 2026-09-07/08.
# Measured peak for the heaviest job in this pipeline is ~19GB TOTAL.

# Stage 5a: build + cache the CV folds and their CF pairing.
#
#     DISEASE=effusion bsub < final_experiment/jobs/c2_folds.sh
#
# CF matching is ~2.3h per fold, so ~11.5h for five. Run this ONCE per
# (disease, cf-source, K); both trainers then read the cache and neither pays
# the cost again. Folds already on disk are skipped, so a job killed at the
# wall can simply be resubmitted -- it resumes at the first missing fold.
#
# K > 1: cf_paths is nearest-first, so the K=5 pairing is the first five entries
# of the K=10 one. Pair the LARGEST K you intend to study, then take the smaller
# ones out of it in seconds:
#
#     DISEASE=effusion CF_COUNT=10 bsub < .../c2_folds.sh          # ~11.5h
#     DISEASE=effusion CF_COUNT=5  DERIVE=1 bsub < .../c2_folds.sh # seconds
#
# DERIVE=1 fails loudly if no larger-K pairing exists, rather than quietly
# spending eleven hours re-deriving something that is already on disk.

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

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
echo "Disease: $DISEASE | source: $CF_SOURCE/$CF_STRATEGY | K: $CF_COUNT"

source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

python -u "$FE/code/c2_folds.py" \
    --disease "$DISEASE" \
    --cf-source "$CF_SOURCE" \
    --cf-strategy "$CF_STRATEGY" \
    --cf-count "$CF_COUNT" \
    ${SUBSET:+--subset "$SUBSET"} \
    ${DERIVE:+--derive}

# Prove the K=1 pairing every current result was built on is exactly this
# pairing's prefix. Cheap, and it is the difference between "a K sweep" and
# "three runs that happen to share a directory name".
if [[ "$CF_COUNT" -gt 1 ]]; then
    python -u "$FE/code/c2_folds.py" \
        --disease "$DISEASE" \
        --cf-source "$CF_SOURCE" \
        --cf-strategy "$CF_STRATEGY" \
        --cf-count "$CF_COUNT" \
        ${SUBSET:+--subset "$SUBSET"} \
        --check-nesting 1 || echo "!! nesting check FAILED -- see above"
fi

echo "Finished: $(date)"
