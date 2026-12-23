#!/bin/bash
#BSUB -J c2_derive
#BSUB -o /zhome/d0/a/221493/thesis/logs/c2_derive_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c2_derive_%J.err
#BSUB -q hpc
#BSUB -n 2
#BSUB -R "rusage[mem=4GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 1:00

# Stage 5e: read a smaller K off a larger-K run. Arithmetic only, no model runs.
#
#     DISEASE=effusion FROM_K=10 TO_K=5 bsub < final_experiment/jobs/c2_derive_k.sh
#
# Both ladders train on the nearest counterfactual and combine K by averaging the
# K predicted probabilities, so slot j's score is the same number at every K and
# mean(slots 0..4) IS the K=5 result. The trainers write those per-slot
# probabilities; this only averages a prefix of them.
#
# CHECK=1 compares against the cf_$TO_K results already on disk instead of
# writing. Run it with TO_K=1 once the K=10 pass is done: agreement proves the
# K sweep sits on the same folds and the same models as everything published.

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
: "${DISEASE:?must be set explicitly, e.g. bsub -env 'all, DISEASE=edema' < <this script>}"
FROM_K="${FROM_K:-10}"
TO_K="${TO_K:-5}"
KINDS="${KINDS:-attributes,images}"
CF_STRATEGY="${CF_STRATEGY:-correct_cf}"
CF_SOURCE="${CF_SOURCE:-knn}"
# See c2_folds.sh for what SUBSET does. It must match the arm whose
# results are being derived, or c2_derive_k.py looks in the wrong tree.
SUBSET="${SUBSET:-}"

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
echo "Disease: $DISEASE | K: $TO_K <- $FROM_K | kinds: $KINDS | check: ${CHECK:-0}"

source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

python -u "$FE/code/c2_derive_k.py" \
    --disease "$DISEASE" \
    --cf-source "$CF_SOURCE" \
    --cf-strategy "$CF_STRATEGY" \
    ${SUBSET:+--subset "$SUBSET"} \
    --from-k "$FROM_K" --to-k "$TO_K" \
    --kinds "$KINDS" \
    ${CHECK:+--check}

echo "Finished: $(date)"
