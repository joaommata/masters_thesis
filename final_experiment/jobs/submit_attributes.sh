#!/bin/bash
# Retrain the attribute models (block ablation: I, C, D, I+C, I+C+D, no prob) on the
# full-table KNN arm and re-run the ensembles on top of them. From the LOGIN NODE --
# this is a submitter, not a job; do not bsub it.
#
#     ./final_experiment/jobs/submit_attributes.sh                     # all five diseases
#     ./final_experiment/jobs/submit_attributes.sh effusion edema
#
# Per disease:
#   at   c2_attributes.sh at K=10 (GPU). The MLP trains on the nearest CF only, so
#        this one run holds K=5 and K=1 as well --
#   dk   c2_derive_k.sh averages slots 0..4 / slot 0 into cf_5 / cf_1 (seconds)
#   en   c2_ensemble.sh at K=10, 5 and 1, each after its own attribute results.
#        The CNN side is read as it is on disk -- nothing is retrained there.
#
# The old B/M/MCF ladder results in cf_{1,5,10}/attributes are MOVED (not deleted)
# to attributes_ladder/ first, so the new run neither skips on their cv_summary.csv
# nor leaves stale files mixed in with its own.

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
JOBS="$FE/jobs"
RESULTS="${THESIS_RESULTS:-/work3/s251710/thesis_results}"
SOURCE=knn_correct_cf
MAX_K=10
DERIVE_KS="5 1"

DISEASES=("$@")
if [[ ${#DISEASES[@]} -eq 0 ]]; then
    DISEASES=(effusion atelectasis cardiomegaly consolidation edema)
fi

jobid() { grep -o 'Job <[0-9]*>' | head -1 | tr -dc '0-9'; }

# Move a pre-block-ablation attributes/ dir aside. A dir whose run_config.json
# already says "block ablation" is the new design and is left where it is.
archive_ladder() {
    local dir="$1/attributes"
    [[ -d "$dir" ]] || return 0
    grep -q "block ablation" "$dir/run_config.json" 2>/dev/null && return 0
    [[ -e "$1/attributes_ladder" ]] && { echo "!! $1/attributes_ladder exists -- move it by hand"; exit 1; }
    mv "$dir" "$1/attributes_ladder"
    echo "   moved $dir -> attributes_ladder"
}

for d in "${DISEASES[@]}"; do
    root="$RESULTS/C2_final_results/$d/$SOURCE"
    for k in $MAX_K $DERIVE_KS; do archive_ladder "$root/cf_$k"; done

    ENV="all, DISEASE=$d, CF_SOURCE=knn"
    at=$(bsub -J "at_${d}_k$MAX_K" -env "$ENV, CF_COUNT=$MAX_K" \
            < "$JOBS/c2_attributes.sh" | jobid)
    en=$(bsub -J "en_${d}_k$MAX_K" -env "$ENV, CF_COUNT=$MAX_K" -w "done($at)" \
            < "$JOBS/c2_ensemble.sh" | jobid)
    line="$d: attrs=$at  ens_k$MAX_K=$en"

    for k in $DERIVE_KS; do
        dk=$(bsub -J "dk_${d}_k$k" -env "all, DISEASE=$d, FROM_K=$MAX_K, TO_K=$k, KINDS=attributes" \
                -w "done($at)" < "$JOBS/c2_derive_k.sh" | jobid)
        en=$(bsub -J "en_${d}_k$k" -env "$ENV, CF_COUNT=$k" -w "done($dk)" \
                < "$JOBS/c2_ensemble.sh" | jobid)
        line="$line  derive_k$k=$dk  ens_k$k=$en"
    done
    echo "$line"
done

echo
echo "Then re-run bootstrapping.ipynb with RERUN = True."
