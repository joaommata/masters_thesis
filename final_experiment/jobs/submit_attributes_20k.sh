#!/bin/bash
# Retrain the attribute models (block ablation: I, C, D, I+C, I+C+D, no prob) on the
# 20k-subset arms used for the KNN vs diffusion comparison, at K=1 and K=3.
# From the LOGIN NODE -- a submitter, not a job; do not bsub it.
#
#     ./final_experiment/jobs/submit_attributes_20k.sh                 # the three diseases
#     ARMS="diffusion" KS="3" ./final_experiment/jobs/submit_attributes_20k.sh atelectasis
#
# One c2_attributes.sh job per (arm, K, disease). K=1 and K=3 are trained separately
# rather than derived: these runs are small, and it keeps each K's results on its own
# pairing. Where that arm/K already has CNN results, the ensemble is re-run after it.
#
# The old B/M/MCF ladder results are MOVED (not deleted) to attributes_ladder/ first.
# This replaces c2_mlp_best.sh / c2_mlp_balanced.py (MLP + HGB on the old ladder).

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
JOBS="$FE/jobs"
RESULTS="${THESIS_RESULTS:-/work3/s251710/thesis_results}"
SUBSET="${SUBSET:-20k}"
ARMS="${ARMS:-knn diffusion}"
KS="${KS:-1 3}"

DISEASES=("$@")
if [[ ${#DISEASES[@]} -eq 0 ]]; then
    DISEASES=(atelectasis cardiomegaly consolidation)
fi

jobid() { grep -o 'Job <[0-9]*>' | head -1 | tr -dc '0-9'; }

archive_ladder() {
    local dir="$1/attributes"
    [[ -d "$dir" ]] || return 0
    grep -q "block ablation" "$dir/run_config.json" 2>/dev/null && return 0
    [[ -e "$1/attributes_ladder" ]] && { echo "!! $1/attributes_ladder exists -- move it by hand"; exit 1; }
    mv "$dir" "$1/attributes_ladder"
    echo "   moved $dir -> attributes_ladder"
}

for d in "${DISEASES[@]}"; do
    for src in $ARMS; do
        case $src in
            knn)       name=knn_correct_cf_sub$SUBSET ;;
            diffusion) name=diffusion_hml_sub$SUBSET ;;
            *) echo "!! unknown arm $src"; exit 1 ;;
        esac
        for k in $KS; do
            root="$RESULTS/C2_final_results/$d/$name/cf_$k"
            archive_ladder "$root"
            ENV="all, DISEASE=$d, CF_SOURCE=$src, SUBSET=$SUBSET, CF_COUNT=$k"
            at=$(bsub -J "at_${d}_${src:0:1}${SUBSET}_k$k" -env "$ENV" \
                    < "$JOBS/c2_attributes.sh" | jobid)
            line="$d $name K=$k: attrs=$at"
            if [[ -d "$root/images" ]]; then
                en=$(bsub -J "en_${d}_${src:0:1}${SUBSET}_k$k" -env "$ENV" -w "done($at)" \
                        < "$JOBS/c2_ensemble.sh" | jobid)
                line="$line  ensemble=$en"
            else
                line="$line  (no CNN results -> no ensemble)"
            fi
            echo "$line"
        done
    done
done
