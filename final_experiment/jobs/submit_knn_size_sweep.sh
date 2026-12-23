#!/bin/bash
# Submit the KNN training-set-size sweep: one job per (disease, fold), one diffusion
# reference job per disease, and a summarise job that waits for all of them.
# From the LOGIN NODE -- a submitter, not a job; do not bsub it.
#
#     ./final_experiment/jobs/submit_knn_size_sweep.sh                  # all five diseases
#     ./final_experiment/jobs/submit_knn_size_sweep.sh effusion edema

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
JOB="$FE/jobs/c2_knn_size_sweep.sh"

DISEASES=("$@")
if [[ ${#DISEASES[@]} -eq 0 ]]; then
    DISEASES=(effusion edema atelectasis cardiomegaly consolidation)
fi

jobid() { grep -o 'Job <[0-9]*>' | head -1 | tr -dc '0-9'; }

for d in "${DISEASES[@]}"; do
    ids=()
    for f in 0 1 2 3 4; do
        ids+=("$(bsub -J "ks_${d}_f$f" -env "all, DISEASE=$d, FOLD=$f" < "$JOB" | jobid)")
    done
    ids+=("$(bsub -J "ks_${d}_diff" -env "all, DISEASE=$d, MODE=diffusion" < "$JOB" | jobid)")
    dep=$(printf 'done(%s) && ' "${ids[@]}"); dep=${dep% && }
    sm=$(bsub -J "ks_${d}_sum" -env "all, DISEASE=$d, MODE=summarise" -w "$dep" \
            -W 1:00 < "$JOB" | jobid)
    echo "$d: folds ${ids[*]:0:5}  diffusion ${ids[5]}  summarise $sm"
done
