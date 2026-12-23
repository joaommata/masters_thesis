#!/bin/bash
# SCCE baseline for all five diseases in parallel, then the Aim 2 comparison once every one has
# finished. From the LOGIN NODE -- this is a submitter, not a job; do not bsub it.
#
#     ./final_experiment/jobs/submit_scce.sh
#     EXTRA="--overwrite" ./final_experiment/jobs/submit_scce.sh
#
# The comparison's summary table spans every baseline (ConfidNet, TrustScore) and rewrites
# bootstrap_baselines_summary.csv as a superset, so it also waits for any ConfidNet / TrustScore
# job still queued (cn_*, ts_*), in particular ts_compare.

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
JOBS="$FE/jobs"
DISEASES=(effusion atelectasis cardiomegaly consolidation edema)

jobid() { grep -o 'Job <[0-9]*>' | head -1 | tr -dc '0-9'; }
# LSF rejects an empty assignment inside -env, so EXTRA is only passed when set.
extra_env=${EXTRA:+, EXTRA=$EXTRA}

deps=()
for d in "${DISEASES[@]}"; do
    id=$(bsub -J "scce_$d" -env "all, DISEASE=$d$extra_env" < "$JOBS/c2_scce.sh" | jobid)
    [[ -n $id ]] || { echo "submit failed for $d"; exit 1; }
    echo "$d: $id"
    deps+=("done($id)")
done
for id in $(bjobs -noheader -o "jobid job_name" 2>/dev/null | awk '$2 ~ /^(cn|ts)_/ {print $1}'); do
    deps+=("ended($id)")
done

cond=$(IFS='&'; echo "${deps[*]}" | sed 's/&/ \&\& /g')
cmp=$(bsub -J scce_compare -q hpc -n 4 -R "rusage[mem=8GB]" -R "span[hosts=1]" -W 4:00 \
        -env all -w "$cond" \
        -o /zhome/d0/a/221493/thesis/logs/scce_compare_%J.out \
        -e /zhome/d0/a/221493/thesis/logs/scce_compare_%J.err \
        "source /work3/s251710/thesis_env/bin/activate && python -u $FE/code/c2_scce_compare.py --overwrite" \
        | jobid)
[[ -n $cmp ]] || { echo "compare submit failed"; exit 1; }
echo "compare: $cmp  (after: $cond)"
