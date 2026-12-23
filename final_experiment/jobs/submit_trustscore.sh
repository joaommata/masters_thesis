#!/bin/bash
# TrustScore baseline for all five diseases in parallel, then the Aim 2 comparison once every
# one has finished. From the LOGIN NODE -- this is a submitter, not a job; do not bsub it.
#
#     ./final_experiment/jobs/submit_trustscore.sh
#     EXTRA="--overwrite" ./final_experiment/jobs/submit_trustscore.sh
#
# The comparison also reads the ConfidNet outputs (summary table), so it additionally waits
# for any ConfidNet job (cn_*) still in the queue.

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
JOBS="$FE/jobs"
DISEASES=(effusion atelectasis cardiomegaly consolidation edema)

jobid() { grep -o 'Job <[0-9]*>' | head -1 | tr -dc '0-9'; }

# LSF rejects an empty assignment inside -env, so EXTRA is only passed when set.
extra_env=${EXTRA:+, EXTRA=$EXTRA}

deps=()
for d in "${DISEASES[@]}"; do
    id=$(bsub -J "ts_$d" -env "all, DISEASE=$d$extra_env" < "$JOBS/c2_trustscore.sh" | jobid)
    [[ -n $id ]] || { echo "submit failed for $d"; exit 1; }
    echo "$d: $id"
    deps+=("done($id)")
done
for id in $(bjobs -noheader -o jobid -J 'cn_*' 2>/dev/null | grep -E '^[0-9]+$'); do
    deps+=("ended($id)")
done

cond=$(IFS='&'; echo "${deps[*]}" | sed 's/&/ \&\& /g')
cmp=$(bsub -J ts_compare -q hpc -n 4 -R "rusage[mem=8GB]" -R "span[hosts=1]" -W 4:00 \
        -env all -w "$cond" \
        -o /zhome/d0/a/221493/thesis/logs/ts_compare_%J.out \
        -e /zhome/d0/a/221493/thesis/logs/ts_compare_%J.err \
        "source /work3/s251710/thesis_env/bin/activate && python -u $FE/code/c2_trustscore_compare.py --overwrite" \
        | jobid)
echo "compare: $cmp  (after: $cond)"
