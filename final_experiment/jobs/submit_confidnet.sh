#!/bin/bash
# ConfidNet baseline for all five diseases in parallel, then the Aim 2 comparison once every
# one has finished. From the LOGIN NODE -- this is a submitter, not a job; do not bsub it.
#
#     ./final_experiment/jobs/submit_confidnet.sh
#     EXTRA="--overwrite" ./final_experiment/jobs/submit_confidnet.sh
#
# The comparison replays the saved bootstrap draws (bootstrap_meta.json / replicates.csv),
# which span all five diseases, so it waits for all of them.

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
JOBS="$FE/jobs"
DISEASES=(effusion atelectasis cardiomegaly consolidation edema)

jobid() { grep -o 'Job <[0-9]*>' | head -1 | tr -dc '0-9'; }

deps=()
for d in "${DISEASES[@]}"; do
    id=$(bsub -J "cn_$d" -env "all, DISEASE=$d, EXTRA=${EXTRA:-}" < "$JOBS/c2_confidnet.sh" | jobid)
    echo "$d: $id"
    deps+=("done($id)")
done

cond=$(IFS='&'; echo "${deps[*]}" | sed 's/&/ \&\& /g')
cmp=$(bsub -J cn_compare -q hpc -n 4 -R "rusage[mem=8GB]" -R "span[hosts=1]" -W 2:00 \
        -env all -w "$cond" \
        -o /zhome/d0/a/221493/thesis/logs/cn_compare_%J.out \
        -e /zhome/d0/a/221493/thesis/logs/cn_compare_%J.err \
        "source /work3/s251710/thesis_env/bin/activate && python -u $FE/code/c2_confidnet_compare.py --overwrite" \
        | jobid)
echo "compare: $cmp  (after all five)"
