#!/bin/bash
#BSUB -J cfs[1-4]
#BSUB -o /zhome/d0/a/221493/thesis/logs/cfs_%J_%I.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/cfs_%J_%I.err
#BSUB -q gpul40s
#BSUB -gpu "num=1"
#BSUB -n 4
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 24:00
#BSUB -wa 'USR1'
#BSUB -wt '15'

# Sharded graded-CF generation: an LSF job ARRAY, one shard per GPU.
#
#     DISEASE=atelectasis N=20000 bsub -env "all" < final_experiment/jobs/cf_shard.sh
#
# Change the array size in -J above (e.g. cfs[1-8]) to use more GPUs; the script
# reads LSB_JOBINDEX and the total from the range, so nothing else needs editing.
#
# Why sharding and not batching: profiling showed the UNet saturates by batch 4
# (2.0x at bs=16, and only 1.7x at bs=4), and two thirds of each step is the
# classifier's forward+backward, which batching does not help. Running N
# independent processes scales linearly instead.
#
# Each shard writes manifest_shard<k>of<N>.csv; merge with cf_merge_shards.py.

set -u

DISEASE=${DISEASE:-effusion}
N=${N:-20000}
N_SHARDS=${N_SHARDS:-4}
SHARD=$(( LSB_JOBINDEX - 1 ))          # LSF arrays are 1-based
ATTEMPT=${ATTEMPT:-1}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-6}

SCRIPT=/zhome/d0/a/221493/thesis/final_experiment/jobs/cf_shard_l40s.sh
PY=/zhome/d0/a/221493/thesis/final_experiment/code/cf_generate_levels.py
OUT=/work3/s251710/thesis_results/CF_levels/$DISEASE

mkdir -p /zhome/d0/a/221493/thesis/logs "$OUT"

# Per-SHARD lock, not per-disease: shards must be able to run concurrently, but
# a resubmitted shard must not collide with itself.
LOCK="$OUT/.lock_shard${SHARD}of${N_SHARDS}"
if ! mkdir "$LOCK" 2>/dev/null; then
    OWNER=$(cat "$LOCK/jobid" 2>/dev/null || echo unknown)
    if bjobs "$OWNER" 2>/dev/null | grep -qE '\b(RUN|PEND)\b'; then
        echo "Shard $SHARD already held by job $OWNER. Exiting."
        exit 0
    fi
    echo "Stale lock from $OWNER -- taking over."
fi
echo "${LSB_JOBID}[${LSB_JOBINDEX}]" > "$LOCK/jobid"
trap 'rm -rf "$LOCK"' EXIT

echo "Host: $(hostname)   Start: $(date)"
echo "disease=$DISEASE  n=$N  shard=$((SHARD+1))/$N_SHARDS  attempt=$ATTEMPT/$MAX_ATTEMPTS"
source /work3/s251710/thesis_env/bin/activate || { echo "env failed"; exit 1; }
nvidia-smi -L

# One shard of 5,000 images takes ~32h at 23.4 s/img, against a 24h wall limit,
# so a shard CANNOT finish in one job. On the wall warning it stops Python
# cleanly (the manifest is flushed every 25 images, so at most 25 are lost) and
# resubmits ITSELF for the same shard. Resume then skips everything already in
# that shard's manifest.
on_wall() {
    echo "[WALL] USR1 at $(date) -- stopping cleanly."
    kill -TERM "$PY_PID" 2>/dev/null
    wait "$PY_PID" 2>/dev/null
    if [ "$ATTEMPT" -lt "$MAX_ATTEMPTS" ]; then
        echo "Resubmitting shard $SHARD (attempt $((ATTEMPT + 1))/$MAX_ATTEMPTS)"
        # Release the lock before the resubmit so the new job can take it.
        rm -rf "$LOCK"
        trap - EXIT
        DISEASE=$DISEASE N=$N N_SHARDS=$N_SHARDS \
            ATTEMPT=$((ATTEMPT + 1)) MAX_ATTEMPTS=$MAX_ATTEMPTS \
            bsub -env "all" -J "cfs[$((SHARD + 1))]" < "$SCRIPT"
    else
        echo "Hit MAX_ATTEMPTS=$MAX_ATTEMPTS; not resubmitting."
    fi
    echo "End: $(date)"
    exit 0
}
trap on_wall USR1

python "$PY" --disease "$DISEASE" --n "$N" \
             --shard "$SHARD" --n-shards "$N_SHARDS" --flush-every 25 &
PY_PID=$!
wait "$PY_PID"
echo "Python exited $?"
echo "End: $(date)"
