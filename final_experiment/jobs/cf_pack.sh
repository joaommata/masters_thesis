#!/bin/bash
#BSUB -o /zhome/d0/a/221493/thesis/logs/cfp_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/cfp_%J.err
#BSUB -q gpul40s
#BSUB -gpu "num=1:mode=shared"
#BSUB -n 4
#BSUB -R "rusage[mem=2GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 24:00
#BSUB -wa 'USR1'
#BSUB -wt '15'

# Several CF shards on ONE GPU, as HPC support suggested (ticket #42710).
#
#     TASKS="cardiomegaly:1 cardiomegaly:2" bsub -env "all" -J cfp_cardio12 \
#         < final_experiment/jobs/cf_pack.sh
#
# TASKS is a space-separated list of disease:shard (0-based, out of N_SHARDS).
# Each task is its own Python process, with its own per-shard lock and manifest,
# so a packed job and a single-shard job (cf_shard.sh) can never both run the same
# shard, and resume works exactly as before.
#
# The queue is chosen at submit time with `bsub -q`, which overrides the #BSUB -q
# above. gpul40s caps this user at 3 physical GPUs (blimits), so spreading across
# gpua40 / gpua10 / gpuv100 is the only way to run more shards at once. QUEUE is
# carried into the wall-clock resubmit below, or an A40 job would silently come
# back on the capped l40s queue.
#
# mode=shared is required: the cluster's default GPU mode is exclusive-process,
# which lets only ONE process use the card. Without it the second shard dies at
# startup with "CUDA-capable device(s) is/are busy or unavailable".
#
# Why this is safe to pack: one shard uses ~1 GB of GPU memory and ~60% of the SMs
# (support's measurement), and ~1.6 GB of host RAM (LSF's Max Memory). Two fit on
# any card we use. The old scripts asked for -n 4 x 16 GB = 64 GB each; this asks
# for 4 x 2 GB = 8 GB (the site requires >= 4 cores per GPU).

set -u

TASKS=${TASKS:?set TASKS="disease:shard ..."}
QUEUE=${QUEUE:-gpul40s}
N=${N:-20000}
N_SHARDS=${N_SHARDS:-4}
ATTEMPT=${ATTEMPT:-1}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-6}

SCRIPT=/zhome/d0/a/221493/thesis/final_experiment/jobs/cf_pack.sh
PY=/zhome/d0/a/221493/thesis/final_experiment/code/cf_generate_levels.py
ROOT=/work3/s251710/thesis_results/CF_levels

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)   Start: $(date)"
echo "tasks: $TASKS   attempt=$ATTEMPT/$MAX_ATTEMPTS   queue=$QUEUE   n=$N"
source /work3/s251710/thesis_env/bin/activate || { echo "env failed"; exit 1; }
nvidia-smi -L

PIDS=(); LOCKS=()
release_locks() { for l in "${LOCKS[@]:-}"; do [ -n "$l" ] && rm -rf "$l"; done; }
trap release_locks EXIT

for task in $TASKS; do
    DISEASE=${task%%:*}; SHARD=${task##*:}
    OUT=$ROOT/$DISEASE; mkdir -p "$OUT"
    LOCK="$OUT/.lock_shard${SHARD}of${N_SHARDS}"
    if ! mkdir "$LOCK" 2>/dev/null; then
        OWNER=$(cat "$LOCK/jobid" 2>/dev/null || echo unknown)
        if bjobs "$OWNER" 2>/dev/null | grep -qE '\b(RUN|PEND)\b'; then
            echo "[$task] already held by $OWNER -- skipping."
            continue
        fi
        echo "[$task] stale lock from $OWNER -- taking over."
    fi
    echo "$LSB_JOBID" > "$LOCK/jobid"
    LOCKS+=("$LOCK")
    python "$PY" --disease "$DISEASE" --n "$N" \
                 --shard "$SHARD" --n-shards "$N_SHARDS" --flush-every 25 \
                 > "/zhome/d0/a/221493/thesis/logs/cfp_${LSB_JOBID}_${DISEASE}_s${SHARD}.log" 2>&1 &
    PIDS+=($!)
    echo "[$task] started pid $!"
done

[ ${#PIDS[@]} -eq 0 ] && { echo "nothing to do"; exit 0; }

# Ctrl-C / kill must take the Python children down WITH this script. Background
# processes ignore SIGINT in a non-interactive shell, so without this a Ctrl-C
# ends the wrapper (releasing the locks) but leaves the shards generating --
# and a queued job then picks up the same shards with no lock to stop it.
# That happened on 2026-09-22: consolidation shard 0 ran twice.
stop_children() {
    echo "[STOP] $(date) -- stopping tasks"
    kill -TERM "${PIDS[@]}" 2>/dev/null
    wait "${PIDS[@]}" 2>/dev/null
    exit 130
}
trap stop_children INT TERM

on_wall() {
    echo "[WALL] USR1 at $(date) -- stopping all tasks cleanly."
    kill -TERM "${PIDS[@]}" 2>/dev/null
    wait "${PIDS[@]}" 2>/dev/null
    release_locks; trap - EXIT
    if [ "$ATTEMPT" -lt "$MAX_ATTEMPTS" ]; then
        echo "Resubmitting (attempt $((ATTEMPT + 1))/$MAX_ATTEMPTS)"
        TASKS="$TASKS" QUEUE=$QUEUE N=$N N_SHARDS=$N_SHARDS \
            ATTEMPT=$((ATTEMPT + 1)) MAX_ATTEMPTS=$MAX_ATTEMPTS \
            bsub -env "all" -q "$QUEUE" -J "${LSB_JOBNAME:-cfp}" < "$SCRIPT"
    else
        echo "Hit MAX_ATTEMPTS; not resubmitting."
    fi
    exit 0
}
trap on_wall USR1

wait "${PIDS[@]}"
echo "All tasks exited: $(date)"
