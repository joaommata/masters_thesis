#!/bin/bash
#BSUB -J cf_lvlA_atelectasis
#BSUB -o /zhome/d0/a/221493/thesis/logs/cf_lvlA_atelectasis_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/cf_lvlA_atelectasis_%J.err
#BSUB -q gpua100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 24:00
#BSUB -wa 'USR1'
#BSUB -wt '15'

# Graded diffusion counterfactuals for atelectasis: 5000 images, three levels each.
# Queue/GPU config copied from jobs/cf_generation/gen_diffusion_cf.sh, which is
# what the earlier diffusion runs used and what actually gets scheduled --
# gpua100 sits at ~15:1 pending:running, gpuv100 at ~4:1.
#
#     bsub < final_experiment/jobs/cf_levels_atelectasis_a100.sh
#
# Resumes from manifest.csv, so a wall-clock kill loses at most --flush-every
# images. Self-resubmits ONLY on the USR1 wall-limit path.

set -u
SCRIPT=/zhome/d0/a/221493/thesis/final_experiment/jobs/cf_levels_atelectasis_a100.sh
PY=/zhome/d0/a/221493/thesis/final_experiment/code/cf_generate_levels.py
OUT=/work3/s251710/thesis_results/CF_levels/atelectasis
ATTEMPT_FILE="$OUT/.attempt"
MAX_ATTEMPTS=4

mkdir -p /zhome/d0/a/221493/thesis/logs "$OUT"
ATTEMPT=$(cat "$ATTEMPT_FILE" 2>/dev/null || echo 1)

# Both a gpuv100 and a gpua100 copy of this job may be queued, whichever gets
# scheduled first. They share an output directory, so two of them running at
# once would interleave writes to manifest.csv. This lock lets the first one
# through and makes the loser exit cleanly without touching anything.
LOCK="$OUT/.running.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
    OWNER=$(cat "$LOCK/jobid" 2>/dev/null || echo unknown)
    if bjobs "$OWNER" 2>/dev/null | grep -qE '\b(RUN|PEND)\b'; then
        echo "Job $OWNER already holds the lock for $OUT and is alive. Exiting."
        exit 0
    fi
    echo "Stale lock from job $OWNER (no longer running) -- taking it over."
fi
echo "$LSB_JOBID" > "$LOCK/jobid"
# Release on every exit path, including the USR1 handler's.
trap 'rm -rf "$LOCK"' EXIT

echo "Host: $(hostname)   Start: $(date)"
echo "Attempt $ATTEMPT of $MAX_ATTEMPTS (job $LSB_JOBID)"
source /work3/s251710/thesis_env/bin/activate || { echo "env failed"; exit 1; }
nvidia-smi -L

on_wall_warning() {
    echo "[WALL] USR1 at $(date) — stopping Python cleanly."
    kill -TERM "$PY_PID" 2>/dev/null
    wait "$PY_PID" 2>/dev/null
    if [ "$ATTEMPT" -lt "$MAX_ATTEMPTS" ]; then
        echo $((ATTEMPT + 1)) > "$ATTEMPT_FILE"
        echo "Resubmitting (attempt $((ATTEMPT + 1)))..."
        bsub < "$SCRIPT"
    else
        echo "Hit MAX_ATTEMPTS. Not resubmitting."
    fi
    echo "End: $(date)"
    exit 0
}
trap on_wall_warning USR1

python "$PY" --disease atelectasis --n 5000 --tau 100 --scale 50 --flush-every 25 &
PY_PID=$!
wait "$PY_PID"
STATUS=$?
echo "Python exited with status $STATUS"
[ "$STATUS" -eq 0 ] && rm -f "$ATTEMPT_FILE"
echo "End: $(date)"
exit "$STATUS"
