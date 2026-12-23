#!/bin/bash
#BSUB -J cfl_cardiomegaly_a100
#BSUB -o /zhome/d0/a/221493/thesis/logs/cfl_cardiomegaly_a100_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/cfl_cardiomegaly_a100_%J.err
#BSUB -q gpua100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 24:00
#BSUB -wa 'USR1'
#BSUB -wt '15'

# Graded counterfactuals for cardiomegaly: 5000 images x 3 levels, soft targets.
# A v100 and an a100 copy are both queued; the lock lets the first one through
# and makes the other exit without touching the manifest.
#
#     bsub < final_experiment/jobs/cf_levels_cardiomegaly_a100.sh

set -u
SCRIPT=/zhome/d0/a/221493/thesis/final_experiment/jobs/cf_levels_cardiomegaly_a100.sh
PY=/zhome/d0/a/221493/thesis/final_experiment/code/cf_generate_levels.py
OUT=/work3/s251710/thesis_results/CF_levels/cardiomegaly
ATTEMPT_FILE="$OUT/.attempt"
MAX_ATTEMPTS=4

mkdir -p /zhome/d0/a/221493/thesis/logs "$OUT"
ATTEMPT=$(cat "$ATTEMPT_FILE" 2>/dev/null || echo 1)

LOCK="$OUT/.running.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
    OWNER=$(cat "$LOCK/jobid" 2>/dev/null || echo unknown)
    if bjobs "$OWNER" 2>/dev/null | grep -qE '\b(RUN|PEND)\b'; then
        echo "Job $OWNER already holds the lock for $OUT. Exiting."
        exit 0
    fi
    echo "Stale lock from job $OWNER -- taking it over."
fi
echo "$LSB_JOBID" > "$LOCK/jobid"
trap 'rm -rf "$LOCK"' EXIT

echo "Host: $(hostname)   Start: $(date)"
echo "Attempt $ATTEMPT of $MAX_ATTEMPTS (job $LSB_JOBID)"
source /work3/s251710/thesis_env/bin/activate || { echo "env failed"; exit 1; }
nvidia-smi -L

on_wall_warning() {
    echo "[WALL] USR1 at $(date) -- stopping cleanly."
    kill -TERM "$PY_PID" 2>/dev/null
    wait "$PY_PID" 2>/dev/null
    if [ "$ATTEMPT" -lt "$MAX_ATTEMPTS" ]; then
        echo $((ATTEMPT + 1)) > "$ATTEMPT_FILE"
        bsub < "$SCRIPT"
    fi
    echo "End: $(date)"
    exit 0
}
trap on_wall_warning USR1

python "$PY" --disease cardiomegaly --n 5000 --flush-every 25 &
PY_PID=$!
wait "$PY_PID"
STATUS=$?
echo "Python exited $STATUS"
[ "$STATUS" -eq 0 ] && rm -f "$ATTEMPT_FILE"
echo "End: $(date)"
exit "$STATUS"
