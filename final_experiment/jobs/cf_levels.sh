#!/bin/bash
#BSUB -J cf_levels
#BSUB -o /zhome/d0/a/221493/thesis/logs/cf_levels_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/cf_levels_%J.err
#BSUB -q gpuv100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 24:00
#BSUB -wa 'USR1'
#BSUB -wt '15'

# Graded diffusion counterfactuals for one disease.
#
#     DISEASE=cardiomegaly N=10000 bsub -env "all" < final_experiment/jobs/cf_levels.sh
#
# Self-resubmitting on the wall-clock path only. The script writes manifest.csv
# every --flush-every images and skips anything already in it, so a resubmit
# picks up where the last attempt stopped. A crash or a clean exit does NOT
# resubmit, so a job that fails instantly cannot spin.

set -u

DISEASE=${DISEASE:-cardiomegaly}
N=${N:-10000}
TAU=${TAU:-50}
MODE=${MODE:-FastDiME-woM}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-4}

SCRIPT=/zhome/d0/a/221493/thesis/final_experiment/jobs/cf_levels.sh
PY=/zhome/d0/a/221493/thesis/final_experiment/code/cf_generate_levels.py
OUT=/work3/s251710/thesis_results/CF_levels/$DISEASE
ATTEMPT_FILE="$OUT/.attempt"

mkdir -p /zhome/d0/a/221493/thesis/logs "$OUT"
ATTEMPT=$(cat "$ATTEMPT_FILE" 2>/dev/null || echo 1)

echo "Host: $(hostname)   Start: $(date)"
echo "disease=$DISEASE  n=$N  tau=$TAU  mode=$MODE"
echo "Attempt $ATTEMPT of $MAX_ATTEMPTS (job $LSB_JOBID)"

source /work3/s251710/thesis_env/bin/activate || { echo "env failed"; exit 1; }
nvidia-smi -L

resubmit() {
    if [ "$ATTEMPT" -ge "$MAX_ATTEMPTS" ]; then
        echo "Hit MAX_ATTEMPTS=$MAX_ATTEMPTS. Not resubmitting."
        return
    fi
    echo $((ATTEMPT + 1)) > "$ATTEMPT_FILE"
    echo "Resubmitting for attempt $((ATTEMPT + 1))..."
    DISEASE=$DISEASE N=$N TAU=$TAU MODE=$MODE bsub -env "all" < "$SCRIPT"
}

on_wall_warning() {
    echo ""
    echo "[WALL] USR1 at $(date) — run limit near. Stopping Python cleanly."
    kill -TERM "$PY_PID" 2>/dev/null
    wait "$PY_PID" 2>/dev/null
    resubmit
    echo "End: $(date)"
    exit 0
}
trap on_wall_warning USR1

python "$PY" --disease "$DISEASE" --n "$N" --tau "$TAU" --mode "$MODE" \
             --flush-every 25 &
PY_PID=$!
wait "$PY_PID"
STATUS=$?

echo "Python exited with status $STATUS"
[ "$STATUS" -eq 0 ] && rm -f "$ATTEMPT_FILE"
echo "End: $(date)"
exit "$STATUS"
