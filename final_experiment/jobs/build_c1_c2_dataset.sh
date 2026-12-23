#!/bin/bash
#BSUB -J c1_c2_subset
#BSUB -o /zhome/d0/a/221493/thesis/logs/c1_c2_subset_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c1_c2_subset_%J.err
#BSUB -q gpuv100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 12:00
#BSUB -wa 'USR1'
#BSUB -wt '15'

# Top up C1 attributes for the images in final_experiment/C2_dataset.csv that the
# March full-split run never reached (it stopped at a contiguous prefix of
# 163,504 / 191,010). Only C2_dataset needs attributes — C0 trains on pixels.
#
#     bsub < jobs/data_prep/build_c1_c2_dataset.sh
#
# Then assemble the joined table:
#     python final_experiment/code/c1_assemble_c2_attributes.py
#
# Self-resubmitting. LSF sends USR1 15 minutes before the 12h run limit (-wa/-wt).
# The handler stops Python with SIGTERM — which it catches, finishes the current
# batch and flushes, so no rows are lost — then resubmits only if work remains.
# Resubmission happens ONLY on that wall-limit path: a normal exit or a crash does
# not resubmit, so a job that fails instantly cannot spin. MAX_ATTEMPTS is a second
# belt on top of that.

set -u

SCRIPT=/zhome/d0/a/221493/thesis/jobs/data_prep/build_c1_c2_dataset.sh
BUILDER=/zhome/d0/a/221493/thesis/final_experiment/code/c1_build_attribute_vector_subset.py
STATE_DIR=/work3/s251710/thesis_results/C1_attributes/final_experiment
ATTEMPT_FILE="$STATE_DIR/.attempt"
MAX_ATTEMPTS=8

mkdir -p /zhome/d0/a/221493/thesis/logs "$STATE_DIR"

ATTEMPT=$(cat "$ATTEMPT_FILE" 2>/dev/null || echo 1)
echo "Host: $(hostname)"
echo "Start time: $(date)"
echo "Attempt $ATTEMPT of $MAX_ATTEMPTS (job $LSB_JOBID)"

source /work3/s251710/thesis_env/bin/activate || { echo "Env activation failed"; exit 1; }

resubmit_if_work_remains() {
    local remaining
    remaining=$(python "$BUILDER" --report-remaining 2>/dev/null | sed -n 's/^REMAINING=//p')
    echo "Remaining after this attempt: ${remaining:-unknown}"

    if [ -z "$remaining" ]; then
        echo "Could not determine remaining count — NOT resubmitting, check the log."
        return
    fi
    if [ "$remaining" -eq 0 ]; then
        echo "All images extracted. Not resubmitting."
        rm -f "$ATTEMPT_FILE"
        return
    fi
    if [ "$ATTEMPT" -ge "$MAX_ATTEMPTS" ]; then
        echo "Hit MAX_ATTEMPTS=$MAX_ATTEMPTS with $remaining left. Not resubmitting."
        return
    fi

    echo $((ATTEMPT + 1)) > "$ATTEMPT_FILE"
    echo "Resubmitting for attempt $((ATTEMPT + 1))..."
    bsub < "$SCRIPT"
}

on_wall_warning() {
    echo ""
    echo "[WALL] USR1 received at $(date) — run limit is near."
    kill -TERM "$PY_PID" 2>/dev/null
    wait "$PY_PID" 2>/dev/null
    echo "[WALL] Python stopped cleanly."
    resubmit_if_work_remains
    echo "End time: $(date)"
    exit 0
}
trap on_wall_warning USR1

python "$BUILDER" --batch-size 16 --num-workers 8 --flush-every 512 &
PY_PID=$!
wait "$PY_PID"
STATUS=$?

echo "Python exited with status $STATUS"
if [ "$STATUS" -eq 0 ]; then
    rm -f "$ATTEMPT_FILE"
fi
echo "End time: $(date)"
exit "$STATUS"
