#!/bin/bash
#BSUB -J rd_batch
#BSUB -o /zhome/d0/a/221493/thesis/logs/rd_batch_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/rd_batch_%J.err
#BSUB -q gpuh100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=16GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 2:00

# Several diseases in ONE GPU allocation, sequentially.
#
#     DISEASES="atelectasis cardiomegaly consolidation edema" bsub < final_experiment/jobs/run_diseases_batch.sh
#
# Why this exists instead of N copies of run_disease.sh:
# C0 is a single 14-logit multi-label DenseNet121, and one pass over the ~105k
# images (3 splits) takes ~15 min WITH Grad-CAM. Four diseases is ~1h on one GPU.
# Asking for four separate 12h GPU reservations makes the work unschedulable on a
# queue where every running job holds its GPU for 4-15h; one 2h job backfills into
# gaps a 12h job can never use.
#
# Per-disease work that is NOT shared: the Grad-CAM (backprop of the target logit)
# and the tuned threshold. The embeddings and the other 13 label probabilities are
# recomputed each pass -- that redundancy is the price of not rewriting the script.
#
# Same semantics as run_disease.sh: skips a disease whose prediction CSV already
# exists, unless FORCE=1. One disease failing does not abort the rest.

FE=/zhome/d0/a/221493/thesis/final_experiment
DISEASES="${DISEASES:-atelectasis cardiomegaly consolidation edema}"
POLICY="${POLICY:-ignore}"
RESULTS="${THESIS_RESULTS:-/work3/s251710/thesis_results}"

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"
echo "Start: $(date)"
echo "Diseases: $DISEASES | policy: $POLICY"

source /work3/s251710/thesis_env/bin/activate || { echo "Env activation failed"; exit 1; }

failed=""
for DISEASE in $DISEASES; do
    echo
    echo "############ $DISEASE ############"
    (
        set -e
        PRED="$RESULTS/C0_final/multilabel_$POLICY/$DISEASE/C2_dataset_c0_$DISEASE.csv"

        echo "═══ stage 2: C0 predictions ═══"
        if [[ -f "$PRED" && -z "$FORCE" ]]; then
            echo "already present, skipping: $PRED"
            echo "(set FORCE=1 to regenerate)"
        else
            python -u "$FE/code/c0_final_predictions.py" \
                --disease "$DISEASE" --policy "$POLICY" \
                --batch-size 32 --num-workers 8
        fi

        echo
        echo "═══ stage 4: build c2_data.csv ═══"
        python -u "$FE/code/c2_build_dataset.py" --disease "$DISEASE" --policy "$POLICY"
    ) || { echo "!!! $DISEASE FAILED (continuing)"; failed="$failed $DISEASE"; }
    echo "-- $DISEASE done: $(date)"
done

echo
echo "Finished: $(date)"
if [[ -n "$failed" ]]; then
    echo "FAILED:$failed"
    exit 1
fi
echo "All diseases OK. Train C2 with:  --backbone final --disease <name>"
