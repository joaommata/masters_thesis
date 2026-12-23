#!/bin/bash
# The attribute chain of submit_attributes.sh / submit_attributes_20k.sh, run in the
# foreground on an interactive GPU node instead of through the queue.
#
#     a100sh        # or voltash / sxm2sh -- then, on that node:
#     ./final_experiment/jobs/run_attributes_interactive.sh knn cardiomegaly consolidation edema
#     ./final_experiment/jobs/run_attributes_interactive.sh 20k
#     ./final_experiment/jobs/run_attributes_interactive.sh 20k atelectasis
#
#   knn  full-table KNN arm: train K=10, derive K=5 and K=1, ensembles at 10, 5, 1
#        (default diseases: all five)
#   20k  knn + diffusion 20k arms at K=1 and K=3, ensemble where CNN results exist
#        (default diseases: atelectasis cardiomegaly consolidation edema; a missing
#        pairing, e.g. edema K=3, is skipped)
#
# A disease whose cv_summary.csv already exists is not retrained (the trainer skips it),
# so rerunning after an interruption picks up where it stopped. A failure is reported
# and the loop carries on. Run inside tmux/screen: the whole thing takes a while.
# Log: /zhome/d0/a/221493/thesis/logs/attrs_interactive_<arm>_<date>.log

ARM="${1:?first argument: knn or 20k}"; shift
FE=/zhome/d0/a/221493/thesis/final_experiment
C="$FE/code"
FOLDS="${THESIS_RESULTS:-/work3/s251710/thesis_results}/C2_final_folds"
RES="${THESIS_RESULTS:-/work3/s251710/thesis_results}/C2_final_results"
LOG=/zhome/d0/a/221493/thesis/logs/attrs_interactive_${ARM}_$(date +%Y%m%d_%H%M).log
source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
echo "log: $LOG"

failed=()
step() {   # step <label> <command...>
    echo -e "\n######## $1  ($(date +%H:%M))" | tee -a "$LOG"
    shift
    python -u "$@" 2>&1 | tee -a "$LOG"
    [[ ${PIPESTATUS[0]} -eq 0 ]] || failed+=("$*")
}

if [[ $ARM == knn ]]; then
    DISEASES=("$@"); [[ ${#DISEASES[@]} -gt 0 ]] || DISEASES=(effusion atelectasis cardiomegaly consolidation edema)
    for d in "${DISEASES[@]}"; do
        step "$d knn K=10 train" "$C/c2_train_attributes.py" --disease "$d" --cf-count 10
        for k in 5 1; do
            step "$d knn derive K=$k" "$C/c2_derive_k.py" --disease "$d" --from-k 10 --to-k "$k" --kinds attributes
        done
        for k in 10 5 1; do
            step "$d knn ensemble K=$k" "$C/c2_ensemble.py" --disease "$d" --cf-count "$k"
        done
    done
elif [[ $ARM == 20k ]]; then
    DISEASES=("$@"); [[ ${#DISEASES[@]} -gt 0 ]] || DISEASES=(atelectasis cardiomegaly consolidation edema)
    for d in "${DISEASES[@]}"; do
        for src in knn diffusion; do
            [[ $src == knn ]] && name=knn_correct_cf_sub20k || name=diffusion_hml_sub20k
            for k in 1 3; do
                if [[ ! -d "$FOLDS/$d/$name/cf_$k" ]]; then
                    echo "-- $d $name K=$k: no pairing, skipped" | tee -a "$LOG"; continue
                fi
                step "$d $name K=$k train" "$C/c2_train_attributes.py" --disease "$d" \
                    --cf-source "$src" --subset 20k --cf-count "$k"
                if [[ -d "$RES/$d/$name/cf_$k/images" ]]; then
                    step "$d $name K=$k ensemble" "$C/c2_ensemble.py" --disease "$d" \
                        --cf-source "$src" --subset 20k --cf-count "$k"
                fi
            done
        done
    done
else
    echo "unknown arm $ARM (knn or 20k)"; exit 1
fi

echo -e "\nfinished $(date)" | tee -a "$LOG"
if [[ ${#failed[@]} -gt 0 ]]; then
    printf 'FAILED:\n'; printf '  %s\n' "${failed[@]}"; exit 1
fi
