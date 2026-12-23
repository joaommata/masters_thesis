#!/bin/bash
#BSUB -J ck_nest
#BSUB -o /zhome/d0/a/221493/thesis/logs/ck_nest_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/ck_nest_%J.err
#BSUB -q hpc
#BSUB -n 4
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 2:00

# Prove the K=1 pairing every published result was built on is the prefix of the
# large-K pairing, for every disease.
#
#     bsub < final_experiment/jobs/check_nesting.sh
#
# Exact distance ties are allowed and counted, not waved through: in 461
# standardised dimensions two training images can be equidistant from a query,
# and scikit-learn breaks that tie differently at n_neighbors=1 than at 10.
# Every differing row has its distances recompared; a tie passes, anything else
# fails the disease.

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
DISEASES="${DISEASES:-effusion atelectasis cardiomegaly consolidation edema}"
BIG_K="${BIG_K:-10}"
SMALL_K="${SMALL_K:-1}"

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

failed=""
for d in $DISEASES; do
    echo; echo "######## $d: K=$SMALL_K vs K=$BIG_K ########"
    python -u "$FE/code/c2_folds.py" --disease "$d" --cf-count "$BIG_K" \
        --check-nesting "$SMALL_K" || failed="$failed $d"
done

echo; echo "Finished: $(date)"
if [[ -n "$failed" ]]; then echo "NESTING FAILED:$failed"; exit 1; fi
echo "All diseases: K=$SMALL_K is the K=$BIG_K prefix (ties aside)"
