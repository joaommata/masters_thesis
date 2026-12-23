#!/bin/bash
#BSUB -J c2_knn_sweep
#BSUB -o /zhome/d0/a/221493/thesis/logs/c2_knn_sweep_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c2_knn_sweep_%J.err
#BSUB -q gpul40s
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 6:00
#
# NOTE: rusage[mem=X] is PER SLOT on DTU HPC, so the reservation is X * (-n).

# KNN training-set-size sweep: attribute MLP (I+C+D by default) at N x K, against the
# diffusion K=1 reference. See code/c2_knn_size_sweep.py.
#
#     bsub -env "all, DISEASE=effusion, FOLD=0" < final_experiment/jobs/c2_knn_size_sweep.sh
#     bsub -env "all, DISEASE=effusion, MODE=diffusion" < final_experiment/jobs/c2_knn_size_sweep.sh
#     bsub -env "all, DISEASE=effusion, MODE=summarise" < final_experiment/jobs/c2_knn_size_sweep.sh
#
# -env is not optional: DTU esub.dcc forces `-env none` when the submitter passes
# none. Use submit_knn_size_sweep.sh rather than typing this.
# Every (fold, seed, N) writes its own json on completion and is skipped on a rerun,
# so a wall-clock kill loses at most the run in flight.

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
: "${DISEASE:?must be set explicitly, e.g. bsub -env 'all, DISEASE=edema, FOLD=0' < <this script>}"
MODE="${MODE:-knn}"
FOLD="${FOLD:-}"
SEEDS="${SEEDS:-5}"
K_MAX="${K_MAX:-20}"
# One config only: LSF rejects a comma inside a -env value.
CONFIGS="${CONFIGS:-I+C+D}"
OVERWRITE="${OVERWRITE:-}"

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
echo "Disease: $DISEASE | mode: $MODE | fold: ${FOLD:-all} | seeds: $SEEDS | k_max: $K_MAX | configs: $CONFIGS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

case $MODE in
    knn)       EXTRA=(${FOLD:+--folds "$FOLD"} --k-max "$K_MAX") ;;
    diffusion) EXTRA=(--diffusion-ref) ;;
    summarise) EXTRA=(--summarise) ;;
    *) echo "unknown MODE=$MODE (knn | diffusion | summarise)"; exit 1 ;;
esac

python -u "$FE/code/c2_knn_size_sweep.py" \
    --disease "$DISEASE" \
    --seeds "$SEEDS" \
    --configs "$CONFIGS" \
    "${EXTRA[@]}" \
    ${OVERWRITE:+--overwrite}

echo "Finished: $(date)"
