#!/bin/bash
#BSUB -J c2_traj
#BSUB -o /zhome/d0/a/221493/thesis/logs/c2_traj_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c2_traj_%J.err
#BSUB -q gpul40s
#BSUB -gpu "num=1"
#BSUB -n 4
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 12:00
#
# Trajectory C2 models (c2_train_trajectory.py) for every disease: the prob-free MLP on
# each fingerprint block + ALL, and the 1D CNN and bidirectional GRU on the whole
# trajectory. K=1 and K=3 come from the same fit. rusage mem is PER SLOT (32GB total).
#
#     bsub -env "all" < final_experiment/jobs/c2_trajectory.sh
#     bsub -env "all, OVERWRITE=1" < final_experiment/jobs/c2_trajectory.sh   # redo finished diseases
#     bsub -env "all, DISEASES=cardiomegaly" < final_experiment/jobs/c2_trajectory.sh
#
# -env is needed: DTU esub.dcc forces `-env none` otherwise, which drops these variables.
# Diseases run one after another inside the script; one failing does not stop the others.

set -o pipefail
FE=/zhome/d0/a/221493/thesis/final_experiment
mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

python -u "$FE/code/c2_train_trajectory.py" \
    ${DISEASES:+--diseases $DISEASES} \
    ${OVERWRITE:+--overwrite}

echo "End: $(date)"
