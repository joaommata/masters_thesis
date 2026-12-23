#!/bin/bash
#BSUB -J cf_lvl_ver
#BSUB -o /zhome/d0/a/221493/thesis/logs/cf_lvl_ver_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/cf_lvl_ver_%J.err
#BSUB -q gpuv100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 0:30

# Verify the reachability-based levels separate, at the config chosen from
# calibration.csv. 12 balanced images per disease, guided only.
set -u
echo "Host: $(hostname)  Start: $(date)"
source /work3/s251710/thesis_env/bin/activate || exit 1
PY=/zhome/d0/a/221493/thesis/final_experiment/code/cf_generate_levels.py

for D in cardiomegaly atelectasis; do
  echo ""; echo "######## $D ########"
  rm -rf /work3/s251710/thesis_results/CF_levels/_verify_$D
  python "$PY" --disease $D --n 12 --balanced --tau 100 --scale 50 \
      --levels reachable \
      --out /work3/s251710/thesis_results/CF_levels/_verify_$D
done
echo "End: $(date)"
