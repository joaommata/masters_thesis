#!/bin/bash
#BSUB -J cf_sal_regen
#BSUB -o /zhome/d0/a/221493/thesis/logs/cf_sal_regen_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/cf_sal_regen_%J.err
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "rusage[mem=4GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 2:00
#
# Rewrite CF_levels/<disease>/saliency/ in the two-directional cam_pos/cam_neg
# format. cardiomegaly and consolidation are already converted; atelectasis was
# ~28% done when the run was interrupted.
#
# NOT a dependency of the C2 training pipeline: cf_levels_c0_predict.py computes
# its own Grad-CAMs from the exported PNGs, which is what the CNN actually sees.
# This directory only feeds the notebook figures.
#
#   bsub -env "all, DISEASE=atelectasis" < cf_sal_regen.sh
set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
: "${DISEASE:?must be set explicitly, e.g. bsub -env 'all, DISEASE=atelectasis' < <this script>}"
mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"; echo "Disease: $DISEASE"
source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }
python -u "$FE/code/cf_regen_saliency.py" --disease "$DISEASE"
echo "Finished: $(date)"
