#!/bin/bash
#BSUB -J c2_sal_attrs
#BSUB -o /zhome/d0/a/221493/thesis/logs/c2_sal_attrs_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c2_sal_attrs_%J.err
#BSUB -q hpc
#BSUB -n 8
#BSUB -R "rusage[mem=4GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 2:00
#
# Saliency attributes (image / CF / delta) of every query and its nearest CF, all
# five folds, from the Grad-CAMs + c1_region_masks.py output. CPU only.
# DISEASES may be plus-separated (a comma inside -env starts the next variable).
#
#     bsub -env "all, DISEASES=cardiomegaly+effusion" < final_experiment/jobs/c2_saliency_attributes.sh

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
DISEASES="${DISEASES:-atelectasis+cardiomegaly+consolidation+edema+effusion}"
CF_SOURCE="${CF_SOURCE:-knn}"
CF_STRATEGY="${CF_STRATEGY:-correct_cf}"
CF_COUNT="${CF_COUNT:-10}"

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

for D in ${DISEASES//+/ }; do
    python -u "$FE/code/c2_saliency_attributes.py" --disease "$D" \
        --cf-source "$CF_SOURCE" --cf-strategy "$CF_STRATEGY" --cf-count "$CF_COUNT"
done

echo "Finished: $(date)"
