#!/bin/bash
#BSUB -J c2_arch_compare
#BSUB -o /zhome/d0/a/221493/thesis/logs/c2_arch_compare_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/c2_arch_compare_%J.err
#BSUB -q hpc
#BSUB -n 4
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 6:00

# Architecture-generalisation comparison, once every arch in submit_arch.sh is done.
# 5000 patient-level draws over 3 archs x 5 diseases, ~1h.
#
#     bsub < final_experiment/jobs/c2_arch_compare.sh
#     bsub -env "all, ARCHS=densenet121+vit_b_16" < final_experiment/jobs/c2_arch_compare.sh
#
# ARCHS is PLUS-separated (LSF rejects a comma inside -env). Writes
# /work3/s251710/thesis_results/C2_arch_compare/.

ARCHS="${ARCHS:-densenet121+vit_b_16+resnet50}"
mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"; echo "Archs: ${ARCHS//+/ }"

source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

python -u /zhome/d0/a/221493/thesis/final_experiment/code/c2_arch_compare.py \
    --archs ${ARCHS//+/ } --overwrite

echo "Finished: $(date)"
