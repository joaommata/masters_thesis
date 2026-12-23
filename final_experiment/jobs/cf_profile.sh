#!/bin/bash
#BSUB -J cf_prof
#BSUB -o /zhome/d0/a/221493/thesis/logs/cf_prof_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/cf_prof_%J.err
#BSUB -q gpuv100
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=32GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 0:20
set -u
source /work3/s251710/thesis_env/bin/activate || exit 1
python /tmp/claude-321493/-zhome-d0-a-221493-thesis/cc29e7d7-0356-4073-a2b3-f62f7490c2fb/scratchpad/prof.py
