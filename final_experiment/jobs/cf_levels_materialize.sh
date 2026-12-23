#!/bin/bash
#BSUB -J cf_mat
#BSUB -o /zhome/d0/a/221493/thesis/logs/cf_mat_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/cf_mat_%J.err
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=shared"
#BSUB -n 8
# mode=shared, not exclusive_process: HPC support (ticket #42710) asked for several
# tasks per GPU. This job is radiomics extraction -- I/O and CPU bound, ~1 shard/min
# -- so it never saturates a card, and holding one exclusively made consolidation
# queue 4.5h behind two idle-ish siblings on 2026-09-25.
#BSUB -R "rusage[mem=6GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 8:00
#
# Turn a CF_levels generation run into counterfactuals the C2 pipeline can
# train on. Four stages, in order, each resumable:
#
#   export  .npz -> one PNG per (query, level) under $THESIS_DATA, plus
#                   cf_index.csv, plus the FROZEN subset file both arms use
#   c0      prob + 1024-d embedding + two-directional Grad-CAM per PNG
#   attrs   the 454 C1 attributes per PNG (the slow one, ~0.24 s/image)
#   assemble cf_pairs.csv + c2_cf_table.parquet, with the schema assertions
#
# Usage
#   bsub -env "all, DISEASE=atelectasis" < cf_levels_materialize.sh
#   bsub -env "all, DISEASE=atelectasis, LEVELS=high" < cf_levels_materialize.sh
#   bsub -env "all, DISEASE=atelectasis, STAGES=attrs+assemble" < ...
#
# STAGES is PLUS-separated, not comma-separated: LSF parses a comma inside an
# -env value as the next variable and rejects the whole submission.
#
# -env is not optional: DTU's esub.dcc adds `-env none` when the submitter
# passes none, which wipes DISEASE and every job dies at the first line. That
# cost two days on the saliency retrain.
#
# LEVELS restricts the ATTRIBUTE and ASSEMBLE stages to some of low/mid/high.
# Export and C0 always cover all three, because they are cheap (~18 min and
# ~15 min per disease) and because a partial cf_index.csv would make the frozen
# subset depend on which stage ran last. Attributes are the expensive stage at
# ~0.24 s/image, so LEVELS=high gets the K=1 arm moving in ~80 min instead of
# waiting ~4 h for all three levels.

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
: "${DISEASE:?must be set explicitly, e.g. bsub -env 'all, DISEASE=atelectasis' < <this script>}"
LEVELS="${LEVELS:-}"
STAGES="${STAGES:-export+c0+attrs+assemble}"
SUBSET_NAME="${SUBSET_NAME:-20k}"
VERIFY="${VERIFY:-200}"

mkdir -p /zhome/d0/a/221493/thesis/logs
echo "Host: $(hostname)"; echo "Start: $(date)"
echo "Disease: $DISEASE | levels: ${LEVELS:-all} | stages: $STAGES"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

source /work3/s251710/thesis_env/bin/activate || { echo "Env failed"; exit 1; }

has() { [[ "+$STAGES+" == *"+$1+"* ]]; }
LV=${LEVELS:+--levels $LEVELS}

if has export; then
    echo; echo "════ export ════"
    python -u "$FE/code/cf_levels_export_images.py" \
        --disease "$DISEASE" --subset-name "$SUBSET_NAME"
fi

if has c0; then
    echo; echo "════ C0 ════"
    python -u "$FE/code/cf_levels_c0_predict.py" \
        --disease "$DISEASE" --verify-originals "$VERIFY"
fi

if has attrs; then
    echo; echo "════ attributes ════"
    python -u "$FE/code/cf_levels_c1_attributes.py" \
        --disease "$DISEASE" $LV
fi

if has assemble; then
    echo; echo "════ assemble ════"
    python -u "$FE/code/cf_levels_assemble.py" \
        --disease "$DISEASE" $LV
fi

echo; echo "Finished: $(date)"
