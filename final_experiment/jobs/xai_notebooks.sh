#!/bin/bash
#BSUB -J xai_nb
#BSUB -o /zhome/d0/a/221493/thesis/logs/xai_nb_%J.out
#BSUB -e /zhome/d0/a/221493/thesis/logs/xai_nb_%J.err
#BSUB -q gpul40s
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -W 8:00
#
# NOTE: rusage[mem=X] is PER SLOT on DTU HPC, so the reservation is X * (-n).

# Runs the explainability notebooks (attribute + saliency) for one disease. Each executed copy is
# written to figures/xai/<disease>/<notebook>_<disease>.ipynb; the notebooks themselves are not
# touched. Besides the figures, both write the group-profile CSVs that TABLES.ipynb Section 11 reads.
#
#   bsub -env "all, DISEASE=effusion" < jobs/xai_notebooks.sh
#   NOTEBOOKS=saliency_explainability limits it to one notebook (plus-separated for several).

DISEASE=${DISEASE:?set DISEASE via -env}
NOTEBOOKS=${NOTEBOOKS:-attribute_explainability+saliency_explainability}

source /work3/s251710/thesis_env/bin/activate
cd /zhome/d0/a/221493/thesis/final_experiment
export XAI_DISEASE=$DISEASE
echo "Start: $(date) | $DISEASE | $NOTEBOOKS"

status=0
for nb in ${NOTEBOOKS//+/ }; do
    echo "── $nb ($(date))"
    jupyter nbconvert --to notebook --execute "$nb.ipynb" --ExecutePreprocessor.timeout=-1 \
        --output-dir "figures/xai/$DISEASE" --output "${nb}_${DISEASE}.ipynb" || { echo "FAILED: $nb"; status=1; }
done
echo "Finished: $(date)"
exit $status
