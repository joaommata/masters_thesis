#!/bin/bash
# Submit the full C2 chain (folds -> attributes + images -> ensemble) for one or
# more diseases, from the LOGIN NODE. This is a submitter, not a job -- do not
# bsub it.
#
#     ./final_experiment/jobs/submit_chain.sh atelectasis cardiomegaly
#     ./final_experiment/jobs/submit_chain.sh                  # all four defaults
#     CF_COUNT=5 ./final_experiment/jobs/submit_chain.sh effusion
#
# CF_COUNT (default 1) is the number of counterfactuals per query. It is part of
# every output path, so K=1 and K=5 chains never collide -- but it is also part
# of the JOB NAMES here, because two chains for the same disease at different K
# are otherwise indistinguishable in bjobs, and a -w dependency that matches the
# wrong one silently reorders the pipeline.
#
# For K > 1 the folds job SLICES an existing larger-K pairing when one is on disk
# (seconds) and runs the full neighbour search otherwise (~11.5h). So the cheap
# order is: pair the largest K first, then submit the smaller ones.
#
#     CF_COUNT=10 ./final_experiment/jobs/submit_chain.sh effusion
#     CF_COUNT=5  ./final_experiment/jobs/submit_chain.sh effusion   # derives
#
# Why this exists instead of a typed loop:
#
# On 2026-09-07 twenty jobs were submitted by hand with the disease set as a
# plain shell variable. `-J "at_$d"` expanded in the submitting shell, so every
# job was NAMED correctly -- but the variable was never exported, so `$DISEASE`
# was absent from the job environment on the compute node and all seven job
# scripts fell back to their `${DISEASE:-effusion}` default. Five chains ran
# effusion. Roughly 19h of CPU produced one disease's results four times over.
#
# Two things here prevent a repeat:
#   1. `-env "all, DISEASE=$d"` puts the value in the job record explicitly
#      rather than relying on the submitting shell's environment. The `all,`
#      prefix is required -- without it LSF replaces the whole environment.
#   2. The job scripts now fail on an unset DISEASE instead of defaulting, so
#      a mistake here dies in one second instead of running for five hours.
#
# Chain shape per disease: folds must finish first (it builds the cached
# pairings both trainers read); attributes and images then run in parallel on
# different queues; the ensemble waits for both.

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
JOBS="$FE/jobs"
RESULTS="${THESIS_RESULTS:-/work3/s251710/thesis_results}"
POLICY="${POLICY:-ignore}"
CF_COUNT="${CF_COUNT:-1}"
TRAIN_K="${TRAIN_K:-1}"

# CF_SOURCE / SUBSET select the ARM. Both are part of src.name and therefore of
# every output path, so two arms never collide -- and both are in the job tag
# below, because a -w dependency that matched the other arm's job would reorder
# the pipeline silently.
#
#     CF_SOURCE=diffusion SUBSET=20k ./submit_chain.sh atelectasis
#     CF_SOURCE=knn       SUBSET=20k ./submit_chain.sh atelectasis
#
# DERIVE=1 makes the folds job slice an existing larger-K pairing instead of
# re-running the neighbour search. Use it for the smaller K of a pair.
# ATTR_MODELS / CNN_MODELS: what each ladder fits. They are SEPARATE variables
# even though both job scripts read the same $MODELS, because a single shared
# value would hand the CNN job an sklearn family name and the attribute job a
# DenseNet variant. Each ladder gets its own -env string below.
#
# Lists are PLUS-separated here: LSF rejects a comma inside a -env value. The
# job scripts convert back.
#
# ATTR_MODELS: the sklearn families the attribute ladder fits. MLP only, by default.
# On the K=1 results MLP won 74 of 85 (disease, config) pairs and gave the best
# score on all five diseases; the four configs where RF edged it are never the
# per-disease winner, so no reported conclusion rests on them. It is also where
# the time goes -- over 85 fits LR cost 8,384s and RF 7,831s against MLP's 859s.
# Set MODELS=LR,RF,MLP to get all three back (NOT through bsub -env: LSF parses
# a comma in an -env value as the next variable and rejects the submission).
ATTR_MODELS="${ATTR_MODELS:-MLP}"

# CNN_MODELS: the DenseNet variants. All seven, because xi (input only), cf
# (CF only) and dual (both) are what the "does adding the counterfactual help"
# CNN comparison in bootstrapping.ipynb is built from -- the one the stars in
# C2_evaluation.ipynb sit on. Training only the two dual_sal heads is ~a third
# of the GPU time but leaves that figure uncomputable for the arm.
CNN_MODELS="${CNN_MODELS:-xi+xi_sal+cf+cf_sal+dual+dual_sal+dual_sal_scalars}"
CF_SOURCE="${CF_SOURCE:-knn}"
SUBSET="${SUBSET:-}"
DERIVE="${DERIVE:-}"

DISEASES=("$@")
if [[ ${#DISEASES[@]} -eq 0 ]]; then
    DISEASES=(atelectasis cardiomegaly consolidation edema)
fi

jobid() { grep -o 'Job <[0-9]*>' | head -1 | tr -dc '0-9'; }

echo "Submitting chains for: ${DISEASES[*]}"
echo "  source=$CF_SOURCE  subset=${SUBSET:-<full table>}  K=$CF_COUNT  train_k=$TRAIN_K"
echo "  attribute models=$ATTR_MODELS   cnn models=${CNN_MODELS//+/,}"
echo

for d in "${DISEASES[@]}"; do
    # C0 must already be done for this disease -- the chain reads its
    # predictions and Grad-CAMs, and a missing input would otherwise surface
    # hours later inside the first trainer.
    pred="$RESULTS/C0_final/multilabel_$POLICY/$d/C2_dataset_c0_$d.csv"
    if [[ ! -f "$pred" ]]; then
        echo "!! $d: missing C0 predictions ($pred) -- skipping chain"
        continue
    fi

    # One -env string for every job in the chain: the 2026-09-07 incident was a
    # variable that existed in the submitting shell and nowhere else, and K is
    # now a second variable that would fail exactly the same way.
    ENV="all, DISEASE=$d, CF_COUNT=$CF_COUNT, TRAIN_K=$TRAIN_K, POLICY=$POLICY"
    ENV="$ENV, CF_SOURCE=$CF_SOURCE${SUBSET:+, SUBSET=$SUBSET}"
    # Short arm tag: k=knn, d=diffusion, plus the subset name. Job names are
    # capped, and the disease and K already take most of the room.
    tag="${d}_${CF_SOURCE:0:1}${SUBSET:+$SUBSET}_k$CF_COUNT"

    fo=$(bsub -J "fo_$tag" -env "$ENV${DERIVE:+, DERIVE=$DERIVE}" \
              < "$JOBS/c2_folds.sh" | jobid)
    at=$(bsub -J "at_$tag" -env "$ENV, MODELS=$ATTR_MODELS" -w "done($fo)" \
              < "$JOBS/c2_attributes.sh" | jobid)
    im=$(bsub -J "im_$tag" -env "$ENV, MODELS=$CNN_MODELS"  -w "done($fo)" \
              < "$JOBS/c2_images.sh" | jobid)
    en=$(bsub -J "en_$tag" -env "$ENV" -w "done($at) && done($im)" < "$JOBS/c2_ensemble.sh" | jobid)

    echo "$d ($CF_SOURCE${SUBSET:+/$SUBSET}, K=$CF_COUNT): "\
         "folds=$fo  attrs=$at  images=$im  ensemble=$en"
done

echo
echo "Verify the disease AND K actually reached the jobs:"
echo "  grep -h '^Disease:' /zhome/d0/a/221493/thesis/logs/c2_*_<jobid>.out"
