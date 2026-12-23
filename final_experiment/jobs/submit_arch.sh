#!/bin/bash
# Rerun the final C2 system on a different C0 backbone, from the LOGIN NODE.
# A submitter, not a job -- do not bsub it.
#
#     ./final_experiment/jobs/arch_setup.sh vit_b_16          # once, after C0 training
#     ./final_experiment/jobs/submit_arch.sh vit_b_16         # all five diseases
#     ./final_experiment/jobs/submit_arch.sh resnet50 effusion
#
# Only the final system is rerun, with the DenseNet recipe frozen: KNN arm
# (knn_correct_cf), K=10, attribute MLP I+C+D, CNN dual_sal and their ensemble,
# compared against the adjusted MSP of that C0. No ladder, no K sweep, and no
# ConfidNet / TrustScore: those prior-art baselines are a DenseNet-only result.
#
# Per disease:
#   rd  C0 predictions + c2_data.csv   (run_disease.sh, GPU, ~2h)
#   fo  folds + KNN pairing at K=10    (c2_folds.sh, CPU, ~11.5h)
#   at  attribute MLP I+C+D            (c2_attributes.sh, GPU)      after fo
#   im  CNN dual_sal                   (c2_images.sh, GPU)          after fo
#   en  ensemble                       (c2_ensemble.sh)             after at + im
# Then, once every arch is done: c2_arch_compare.py (see the end of this script).
#
# Everything reads and writes under THESIS_RESULTS=arch_<arch>/, passed through
# -env like DISEASE (DTU's esub drops the environment otherwise).
#
# rd is skipped for a disease whose c2_data.csv already exists (predictions done,
# e.g. interactively), and folds then start straight away. FORCE_PREDICT=1 reruns
# it anyway, overwriting the C0 outputs -- the way to repair a damaged disease:
#     FORCE_PREDICT=1 ./final_experiment/jobs/submit_arch.sh resnet50 effusion
# Never run predictions interactively AND through this script for the same disease
# at the same time: two writers on one CSV corrupt it (ResNet effusion, 2026-10-08).

set -e
ARCH="$1"; shift || true
case "$ARCH" in
    vit_b_16) SHORT=vit ;;
    resnet50) SHORT=rn ;;
    *) echo "usage: $0 vit_b_16|resnet50 [disease ...]"; exit 1 ;;
esac
FE=/zhome/d0/a/221493/thesis/final_experiment
JOBS="$FE/jobs"
ROOT="/work3/s251710/thesis_results/arch_$ARCH"
K=10

[[ -L "$ROOT/C0_final" ]] || { echo "!! $ROOT not set up -- run arch_setup.sh $ARCH first"; exit 1; }

DISEASES=("$@")
[[ ${#DISEASES[@]} -eq 0 ]] && DISEASES=(effusion atelectasis cardiomegaly consolidation edema)

jobid() { grep -o 'Job <[0-9]*>' | head -1 | tr -dc '0-9'; }

echo "C0 $ARCH -> $ROOT"
echo "final system: MLP_I+C+D + dual_sal, knn_correct_cf, K=$K"
echo

for d in "${DISEASES[@]}"; do
    ENV="all, THESIS_RESULTS=$ROOT, ARCH=$ARCH, DISEASE=$d, POLICY=ignore"
    KENV="$ENV, CF_SOURCE=knn, CF_COUNT=$K, TRAIN_K=1"
    t="${SHORT}_${d}"

    if [[ -f "$ROOT/C2_final/$d/c2_data.csv" && -z "$FORCE_PREDICT" ]]; then
        rd="(skipped: c2_data.csv exists)"
        fo=$(bsub -J "fo_$t" -env "$KENV" < "$JOBS/c2_folds.sh" | jobid)
    else
        rd=$(bsub -J "rd_$t" -env "$ENV${FORCE_PREDICT:+, FORCE=1}" < "$JOBS/run_disease.sh" | jobid)
        fo=$(bsub -J "fo_$t" -env "$KENV" -w "done($rd)" < "$JOBS/c2_folds.sh" | jobid)
    fi
    at=$(bsub -J "at_$t" -env "$KENV, CONFIGS=I+C+D" -w "done($fo)" \
              < "$JOBS/c2_attributes.sh" | jobid)
    im=$(bsub -J "im_$t" -env "$KENV, MODELS=dual_sal" -w "done($fo)" \
              < "$JOBS/c2_images.sh" | jobid)
    en=$(bsub -J "en_$t" -env "$KENV, ATTR_MODEL=MLP_I+C+D, CNN_MODEL=dual_sal" \
              -w "done($at) && done($im)" < "$JOBS/c2_ensemble.sh" | jobid)

    echo "$d: predict+data=$rd  folds=$fo  attrs=$at  images=$im  ensemble=$en"
done

echo
echo "Check the root reached the jobs:  grep -h 'results:' /zhome/d0/a/221493/thesis/logs/*_<rd jobid>.out"
echo "When every arch has finished:    bsub < $JOBS/c2_arch_compare.sh"
