#!/bin/bash
# Build the results root for a non-DenseNet C0, from the LOGIN NODE (not a job).
#
#     ./final_experiment/jobs/arch_setup.sh vit_b_16
#
# Every C2 script reads and writes under $THESIS_RESULTS, so pointing it at
# arch_<arch>/ reruns the whole pipeline for that C0 without touching the DenseNet
# results. The root holds symlinks only:
#   C0_final        -> ../C0_final_<arch>  the scripts' hardcoded C0_final/ path
#   C0_final_<arch> -> ../C0_final_<arch>  where c0_final_predictions.py --arch looks
#   C2_custom       -> ../C2_custom        legacy attribute schema c2_build_dataset checks
# The embedding width follows from the C0's labels.json (code/c0_arch.py).
set -e
ARCH="$1"
case "$ARCH" in
    vit_b_16|resnet50) ;;
    *) echo "usage: $0 vit_b_16|resnet50"; exit 1 ;;
esac
BASE=/work3/s251710/thesis_results
C0="$BASE/C0_final_$ARCH"
ROOT="$BASE/arch_$ARCH"

# test_metrics.json is written only after training ends; c0_best.pt exists from epoch 1.
if [[ ! -f "$C0/multilabel_ignore/test_metrics.json" ]]; then
    echo "!! $C0/multilabel_ignore has no test_metrics.json -- C0 training not finished"
    exit 1
fi

mkdir -p "$ROOT"
ln -sfn "$C0"              "$ROOT/C0_final"
ln -sfn "$C0"              "$ROOT/C0_final_$ARCH"
ln -sfn "$BASE/C2_custom"  "$ROOT/C2_custom"
echo "arch root ready: $ROOT"
ls -l "$ROOT"
