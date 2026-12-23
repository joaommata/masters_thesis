#!/bin/bash
# Rewrite every Grad-CAM under C0_final/multilabel_<policy>/, one job per disease.
#
# Run on the LOGIN node (it submits; it is not itself a job):
#     bash final_experiment/jobs/submit_cam_regen.sh
#     DISEASES="cardiomegaly effusion" bash final_experiment/jobs/submit_cam_regen.sh
#
# Why: the old maps were Grad-CAM of the POSITIVE logit, ReLU'd unconditionally,
# so every image C0 called negative got an all-zero map (77.5% of TN, 50.0% of FN
# on cardiomegaly). c0_final_predictions.py now orients the signed map toward the
# PREDICTED class before the ReLU, so a negative prediction gets a real map of
# the evidence for "no disease".
#
# --cam-only, so the 1.7GB per-disease CSV is not rewritten: the C2 folds and the
# CF level calibration are keyed to its exact prob/correct columns. Each job
# needs threshold.txt to already exist for its disease (it does -- the maps are
# oriented at the same operating point the CSVs were scored at).
#
# The jobs are independent; there is no dependency chain. ~2h each.

set -u
FE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS="${THESIS_RESULTS:-/work3/s251710/thesis_results}"
POLICY="${POLICY:-ignore}"
DISEASES="${DISEASES:-atelectasis cardiomegaly consolidation edema effusion}"

echo "policy:   $POLICY"
echo "diseases: $DISEASES"
echo

submitted=0
for d in $DISEASES; do
    dir="$RESULTS/C0_final/multilabel_$POLICY/$d"
    if [ ! -f "$dir/threshold.txt" ]; then
        echo "SKIP $d -- no threshold.txt at $dir (run a full pass first)"
        continue
    fi
    if [ ! -d "$dir/gradcam" ]; then
        echo "SKIP $d -- no gradcam/ dir at $dir"
        continue
    fi
    t=$(cat "$dir/threshold.txt")
    jid=$(bsub -env "all, DISEASE=$d, POLICY=$POLICY, CAM_ONLY=1" \
              < "$FE/jobs/c0_final_predictions.sh" \
          | sed -n 's/Job <\([0-9]*\)>.*/\1/p')
    if [ -n "$jid" ]; then
        echo "submitted $jid  $d  (orienting at t=$t)"
        submitted=$((submitted + 1))
    else
        echo "FAILED to submit $d"
    fi
done

echo
echo "$submitted job(s) submitted. Watch with: bjobs -w"
echo "Verify after: final_experiment/code/tools/verify_cams.py --disease <d>"
