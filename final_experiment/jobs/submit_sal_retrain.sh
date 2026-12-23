#!/bin/bash
# Retrain the saliency CNNs on the regenerated Grad-CAMs, then redo their K sweep.
#
# Run on the LOGIN node (it submits; it is not itself a job):
#     bash final_experiment/jobs/submit_sal_retrain.sh
#     DISEASES="effusion edema" bash final_experiment/jobs/submit_sal_retrain.sh
#     DRY_RUN=1 bash final_experiment/jobs/submit_sal_retrain.sh
#     GPU_QUEUE=gpua100 DISEASES="edema" bash final_experiment/jobs/submit_sal_retrain.sh
#
# GPU_QUEUE overrides the queue of the GPU jobs (c2_images.sh) only; the derive
# jobs (c2_derive_k.sh) keep their own queue. bmod is admin-only on this cluster,
# so moving a pending chain means bkill-ing ALL of that disease's jobs (a, b, c,
# k10, dk, ck -- the later ones depend on done() of the earlier) and rerunning
# this with GPU_QUEUE set.
#
# Why: submit_cam_regen.sh (2026-09-17) replaced the single ReLU'd `cam` with
# cam_pos/cam_neg, and c2_train_images.py now feeds [pos, neg, contrast] as the
# three saliency channels. Every *_sal result under C2_final_results predates
# that (2026-09-08..11), so those models learned from maps that were blank for
# most negative predictions. xi, cf and dual never read a CAM and the KNN
# pairing never reads one either, so none of those are touched.
#
# Per disease:
#   1. the old *_sal dirs at cf_1, cf_5, cf_10 are MOVED to images_precamfix/
#      (kept, not deleted; outside images/ so nothing downstream globs them)
#   2. three K=1 training jobs in parallel -- one job for all four would be
#      ~25h against the 24h wall (measured: xi_sal/cf_sal ~4.5h each,
#      dual_sal/dual_sal_scalars ~8h each):
#          is_<d>_a  xi_sal,cf_sal     is_<d>_b  dual_sal     is_<d>_c  dual_sal_scalars
#   3. is_<d>_k10  eval-only K=10 pass over the new K=1 checkpoints (~1.5h)
#   4. dk_<d>_k5   derive K=5 from the K=10 slot probabilities (images only)
#      ck_<d>      derive K=1 from K=10 and compare with the retrained K=1 on disk
#
# Afterwards rerun the ensembles (code/run_all_ensembles.sh) -- they read these.

set -u
FE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBS="$FE/jobs"
RESULTS="${THESIS_RESULTS:-/work3/s251710/thesis_results}"
POLICY="${POLICY:-ignore}"
SOURCE="knn_correct_cf"
DISEASES="${DISEASES:-effusion atelectasis cardiomegaly consolidation edema}"
SAL_MODELS="xi_sal cf_sal dual_sal dual_sal_scalars"
DRY_RUN="${DRY_RUN:-0}"
GPU_QUEUE="${GPU_QUEUE:-}"

jobid() { grep -o 'Job <[0-9]*>' | head -1 | tr -dc '0-9'; }
# Variables go through the submission environment and `bsub -env all` carries
# the whole environment to the job. Plain `bsub` does NOT: on 2026-09-21 every
# job failed at startup with "DISEASE: must be set explicitly". Never list the
# variables INSIDE -env ("-env 'all, MODELS=a,b'"): -env splits on commas and
# would cut MODELS=xi_sal,cf_sal in half. `-env all` on its own is safe.
sub() {   # sub <name> "<VAR=val VAR=val ...>" <dep-or-empty> <script>
    local W=()
    [[ -n "$3" ]] && W=(-w "$3")
    [[ -n "$GPU_QUEUE" && "$(basename "$4")" == c2_images.sh ]] && W+=(-q "$GPU_QUEUE")
    if [[ "$DRY_RUN" == 1 ]]; then
        echo "   [dry] $2 bsub -env all -J $1 ${W[*]} < $(basename "$4")" >&2
        echo 0
    else
        env $2 bsub -env all -J "$1" "${W[@]}" < "$4" | jobid
    fi
}

echo "policy:   $POLICY"
echo "diseases: $DISEASES"
echo "gpu queue: ${GPU_QUEUE:-(script default)}"
[[ "$DRY_RUN" == 1 ]] && echo "DRY RUN -- nothing moved or submitted"
echo

running=$(bjobs -w 2>/dev/null | awk '{print $7}')

for d in $DISEASES; do
    root="$RESULTS/C2_final_results/$d/$SOURCE"
    if [[ ! -d "$root/cf_1/images" ]]; then
        echo "!! $d: no $root/cf_1/images -- skipping"; continue
    fi
    if grep -qE "^(is|im)_${d}" <<<"$running"; then
        echo "!! $d: a CNN job for this disease is already queued/running -- skipping"
        continue
    fi

    # 1. archive the stale saliency results
    for k in 1 5 10; do
        src="$root/cf_$k/images"
        dst="$root/cf_$k/images_precamfix"
        for m in $SAL_MODELS; do
            [[ -d "$src/$m" ]] || continue
            if [[ -e "$dst/$m" ]]; then
                echo "!! $d: $dst/$m already exists -- refusing to overwrite the archive"
                continue 3
            fi
            if [[ "$DRY_RUN" == 1 ]]; then
                echo "   [dry] mv $src/$m -> $dst/"
            else
                mkdir -p "$dst" && mv "$src/$m" "$dst/"
            fi
        done
    done

    # 2. K=1 training, three jobs in parallel
    ENV1="DISEASE=$d POLICY=$POLICY CF_COUNT=1 TRAIN_K=1 EVAL_FROM="
    a=$(sub "is_${d}_a" "$ENV1 MODELS=xi_sal,cf_sal"      "" "$JOBS/c2_images.sh")
    b=$(sub "is_${d}_b" "$ENV1 MODELS=dual_sal"           "" "$JOBS/c2_images.sh")
    c=$(sub "is_${d}_c" "$ENV1 MODELS=dual_sal_scalars"   "" "$JOBS/c2_images.sh")
    if [[ -z "$a" || -z "$b" || -z "$c" ]]; then
        echo "!! $d: K=1 submission failed (a='$a' b='$b' c='$c') -- not chaining"
        continue
    fi

    # 3. K=10 eval-only. done(), not ended(): a killed K=1 job means missing
    #    checkpoints, and the chain should stop there rather than score a subset.
    dep1="done($a) && done($b) && done($c)"
    [[ "$DRY_RUN" == 1 ]] && dep1="done(is_${d}_a) && done(is_${d}_b) && done(is_${d}_c)"
    e=$(sub "is_${d}_k10" \
        "DISEASE=$d POLICY=$POLICY CF_COUNT=10 TRAIN_K=1 MODELS=xi_sal,cf_sal,dual_sal,dual_sal_scalars EVAL_FROM=$root/cf_1" \
        "$dep1" "$JOBS/c2_images.sh")

    # 4. derive K=5, and audit K=1
    dep2="done($e)"
    [[ "$DRY_RUN" == 1 ]] && dep2="done(is_${d}_k10)"
    dk=$(sub "dk_${d}_k5" "DISEASE=$d FROM_K=10 TO_K=5 KINDS=images CHECK=" \
         "$dep2" "$JOBS/c2_derive_k.sh")
    ck=$(sub "ck_${d}" "DISEASE=$d FROM_K=10 TO_K=1 KINDS=images CHECK=1" \
         "$dep2" "$JOBS/c2_derive_k.sh")

    echo "$d: train a=$a b=$b c=$c  k10=$e  derive_k5=$dk  check_k1=$ck"
done

echo
echo "Watch:  bjobs -w | grep -E ' (is|dk|ck)_'"
echo "Audit:  grep -h 'largest |difference|' /zhome/d0/a/221493/thesis/logs/c2_derive_*.out"
