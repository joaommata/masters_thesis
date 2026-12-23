#!/bin/bash
# Submit the K sweep for one or more diseases, from the LOGIN NODE.
# This is a submitter, not a job -- do not bsub it.
#
#     ./final_experiment/jobs/submit_k_sweep.sh effusion atelectasis
#     ./final_experiment/jobs/submit_k_sweep.sh                 # all five
#
# The sweep is ONE pass at K=$MAX_K per disease, and everything else is derived.
# What actually costs anything:
#
#   folds       the neighbour search for CFs 2..$MAX_K. ~11.5h per disease, CPU.
#               Submit it separately (c2_folds.sh) before this; the chain below
#               the chain below finds it BY NAME (fo_<disease>_k<MAX_K>) and
#               waits on it if it is still queued or running. It does the same
#               for a still-running K=1 CNN job (im_<disease>), whose
#               checkpoints the eval-only pass loads. WAIT_ON adds any extra
#               dependency expression on top.
#   attributes  refit. The fit is identical to the K=1 fit -- both train on the
#               nearest CF -- but the K=1 run did not persist its sklearn models
#               (--save-models was off), so there is no object to reuse. ~5h CPU.
#   images      NO training. The K=1 checkpoints are already the K=$MAX_K models,
#               because training never sees more than the nearest CF. This is an
#               inference pass over the test folds. EVAL_FROM points at them.
#   derive      K=5 and K=1 fall out of the K=$MAX_K per-slot probabilities by
#               averaging a prefix. Seconds.
#
# The last step is the audit: derive K=1 and compare it against the K=1 results
# already on disk. If they agree, the whole sweep sits on the same folds and the
# same models as everything published so far.

set -e
FE=/zhome/d0/a/221493/thesis/final_experiment
JOBS="$FE/jobs"
RESULTS="${THESIS_RESULTS:-/work3/s251710/thesis_results}"
POLICY="${POLICY:-ignore}"
MAX_K="${MAX_K:-10}"
DERIVE_KS="${DERIVE_KS:-5}"
SOURCE="${SOURCE:-knn_correct_cf}"

DISEASES=("$@")
if [[ ${#DISEASES[@]} -eq 0 ]]; then
    DISEASES=(effusion atelectasis cardiomegaly consolidation edema)
fi

jobid() { grep -o 'Job <[0-9]*>' | head -1 | tr -dc '0-9'; }

echo "K sweep: max K=$MAX_K, deriving $DERIVE_KS and 1"
echo "Diseases: ${DISEASES[*]}"
[[ -n "$WAIT_ON" ]] && echo "Waiting on: $WAIT_ON"
echo

for d in "${DISEASES[@]}"; do
    root="$RESULTS/C2_final_results/$d/$SOURCE"

    # The checkpoints need to exist when the eval-only job RUNS, not now. A K=1
    # CNN job still sitting in the queue counts: the dependency below holds this
    # chain until it finishes.
    queued_im=$(bjobs -J "im_$d" -noheader 2>/dev/null | wc -l)
    if [[ ! -d "$root/cf_1/images" && "$queued_im" -eq 0 ]]; then
        echo "!! $d: no cf_1 CNN checkpoints under $root/cf_1/images and no "\
             "im_$d job queued -- skipping"
        continue
    fi

    ENV="all, DISEASE=$d, CF_COUNT=$MAX_K, POLICY=$POLICY, TRAIN_K=1"

    # Build the dependency from JOB NAMES rather than asking for job ids. Two
    # things must finish first and both are per disease, so a single global
    # WAIT_ON would either over-wait or wait on the wrong disease:
    #   fo_<d>_k$MAX_K   the pairing this K reads
    #   im_<d>           the K=1 CNN run, if still going -- it is still writing
    #                    the checkpoints the eval-only pass loads
    # bjobs -J does not match these names on this cluster, and bjobs exits 0
    # even when nothing matches, so neither can be used to test for a job.
    # Read the name column out of bjobs -w instead.
    running=$(bjobs -w 2>/dev/null | awk '{print $7}')
    deps=()
    for jn in "fo_${d}_k$MAX_K"; do
        grep -qx "$jn" <<<"$running" && deps+=("done($jn)")
    done
    # ended(), not done(): the K=1 CNN ladder is ~30 GPU-hours against a 24h
    # wall, so it is expected to be KILLED rather than to exit cleanly. What
    # matters here is that it has stopped writing checkpoints, not that it
    # finished the ladder -- the eval pass scores whatever models it completed.
    grep -qx "im_$d" <<<"$running" && deps+=("ended(im_$d)")
    [[ -n "$WAIT_ON" ]] && deps+=("$WAIT_ON")

    # The -w expression is ONE bsub argument. Left unquoted it word-splits, and
    # the fragments after the first land in bsub's command position, which makes
    # bsub stop reading the script from stdin and report "Empty job".
    WAIT=()
    if [[ ${#deps[@]} -gt 0 ]]; then
        printf -v joined '%s && ' "${deps[@]}"
        WAIT=(-w "${joined% && }")
        echo "   $d waits on: ${joined% && }"
    fi

    at=$(bsub -J "at_${d}_k$MAX_K" -env "$ENV" "${WAIT[@]}" \
            < "$JOBS/c2_attributes.sh" | jobid)
    im=$(bsub -J "im_${d}_k$MAX_K" -env "$ENV, EVAL_FROM=$root/cf_1" "${WAIT[@]}" \
            < "$JOBS/c2_images.sh" | jobid)
    if [[ -z "$at" || -z "$im" ]]; then
        echo "!! $d: submission failed (attrs='$at' images='$im') -- skipping the "\
             "derive steps rather than chaining them to nothing"
        continue
    fi

    dep="done($at) && done($im)"
    line="$d: attrs=$at  images=$im(eval-only)"
    for k in $DERIVE_KS; do
        dk=$(bsub -J "dk_${d}_k$k" -env "all, DISEASE=$d, FROM_K=$MAX_K, TO_K=$k" \
                -w "$dep" < "$JOBS/c2_derive_k.sh" | jobid)
        line="$line  derive_k$k=$dk"
    done
    ck=$(bsub -J "ck_${d}" -env "all, DISEASE=$d, FROM_K=$MAX_K, TO_K=1, CHECK=1" \
            -w "$dep" < "$JOBS/c2_derive_k.sh" | jobid)
    echo "$line  check_k1=$ck"
done

echo
echo "The check_k1 jobs are the ones to read first:"
echo "  grep -h 'largest |difference|' /zhome/d0/a/221493/thesis/logs/c2_derive_*.out"
