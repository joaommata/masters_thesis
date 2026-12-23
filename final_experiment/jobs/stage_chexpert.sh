#!/bin/bash
# NOTE: canonical copy for final_experiment/. The legacy ../../jobs/ copy still
# serves the pre-rebuild job scripts; keep them in sync only if you touch staging.
# stage_chexpert.sh — stage CheXpert-v1.0-small to node-local disk for the current job.
#
# SOURCE this (don't execute) from a bsub job script BEFORE the python call, e.g.:
#     source "$(dirname "$0")/../stage_chexpert.sh"
#     python -u .../c0_train_densenet121.py
#
# It extracts the ~11 GB / 224k-file dataset from a single tar on work3 into the
# job-local scratch disk (one sequential read instead of 224k random small reads on
# the shared filesystem), copies the tiny per-disease split CSVs, and exports
# THESIS_DATA so the Python code (which reads os.environ["THESIS_DATA"]) picks it up.
#
# SAFE FALLBACK: if the tar is missing or extraction fails, THESIS_DATA is left unset,
# so the code falls back to its default /work3/s251710/thesis_data (correct, just slower).
# Build the tar once with:  jobs/build_chexpert_tar.sh

_SRC_TAR="/work3/s251710/thesis_data/chexpert_small.tar"
_WORK3_DATA="/work3/s251710/thesis_data"
# Job-local scratch: LSF sets __LSF_JOB_TMPDIR__; fall back to TMPDIR/ /tmp for local tests.
_LOCAL_ROOT="${__LSF_JOB_TMPDIR__:-${TMPDIR:-/tmp}}/thesis_data"

if [[ ! -f "$_SRC_TAR" ]]; then
    echo "[stage] tar not found at $_SRC_TAR — using work3 directly (slower)." >&2
else
    echo "[stage] extracting dataset to node-local $_LOCAL_ROOT ..."
    mkdir -p "$_LOCAL_ROOT"
    if tar -xf "$_SRC_TAR" -C "$_LOCAL_ROOT" && [[ -d "$_LOCAL_ROOT/CheXpert-v1.0-small" ]]; then
        # tiny per-disease split CSVs (a few files each) — cheap to copy
        for _d in effusion cardiomegaly pneumothorax chexpert_multilabel; do
            [[ -d "$_WORK3_DATA/$_d" ]] && cp -r "$_WORK3_DATA/$_d" "$_LOCAL_ROOT/" 2>/dev/null
        done
        export THESIS_DATA="$_LOCAL_ROOT"
        echo "[stage] OK — THESIS_DATA=$THESIS_DATA"
        echo "[stage] local free space: $(df -h "$_LOCAL_ROOT" | awk 'NR==2{print $4}')"
    else
        echo "[stage] extraction failed — using work3 directly (slower)." >&2
        rm -rf "$_LOCAL_ROOT" 2>/dev/null
    fi
fi
unset _SRC_TAR _WORK3_DATA _LOCAL_ROOT _d
