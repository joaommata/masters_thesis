#!/bin/bash
# configure.sh -- point this checkout at your own folders.
#
# The scripts, job files and notebooks were written on the DTU HPC cluster and
# contain its absolute paths. Run this once after cloning to replace them:
#
#     ./final_experiment/configure.sh \
#         --results /data/me/thesis_results \   # unpacked backup / where outputs go
#         --data    /data/me/thesis_data \      # folder that CONTAINS CheXpert-v1.0-small/
#         --env     /home/me/venvs/thesis       # Python venv (has bin/activate)
#
# Optional: --repo PATH (default: this checkout), --dry-run (show, change nothing).
#
# What it changes (in this checkout only):
#   * paths inside tracked .py / .sh / .ipynb files under final_experiment/ and
#     the two legacy modules it imports (code/c1, code/c2);
#   * the symlinks data, results, venv (repo root) and final_experiment/results/*;
#   * symlinks INSIDE --results that still point at the old results folder
#     (the backup archives were made on the cluster, so theirs do);
#   * FastDiME_Med/global_config.py, if FastDiME_Med/ exists (needed only for
#     diffusion counterfactuals).
#
# Safe to run again with different values: the paths currently in use are kept
# in final_experiment/.paths and are what the next run replaces.
# Never commit the result back to the shared repository.

set -euo pipefail
FE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE="$FE/.paths"

NEW_REPO="$(cd "$FE/.." && pwd)"; NEW_RESULTS=""; NEW_DATA=""; NEW_ENV=""; DRY=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)    NEW_REPO="$2"; shift 2 ;;
        --results) NEW_RESULTS="$2"; shift 2 ;;
        --data)    NEW_DATA="$2"; shift 2 ;;
        --env)     NEW_ENV="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
        *) echo "unknown option: $1 (see --help)"; exit 1 ;;
    esac
done
[[ -n "$NEW_RESULTS" && -n "$NEW_DATA" && -n "$NEW_ENV" ]] || {
    echo "need --results, --data and --env (see --help)"; exit 1; }
command -v perl >/dev/null || { echo "perl is required"; exit 1; }
strip() { local p="${1%/}"; echo "${p:-/}"; }
NEW_REPO=$(strip "$NEW_REPO"); NEW_RESULTS=$(strip "$NEW_RESULTS")
NEW_DATA=$(strip "$NEW_DATA"); NEW_ENV=$(strip "$NEW_ENV")

# shellcheck disable=SC1090
source "$STATE"          # defines OLD_REPO OLD_RESULTS OLD_DATA OLD_ENV

echo "repo    : $OLD_REPO  ->  $NEW_REPO"
echo "results : $OLD_RESULTS  ->  $NEW_RESULTS"
echo "data    : $OLD_DATA  ->  $NEW_DATA"
echo "env     : $OLD_ENV  ->  $NEW_ENV"
[[ -d "$NEW_RESULTS" ]] || echo "  note: $NEW_RESULTS does not exist yet"
[[ -d "$NEW_DATA/CheXpert-v1.0-small" ]] || echo "  note: $NEW_DATA/CheXpert-v1.0-small not found"
[[ -f "$NEW_ENV/bin/activate" ]] || echo "  note: $NEW_ENV/bin/activate not found"
echo

# ── 1. text replacement in tracked files ──────────────────────────────────────
# Longest/most specific first: the env and data folders sit next to the results
# folder, and the old data path is also reachable as <repo>/data.
cd "$NEW_REPO"
FILES=()   # a read loop, not mapfile: macOS ships bash 3.2
while IFS= read -r f; do FILES+=("$f"); done < <(git ls-files -- \
    'final_experiment/*.py' 'final_experiment/*.sh' 'final_experiment/*.ipynb' \
    'code/c1/*.py' 'code/c2/*.py' | grep -v '^final_experiment/configure.sh$')
export OLD_REPO OLD_RESULTS OLD_DATA OLD_ENV NEW_REPO NEW_RESULTS NEW_DATA NEW_ENV
changed=0
for f in "${FILES[@]}"; do
    [[ -f "$f" ]] || continue
    grep -qF -e "$OLD_REPO" -e "$OLD_RESULTS" -e "$OLD_DATA" -e "$OLD_ENV" "$f" || continue
    changed=$((changed + 1))
    [[ -n "$DRY" ]] && { echo "would edit $f"; continue; }
    perl -pi -e '
        s/\Q$ENV{OLD_ENV}\E/$ENV{NEW_ENV}/g;
        s/\Q$ENV{OLD_DATA}\E/$ENV{NEW_DATA}/g;
        s/\Q$ENV{OLD_REPO}\E\/data\//$ENV{NEW_DATA}\//g;
        s/\Q$ENV{OLD_RESULTS}\E/$ENV{NEW_RESULTS}/g;
        s/\Q$ENV{OLD_REPO}\E/$ENV{NEW_REPO}/g;
    ' "$f"
done
echo "files edited: $changed"

# ── 2. symlinks ───────────────────────────────────────────────────────────────
relink() {   # relink <link> <new target>
    [[ -n "$DRY" ]] && { echo "would link $1 -> $2"; return; }
    ln -sfn "$2" "$1"
}
retarget() { # rewrite a symlink whose target starts with an old prefix
    local l="$1" t; t="$(readlink "$l")"
    case "$t" in
        "$OLD_RESULTS"*) relink "$l" "$NEW_RESULTS${t#"$OLD_RESULTS"}" ;;
        "$OLD_DATA"*)    relink "$l" "$NEW_DATA${t#"$OLD_DATA"}" ;;
        "$OLD_ENV"*)     relink "$l" "$NEW_ENV${t#"$OLD_ENV"}" ;;
        "$OLD_REPO"*)    relink "$l" "$NEW_REPO${t#"$OLD_REPO"}" ;;
    esac
}
for l in "$NEW_REPO/data" "$NEW_REPO/results" "$FE"/results/*; do
    [[ -L "$l" ]] && retarget "$l"
done
[[ -L "$NEW_REPO/venv" ]] && relink "$NEW_REPO/venv" "$NEW_ENV"
n_in=0
if [[ -d "$NEW_RESULTS" ]]; then
    while IFS= read -r -d '' l; do retarget "$l"; n_in=$((n_in + 1)); done \
        < <(find "$NEW_RESULTS" -type l -lname "$OLD_RESULTS*" -print0)
fi
echo "symlinks inside results folder retargeted: $n_in"

# ── 3. FastDiME config (diffusion counterfactuals only) ───────────────────────
if [[ -d "$NEW_REPO/FastDiME_Med" && -z "$DRY" ]]; then
    cat > "$NEW_REPO/FastDiME_Med/global_config.py" <<EOF
# written by final_experiment/configure.sh
REPO_HOME_DIR = "$NEW_REPO/FastDiME_Med"
DATASET_DIR   = "$NEW_DATA/"

CHE_DATASET_DIR  = DATASET_DIR + "CheXpert-v1.0-small"
EOF
    echo "wrote FastDiME_Med/global_config.py"
fi

# ── 4. remember, and report anything left over ────────────────────────────────
[[ -n "$DRY" ]] && exit 0
mkdir -p "$NEW_REPO/logs"
cat > "$STATE" <<EOF
# Paths this checkout currently uses. Read by configure.sh; do not edit by hand.
OLD_REPO="$NEW_REPO"
OLD_RESULTS="$NEW_RESULTS"
OLD_DATA="$NEW_DATA"
OLD_ENV="$NEW_ENV"
EOF
# Ignore the new paths themselves (they may also live under /work3 on DTU).
left=$(for f in "${FILES[@]}"; do
    [[ -f "$f" ]] && perl -ne '
        BEGIN { @n = map { quotemeta } @ENV{qw(NEW_REPO NEW_RESULTS NEW_DATA NEW_ENV)} }
        my $l = $_; $l =~ s/$_//g for @n;
        if ($l =~ m{/zhome/d0/a/221493|/work3/s251710}) { print "$ARGV\n"; exit }' "$f"
done)
if [[ -n "$left" ]]; then
    echo; echo "Files that still mention a DTU path (comments or one-off scripts; check before using):"
    echo "$left" | sed 's/^/  /'
fi
echo; echo "Done. Logs go to $NEW_REPO/logs."
