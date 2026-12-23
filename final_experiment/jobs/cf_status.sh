#!/bin/bash
# One-screen status of the diffusion-CF training pipeline. Login node, read-only.
R="${THESIS_RESULTS:-/work3/s251710/thesis_results}"
D="${THESIS_DATA:-/work3/s251710/thesis_data}"
DIS="${DIS:-atelectasis cardiomegaly consolidation}"

printf "%-14s %8s %8s %8s %8s %8s   %s\n" DISEASE PNG C0 ATTRS PAIRS FOLDS RESULTS
for d in $DIS; do
    png=$(ls "$D/cf_levels/$d/high" 2>/dev/null | wc -l)
    c0=$([ -f "$R/CF_levels/$d/cf_c0.parquet" ] && echo yes || echo -)
    at=$(ls "$R/CF_levels/$d/attributes"/*.parquet 2>/dev/null | wc -l)
    pr=$([ -f "$R/CF_levels/$d/cf_pairs.csv" ] && echo yes || echo -)
    fo=""
    for arm in knn_correct_cf_sub20k diffusion_hml_sub20k; do
        for k in 1 3; do
            n=$(ls "$R/C2_final_folds/$d/$arm/cf_$k"/pairing_fold_*.parquet 2>/dev/null | wc -l)
            [ "$n" -gt 0 ] && fo="$fo ${arm:0:3}$k:$n"
        done
    done
    res=""
    for arm in knn_correct_cf_sub20k diffusion_hml_sub20k; do
        for k in 1 3; do
            for kind in attributes images ensemble; do
                [ -f "$R/C2_final_results/$d/$arm/cf_$k/$kind/cv_summary.csv" ] \
                    && res="$res ${arm:0:3}$k/${kind:0:3}"
            done
        done
    done
    printf "%-14s %8s %8s %8s %8s %8s  %s\n" "$d" "$png" "$c0" "$at" "$pr" "$fo" "$res"
done
echo
bjobs -w 2>/dev/null | grep -vE "qrsh" | sed -n '1,20p'
