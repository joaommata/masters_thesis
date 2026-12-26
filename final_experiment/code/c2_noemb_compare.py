# c2_noemb_compare.py
"""
Is the attribute model's signal in the counterfactuals, or only in C0's embedding?

C0's embedding (emb_*) contains C0's logit exactly, so every attribute config that includes
it also sees C0's confidence. This script tests the same attribute MLPs trained WITHOUT the
embedding (c2_train_attributes.py --no-emb -> cf_<K>/attributes_noemb), on the main
bootstrap's own draws:

    I+C+D (no emb) - adjusted MSP      do attributes + counterfactuals alone match confidence?
    I+C+D (no emb) - I (no emb)        do counterfactuals add to the image's own attributes?
    I+C   (no emb) - I (no emb)        the same, counterfactual attributes only (no differences)
    I+C+D (emb)    - I+C+D (no emb)    what the embedding adds on top

A retrieved counterfactual comes from the opposite PREDICTED class, so its attributes reveal
the side C0 predicted, and C0's error rate differs several-fold between sides. The fair test
of "counterfactuals add signal" therefore gives both models the side (block S):

    I+C+D+S (no emb) - I+S (no emb)    do counterfactuals add once the predicted side is known?
    I+C+D+S (no emb) - adjusted MSP

and the confidence control, both models given C0's probability and predicted side (block
Q in c2_train_attributes.py, labelled P here; it is not the paper's five-scalar P):

    I+C+D+P (no emb) - I+P (no emb)    do counterfactuals add anything beyond confidence?

S (the predicted side alone) is in the summary table as a reference.

The draws, weighted AUROC / E-AURC, fold mean, summarise and Holm are c2_boot_extra's, as in
c2_confidnet_compare.py (this file follows it line for line). The draws are replayed from
(seed, patient set) and checked against bootstrap_replicates.csv by rescoring MSP and the
with-embedding I+C+D before anything is written.

Per comparison and metric: one row per disease and an AVERAGE row; Holm across the five
diseases, the AVERAGE row alone in its family. Positive = the left-hand model is better.

    python c2_noemb_compare.py

Writes, next to the export in C2_final_results/:
    bootstrap_noemb_<comparison>.csv       (seven files)
    bootstrap_noemb_replicates.csv
    bootstrap_noemb_summary.csv            (disease x model AUROC / E-AURC)
and prints a disease x model AUROC / E-AURC table.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c2_boot_extra as BX                                     # noqa: E402
from c2_folds import RESULTS_DIR                                # noqa: E402
from c2_msp import msp_score                                    # noqa: E402
from c2_confidnet_compare import c0_threshold, deltas           # noqa: E402

C2 = os.path.join(RESULTS_DIR, "C2_final_results")
SOURCE = "knn_correct_cf"
MODEL = "MLP"
NOEMB = {"I": "I noemb", "C": "C noemb", "D": "D noemb", "I+C": "I+C noemb",
         "I+C+D": "I+C+D noemb", "I+S": "I+S noemb", "I+C+D+S": "I+C+D+S noemb",
         "S": "S noemb", "I+Q": "I+P noemb", "I+C+D+Q": "I+C+D+P noemb"}
COLS = ["MSP", *NOEMB.values(), "I+C+D"]
COMPARISONS = {"icd_vs_msp":   ("I+C+D noemb", "MSP"),
               "icd_vs_i":     ("I+C+D noemb", "I noemb"),
               "ic_vs_i":      ("I+C noemb", "I noemb"),
               "emb_vs_noemb": ("I+C+D", "I+C+D noemb"),
               "icds_vs_is":   ("I+C+D+S noemb", "I+S noemb"),
               "icds_vs_msp":  ("I+C+D+S noemb", "MSP"),
               "icdp_vs_ip":   ("I+C+D+P noemb", "I+P noemb")}


def load(disease, k, folder, configs, n_folds=5):
    cols = ["path", "patient_id", f"{disease}_prob", "correct",
            *[f"{MODEL}_{c}_prob" for c in configs]]
    parts = []
    for i in range(n_folds):
        p = os.path.join(C2, disease, SOURCE, f"cf_{k}", folder, f"fold_{i}_predictions.csv")
        if not os.path.exists(p):
            raise SystemExit(f"{p} not found -- run c2_train_attributes.py --disease {disease} "
                             f"--cf-count {k}{' --no-emb' if folder.endswith('noemb') else ''}")
        parts.append(pd.read_csv(p, usecols=cols).assign(fold=i))
    return pd.concat(parts, ignore_index=True).set_index("path")


def build_table(disease, k, msp_variant):
    ref = load(disease, k, "attributes", ["I+C+D"])
    tab = ref[["correct", "patient_id", "fold"]].copy()
    tab["MSP"] = msp_score(ref[f"{disease}_prob"].values, c0_threshold(disease), msp_variant)
    tab["I+C+D"] = ref[f"{MODEL}_I+C+D_prob"].values

    ne = load(disease, k, "attributes_noemb", list(NOEMB))
    assert set(ne.index) == set(ref.index), f"{disease}: no-emb rows != the bootstrap's rows"
    ne = ne.reindex(ref.index)
    assert (ne["fold"].values == ref["fold"].values).all(), f"{disease}: folds differ"
    assert (ne["correct"].values == ref["correct"].values).all(), f"{disease}: labels differ"
    for c, name in NOEMB.items():
        tab[name] = ne[f"{MODEL}_{c}_prob"].values
    assert tab.notna().all().all(), f"{disease}: missing scores"
    return tab.reset_index(drop=True)


def point(tab):
    w = np.ones(len(tab))
    return (dict(zip(COLS, BX.FoldMean(tab, COLS, BX.WeightedAUC)(w))),
            dict(zip(COLS, BX.FoldMean(tab, COLS, BX.WeightedEAURC)(w))))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    outs = {n: os.path.join(C2, f"bootstrap_noemb_{n}.csv") for n in COMPARISONS}
    if all(os.path.exists(p) for p in outs.values()) and not args.overwrite:
        print(f"  outputs already present in {C2}  (--overwrite to rebuild)")
        return

    pfx = os.path.join(C2, "bootstrap_")
    meta = json.load(open(pfx + "meta.json"))
    main_reps = pd.read_csv(pfx + "replicates.csv", index_col="replicate")
    diseases, k = meta["diseases"], meta["final"]["k"]
    print(f"export {meta['created']}: {meta['n_boot']} draws, seed {meta['seed']}, "
          f"MSP variant {meta['msp_variant']}, K={k}")

    tables = {d: build_table(d, k, meta["msp_variant"]) for d in diseases}
    points = {d: point(t) for d, t in tables.items()}

    auc_reps, eau_reps = BX.extra_bootstrap(tables, COLS, meta["n_boot"], meta["seed"])
    for d in diseases:
        for ours, theirs in (("MSP", "MSP"), ("I+C+D", f"I+C+D@K{k}")):
            diff = np.abs(auc_reps[d][ours].to_numpy() - main_reps[f"{d}|{theirs}"].to_numpy()).max()
            assert diff < 1e-12, f"{d}: replayed {ours} differs from the export by {diff:.1e}"
    print("replayed draws match the export (MSP and I+C+D AUROC, every disease)")

    for name, (hi, lo) in COMPARISONS.items():
        out = deltas(auc_reps, eau_reps, points, diseases, hi, lo)
        out.to_csv(outs[name], index=False)
        print(f"\n{hi} - {lo}   (positive = {hi} better; Holm across the {len(diseases)} diseases)")
        show = out[["metric", "disease", "gain", "lo", "hi", "gap_closed_pct", "p", "p_adj"]]
        print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(f"  wrote {outs[name]}")

    reps = pd.concat({"AUROC": auc_reps, "E-AURC": eau_reps}, axis=1)
    reps.columns = [f"{m}|{d}|{c}" for m, d, c in reps.columns]
    reps.to_csv(pfx + "noemb_replicates.csv", index_label="replicate")

    rows = [{"disease": d, **{f"AUROC {c}": points[d][0][c] for c in COLS},
             **{f"E-AURC {c}": points[d][1][c] for c in COLS}} for d in diseases]
    summ = pd.DataFrame(rows)
    summ = pd.concat([summ, pd.DataFrame([{"disease": "AVERAGE",
                                            **summ.drop(columns="disease").mean().to_dict()}])],
                     ignore_index=True)
    summ.to_csv(pfx + "noemb_summary.csv", index=False)
    print(f"\n{'='*72}\n  SUMMARY  mean-fold AUROC\n{'='*72}")
    print(summ[["disease", *[f"AUROC {c}" for c in COLS]]].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
