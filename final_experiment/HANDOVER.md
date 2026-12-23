# Handover: running and extending the thesis / MIDL 2027 experiments

For whoever picks this up without João (MIDL rebuttal, January 2027). It covers
how to set up a new machine, what is in the backup, and where every result in
the paper comes from. Design details are in [`DESIGN_NOTES.md`](DESIGN_NOTES.md).

**Rule of thumb:** most reviewer requests can be answered from the saved
per-image predictions, without retraining anything. Retraining is only needed
to change a model.

---

## 1. Setup

1. **Clone** the repository and create the environment (Python 3.9):
   ```bash
   git clone https://github.com/joaommata/masters_thesis.git && cd masters_thesis
   python3.9 -m venv ~/venvs/thesis && source ~/venvs/thesis/bin/activate
   pip install -r requirements.txt
   ```
2. **Data.** Download CheXpert-v1.0-small (Stanford AIMI) under your own data
   agreement. Put it in a folder, e.g. `/data/thesis_data/CheXpert-v1.0-small/`.
   It is needed only for steps that read images (C0, C1 attributes, CNN models,
   Grad-CAMs, figures showing X-rays).
3. **Backup.** Unpack the archives from the shared drive into one results
   folder (section 2):
   ```bash
   mkdir -p /data/thesis_results && cd /data/thesis_results
   for f in /path/to/drive/part1_*.tar.zst; do tar --zstd -xf "$f"; done
   ```
4. **Point the code at your folders.** This rewrites the DTU paths in your
   checkout (never commit the result):
   ```bash
   ./final_experiment/configure.sh --results /data/thesis_results \
       --data /data/thesis_data --env ~/venvs/thesis
   ```
5. **Check.** Open `final_experiment/TABLES.ipynb` and run it. It rebuilds every
   LaTeX table in `final_experiment/tables/` from the saved results, so
   `git diff final_experiment/tables` should show no number changes.

Running jobs:
- **DTU cluster (LSF):** use the `submit_*.sh` scripts listed in
  `README.md`. Always pass `-env "all, VAR=value"` to `bsub`: DTU's submit filter
  wipes the environment otherwise, and the job silently runs with defaults.
- **Any other machine:** `./final_experiment/jobs/run_local.sh <task>` runs the
  final system (pairing → attribute MLP → CNN → ensemble) as plain bash. Any job
  script also runs directly: `DISEASE=edema bash final_experiment/jobs/c2_ensemble.sh`.

Tasks are named `atelectasis cardiomegaly consolidation edema effusion`.

---

## 2. The backup (shared drive, not public)

GitHub holds code, notebooks, the thesis tables and figures, and
`final_experiment/results/summary/`: every aggregate result (AUROCs,
bootstrap comparisons with p-values), with no per-image data. Everything else
is in the archives below. They contain CheXpert labels, so do not share them
publicly. Each archive unpacks to the folder layout the code expects;
`MANIFEST.txt` and `SHA256SUMS` list their contents.

| Archive | Contents | Needed for |
|---|---|---|
| `part1_results` | Per-image predictions of every final model, baseline and backbone (`C2_final_results/`, `arch_*/C2_final_results/`), bootstrap draws, C2 embeddings, C0 weights and predictions (3 backbones), thesis and paper sources | New metrics, plots, tests; all analysis notebooks except image-based figures |
| `part2_inputs` | `c2_data.csv` per task, C1 attributes, CV folds and counterfactual pairings (`C2_final_folds/`), Grad-CAMs, diffusion counterfactual tables (`CF_levels/`), final CNN checkpoints, the FastDiME diffusion checkpoint | Retraining C2 models without recomputing C0, C1 or the 11.5 h pairing |
| `part3_optional` | The 300,000 generated counterfactual PNGs, ResNet-50/ViT-B/16 inputs and checkpoints | CNNs on diffusion counterfactuals; retraining on other backbones |

Not backed up, as it can be regenerated or is superseded: raw diffusion arrays,
runs before the Grad-CAM fix (`images_precamfix/`), the old attribute ladder
(`attributes_ladder/`), and every pre-rebuild experiment (`C2_custom*`,
`C2_medmnist*`, `C2_diffusion`, `diverse_cf*`, ...).

---

## 3. A reviewer asks for... → what to do

Result folders below are relative to the results folder, e.g.
`C2_final_results/cardiomegaly/knn_correct_cf/cf_10/`, with `attributes/`
(MLP), `images/dual_sal/` (CNN) and `ensemble/`.

| Request | How | Needs |
|---|---|---|
| A number from the thesis but not the paper | `results/summary/` and `tables/*.tex`; the thesis PDF is in part 1 | GitHub |
| Another metric (AURC, E-AURC, FPR@95, risk at a coverage) | Per-image scores: `ensemble/oof_predictions.csv` (ours), `attributes/fold_*_predictions.csv` (holds C0's probability `<task>_prob`). The ad-MSP is `c2_msp.msp_score(p, t, "threshold")`, with `t` in `C0_final/multilabel_ignore/<task>/threshold.txt`. Template: `errors_at_coverage.ipynb` | Part 1 |
| Another significance test or comparison | `bootstrapping.ipynb`. `code/c2_boot_extra.py` adds a comparison to the saved bootstrap by replaying the same random draws, so existing p-values stay unchanged | Part 1 |
| Subgroups (sex, age, devices) | `subgroup_performance.ipynb`, `stratified_performance.ipynb` | Part 1 + CheXpert Plus metadata |
| Calibration or score distributions | `code/c2_plot_score_dist.py` | Part 1 |
| Another baseline on C0's features (e.g. energy, Mahalanobis) | Use the `emb_*` columns of `C2_final/<task>/c2_data.csv`. Copy `code/c2_confidnet.py` (same folds, same output format) and `code/c2_confidnet_compare.py` (bootstrap against ad-MSP) | Part 2 |
| Change the attribute MLP (blocks, size, K) | `CONFIGS=I+C+D CF_COUNT=10 DISEASE=<task> bash jobs/c2_attributes.sh`; minutes per task | Part 2 |
| Change the image CNN | `STEPS=images CNN_MODEL=<key> jobs/run_local.sh <task>`; several GPU hours per task. Keys are in `code/c2_train_images.py` (`MODEL_REGISTRY`) | Part 2 + images |
| Another C0 backbone | Section 5 | Images, days |
| Another dataset | Section 5 | Probably too much for a rebuttal |

Expected values for a sanity check (cardiomegaly, K=10): ensemble 0.921,
attribute MLP I+C+D 0.919, CNN dual_sal 0.916, ad-MSP 0.917.

---

## 4. Paper → source

All LaTeX tables are produced by `TABLES.ipynb` into `tables/`. The thesis and
the paper number tables differently, so they are matched by content here.

| Paper item | Notebook (and saved result) |
|---|---|
| Table 1: feature-block ablation; Table 4: K | `C2_evaluation.ipynb`, `bootstrapping.ipynb` → `bootstrap_deltas.csv`, `bootstrap_k_deltas.csv` |
| Table 2: baselines; ResNet/ViT means | `TABLES.ipynb` (`baselines_knn.tex`, `baselines_tests_knn.tex`); `arch_comparison.ipynb` → `C2_arch_compare/` |
| Table 3: C0 per task | `c0_analyse_predictions.ipynb`; `TABLES.ipynb` (`c0_split.tex`) |
| Table 5: +P and diffusion vs retrieved | `TABLES.ipynb` (`prob_knn.tex`, `diffusion_vs_knn.tex`); `bootstrapping_diffusion.ipynb` |
| Table 6: other backbones per task | `arch_comparison.ipynb`, `code/c2_arch_compare.py` |
| Table 7: key descriptors, partial r | `attribute_explainability.ipynb`, `saliency_explainability.ipynb` |
| Figures 3 and 7: group profiles | `attribute_explainability.ipynb` (a), `saliency_explainability.ipynb` (b) |
| Figure 4: case card | `case_card_combined.ipynb`; pick pairs with `code/find_matched_pairs.py` |
| Figure 5: Double Grad-CAM | `viz/viz_gradcams.ipynb` |
| Errors flagged at 80% coverage (App. G) | `errors_at_coverage.ipynb` |
| ad-MSP vs other MSP variants | `msp_adjustment.ipynb`, `code/c2_msp.py` |
| "Enough data: retrieved matches generated" | `SubsetsC2.ipynb` → `*/knn_size_sweep/sweep_pooled.csv` |
| Figures 1, 2, 6 (diagrams) | Drawn by hand; PDFs in the paper sources (part 1) |

The explainability notebooks use fold 4 only, cluster on one half of it, and
report group error rates on the other half.

---

## 5. Extending the method

**Another C0 backbone.** Three are built in (`densenet121`, `resnet50`,
`vit_b_16`). For a new one, add it in three places: `DEFAULT_RECIPE`,
`build_model` and `build_transform` in `code/c0_train_multilabel_final.py`; the
embedding and Grad-CAM hooks (the `args.arch` branches near line 277) in
`code/c0_final_predictions.py`; and its embedding width in `EMB_DIM` in
`code/c0_arch.py`. Then: train (`jobs/train_c0_resnet.sh` as template),
`jobs/arch_setup.sh <arch>`, `jobs/submit_arch.sh <arch>`, and
`code/c2_arch_compare.py`. Per task, the counterfactual pairing alone takes
~11.5 CPU hours; the CNN several GPU hours.

**Another CheXpert finding.** `jobs/run_disease.sh` with `DISEASE=<name>`
(pneumothorax and pneumonia are already mapped in `code/c0_final_predictions.py`),
then the C2 chain. C1 attributes describe the image, not the task, so they are reused.

**Another dataset.** Needs: split CSVs in CheXpert's format
(`C0_custom_split.ipynb` builds them), the label map in
`code/c0_final_predictions.py`, C0 training, C1 attributes
(`code/c1_build_attribute_vector_subset.py`, with `--schema-csv` pointing at an
existing attribute table so the column order matches), then stages 1–4 of
`README.md`. Several days of compute at CheXpert scale.

---

## 6. Things that will bite

- **Always compare against ad-MSP**, not plain MSP. C0's thresholds are all
  below 0.5, and plain max(p, 1−p) understates the baseline by ~0.02 AUROC
  (seven times our gain). The notebooks use `MSP_VARIANT = "threshold"`.
- **Significance:** paired, patient-level bootstrap with 5,000 draws, seed fixed.
  Holm correction is applied over the five tasks of one comparison; the mean
  over tasks is a single, uncorrected test.
- **"Probability-free" is not confidence-free:** C0's logit is a linear function
  of its embedding (`emb_*`), so any block containing the embedding sees C0's
  confidence. That is why block I already nearly matches the ad-MSP.
- **`c2_data.csv`:** `prob` is C0's probability and `pred` its 0/1 prediction at
  the task threshold (`threshold.txt`). Do not threshold `prob` at 0.5.
- **K:** models are trained on the nearest counterfactual only; K only enters at
  test time (scores averaged). So a K=1 CNN checkpoint is the K=10 model.
- **Counterfactual retrieval order:** to reproduce which neighbours were
  retrieved, use `c2_scce.RetrievalSpace`, not a re-standardised attribute
  table (a later fix to the clinical ratios changed the space slightly).
- **Grad-CAMs:** `gradcam/` is current. Ignore `gradcam_posonly_bug/` and any
  `images_precamfix/` results. After regenerating CAMs, delete
  `knn_correct_cf/gradcam_cache/`, which the case-card notebook caches.
- **Diffusion counterfactuals:** generate with `code/cf_generation_final.py`;
  the older `code/cf/cf_generation.py` uses the wrong C0. FastDiME settings come
  from FastDiME_Med's `CFgenerating/config_cf.py`; we start at T0 = 150 with
  guidance scale 150. FastDiME_Med is cloned at commit `e7d9683` (unchanged).
- **LSF snapshots a job script when you submit it.** Fixing a script does not
  affect jobs already queued; resubmit them.
- **Legacy code:** `code/` and `notebooks/` at the repository root are earlier
  phases. The final pipeline imports only `code/c1/c1_build_attribute_vector.py`,
  `code/c2/c2_feature_spec.py` and `code/c2/c2_prepare_data_simulated_cf.py`
  from there. Treat the rest as history.
- **Report text:** labels from CheXpert Plus should use `impression_fixed`, not
  `report_fixed`.
