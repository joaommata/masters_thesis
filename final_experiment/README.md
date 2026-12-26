# final_experiment: guide

Everything behind the thesis and the MIDL 2027 paper lives in this folder. This
guide covers setup, the backup, answering a reviewer, and which notebook makes
which result. Design details and how to extend the method are in the appendix,
[`DESIGN_NOTES.md`](DESIGN_NOTES.md).

**Rule of thumb:** most reviewer requests can be answered from the saved
per-image predictions in the backup. Retraining is only needed to change a model.

```
code/         pipeline scripts          jobs/      job scripts (LSF, or plain bash)
notebooks/    analysis notebooks        figures/, tables/   their outputs
results/summary/   all aggregate results (AUROCs, bootstrap p-values), no per-image data
C0_train.csv, C0_checkpoint_selection.csv, C2_dataset.csv, Original_Test.csv   the patient split
```

## 1. Setup

```bash
git clone https://github.com/joaommata/masters_thesis.git && cd masters_thesis
python3.9 -m venv ~/venvs/thesis && source ~/venvs/thesis/bin/activate
pip install -r requirements.txt

# unpack the backup (section 2) into one results folder
mkdir -p /data/thesis_results && cd /data/thesis_results
for f in /path/to/drive/part*/*.tar.zst; do tar --zstd -xf "$f"; done
cd -

# point the code at your folders (rewrites the DTU paths in your checkout; don't commit it)
./final_experiment/configure.sh --results /data/thesis_results \
    --data /data/thesis_data --env ~/venvs/thesis
```

- **Images.** Download CheXpert-v1.0-small under your own data agreement into
  `--data`. You need them only for steps that read X-rays: C0, C1, the CNNs,
  Grad-CAMs and X-ray figures.
- **Check.** Run `notebooks/TABLES.ipynb`. It rebuilds every LaTeX table in `tables/`, so
  `git diff tables/` should show no changed numbers.
- **On a laptop (macOS or Linux, no GPU).** The analysis notebooks and the
  attribute MLP run on CPU; the image CNN needs a GPU. Part 1 unpacks to about
  7.5 GB, both parts to about 30 GB. On macOS, `brew install zstd python@3.9`, and
  if `tar --zstd` is refused use `zstd -dc f.tar.zst | tar -xf -`. `pyradiomics`
  is only needed to recompute C1 attributes: drop it from `requirements.txt` if it
  fails to install.

## 2. The backup (shared drive, private)

The archives contain CheXpert labels, so share them directly and never through a
public link. Each one unpacks into the folder layout the code expects, and
`SHA256SUMS` checks them.

| Archive | Contents | Needed for |
|---|---|---|
| `part1/` | Per-image predictions of every final model, baseline and backbone; bootstrap draws; C2 embeddings; C0 weights (3 backbones); thesis and paper sources; a git bundle of this repository | New metrics, plots and tests: every analysis notebook except the X-ray figures |
| `part2/` | `c2_data.csv` per task, C1 attributes, CV folds with the counterfactual pairing, Grad-CAMs, diffusion counterfactual tables, the final CNN checkpoints, the FastDiME checkpoint, C0 predictions | Retraining C2 without rerunning C0, C1 or the 11.5 h pairing |

These are not backed up: the 300k generated counterfactual PNGs, the ResNet/ViT
C2 inputs, and all pre-rebuild experiments.

## 3. Running

- **Any machine:** `./final_experiment/jobs/run_local.sh <task>` runs the final
  system (folds → attribute MLP → CNN → ensemble) in plain bash. Every job script
  also runs on its own, e.g. `DISEASE=edema bash final_experiment/jobs/c2_ensemble.sh`.
- **DTU cluster (LSF):** use the same scripts with `bsub`, and always pass
  `-env "all, VAR=value"`. Without it DTU's submit filter wipes the environment
  and the job silently runs with default settings.

Tasks: `atelectasis cardiomegaly consolidation edema effusion`. Results go to
`C2_final_results/<task>/knn_correct_cf/cf_<K>/` (`attributes/`,
`images/dual_sal/`, `ensemble/`).

| Stage | Command |
|---|---|
| 1. Train C0, once | `bsub < jobs/train_c0_multilabel_final.sh` |
| 2. C1 attributes, once | `bsub < jobs/build_c1_c2_dataset.sh` |
| 3. C0 predictions + Grad-CAMs + `c2_data.csv`, per task | `DISEASE=<task> bsub < jobs/run_disease.sh` |
| 4. Folds + pairing → MLP + CNN → ensemble, per task | `CF_COUNT=10 jobs/submit_chain.sh <task>` or `jobs/run_local.sh <task>` |
| 5. Baselines | `jobs/submit_confidnet.sh`, `submit_trustscore.sh`, `submit_scce.sh` |
| 6. Other backbones | `train_c0_resnet.sh` / `train_c0_vit.sh`, then `arch_setup.sh <arch>`, `submit_arch.sh <arch>` |
| Diffusion counterfactuals (optional) | `DISEASE=<task> bsub < jobs/cf_levels.sh` |

To check a setup (cardiomegaly, K=10), the AUROCs should be: ensemble 0.921,
attribute MLP 0.919, CNN 0.916, ad-MSP 0.917.

## 4. A reviewer asks for...

| Request | How | Needs |
|---|---|---|
| A number from the thesis | `results/summary/`, `tables/*.tex`, thesis PDF (part 1) | GitHub |
| Another metric (AURC, FPR@95, risk at a coverage) | Per-image scores are in `ensemble/oof_predictions.csv` and `attributes/fold_*_predictions.csv` (`<task>_prob` is C0's probability). For ad-MSP use `c2_msp.msp_score(p, t, "threshold")` with `t` from `C0_final/multilabel_ignore/<task>/threshold.txt`. Template: `errors_at_coverage.ipynb` | Part 1 |
| Another test or comparison | `bootstrapping.ipynb`. `code/c2_boot_extra.py` replays the same bootstrap draws, so existing p-values do not change | Part 1 |
| Subgroups, calibration | `subgroup_performance.ipynb`, `stratified_performance.ipynb`, `code/c2_plot_score_dist.py` | Part 1 |
| Another baseline on C0's features | `emb_*` columns of `C2_final/<task>/c2_data.csv`; copy `code/c2_confidnet.py` + `c2_confidnet_compare.py` | Part 2 |
| Change the attribute MLP | `CONFIGS=I+C+D CF_COUNT=10 DISEASE=<task> bash jobs/c2_attributes.sh` (minutes) | Part 2 |
| Change the CNN | `STEPS=images CNN_MODEL=<key> jobs/run_local.sh <task>` (GPU hours; keys in `MODEL_REGISTRY`, `code/c2_train_images.py`) | Part 2 + images |
| Another backbone or dataset | [`DESIGN_NOTES.md`, appendix A](DESIGN_NOTES.md#a-extending-the-method) | Days |

## 5. Notebooks

All notebooks are in `notebooks/` (figure notebooks in `viz/`). Their first cell
moves the kernel to `final_experiment/`, so all paths are relative to that folder.

**Paper results.** The thesis and the paper number their tables differently, so
they are matched here by content.

| Notebook | Produces |
|---|---|
| `TABLES.ipynb` | Every LaTeX table in `tables/`: baselines (Table 2), +P and diffusion vs retrieved (Table 5) |
| `C2_evaluation.ipynb`, `bootstrapping.ipynb` | Block ablation (Table 1) and K (Table 4), with p-values |
| `C2_evaluation_diffusion.ipynb`, `bootstrapping_diffusion.ipynb` | Diffusion counterfactual arm |
| `c0_analyse_predictions.ipynb` | C0 per task (Table 3) |
| `arch_comparison.ipynb` | ResNet-50 / ViT-B/16 (Table 6) |
| `attribute_explainability.ipynb`, `saliency_explainability.ipynb` | Descriptors (Table 7), group profiles (Figures 3 and 7) |
| `case_card_combined.ipynb` | Case card (Figure 4) |
| `viz/viz_gradcams.ipynb` | Double Grad-CAM (Figure 5) |
| `errors_at_coverage.ipynb` | Errors flagged at 80% coverage (App. G) |
| `msp_adjustment.ipynb` | ad-MSP vs other MSP variants |
| `SubsetsC2.ipynb` | "Retrieved matches generated at equal size" |

Figures 1, 2 and 6 are diagrams, drawn by hand; their PDFs are in the paper
sources in part 1.

**Supplementary (thesis only):** `C0_custom_split.ipynb` (builds the split),
`diffusion_experiments.ipynb`, `trajectory_fingerprint.ipynb`, `cf_distance.ipynb`,
`cf_parameters.ipynb`, `c2_attention_val.ipynb` and the rest of `viz/`.

## 6. Things that will bite

- **Compare against ad-MSP, not plain MSP.** C0's thresholds are all below 0.5,
  and plain max(p, 1−p) understates the baseline by about 0.02 AUROC, roughly
  seven times our gain.
- **Significance:** paired, patient-level bootstrap, 5,000 draws, fixed seed.
  Holm correction runs over the five tasks of one comparison, and the mean over
  tasks is a single test.
- **"Probability-free" blocks still see C0's confidence.** C0's logit is a linear
  function of its embedding (`emb_*`).
- **`c2_data.csv`:** `prob` is C0's probability and `pred` its prediction at
  `threshold.txt`. Never threshold at 0.5.
- **K only matters at test time.** Models train on the nearest counterfactual, so
  the K=1 CNN checkpoint is also the K=10 model.
- **Grad-CAMs:** use `gradcam/`. Ignore `gradcam_posonly_bug/` and `images_precamfix/`.
  The `cam_path` column in the C0 CSVs still holds DTU paths, and only
  `viz/viz_gradcams.ipynb` reads it.
- **Diffusion counterfactuals:** use `code/cf_generation_final.py`. FastDiME_Med
  goes in `../FastDiME_Med/` (commit `e7d9683`).
- **LSF snapshots a script when you submit it.** A fix does not reach queued jobs,
  so resubmit them.
- **Outside this folder** the pipeline uses only `../code/c1/` and `../code/c2/`
  (3 modules). Everything else old is in `../archive/`.
