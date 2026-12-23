# final_experiment

Everything behind the thesis and the MIDL 2027 paper: the data split, the
pipeline code, the cluster jobs that run it, the analysis notebooks, and the
figures and tables they produce.

- **Setting up on a new machine, or answering a reviewer?** Read [`HANDOVER.md`](HANDOVER.md).
- **Why something is done the way it is?** See [`DESIGN_NOTES.md`](DESIGN_NOTES.md).

## Layout

```
C0_train.csv, C0_checkpoint_selection.csv,   patient-level split (frontal views);
C2_dataset.csv, Original_Test.csv            built by C0_custom_split.ipynb
code/                                        pipeline scripts
jobs/                                        LSF job scripts (run_local.sh: without LSF)
*.ipynb                                      analysis notebooks (thesis/paper figures and tables)
figures/, tables/                            their outputs
results/summary/                             aggregate results (AUROCs, bootstrap tests)
results/*                                    links to the full results folder
configure.sh                                 point the code at your own folders
```

## Running the pipeline

Stages 1–4 build the error-detection dataset; 5–7 train and evaluate C2. Each
job script documents its options at the top. On the DTU cluster pass
`-env "all, VAR=value"` to `bsub`; elsewhere run the same scripts with `bash`.

| # | Stage | Scope | Command |
|---|---|---|---|
| 1 | Train C0 (14-label DenseNet-121) | once | `bsub < jobs/train_c0_multilabel_final.sh` |
| 2 | C1 attributes (461 per image) | once | `bsub < jobs/build_c1_c2_dataset.sh` |
| 3–4 | C0 predictions + Grad-CAMs, then `c2_data.csv` | per task | `DISEASE=<task> bsub < jobs/run_disease.sh` |
| 5 | Folds + counterfactual pairing → attribute MLP + CNN → ensemble | per task | `CF_COUNT=10 jobs/submit_chain.sh <task>` or `jobs/run_local.sh <task>` |
| 6 | Baselines: ConfidNet, TrustScore, SC-CE | all tasks | `jobs/submit_confidnet.sh`, `submit_trustscore.sh`, `submit_scce.sh` |
| 7 | Other C0 backbones (ResNet-50, ViT-B/16) | per backbone | `jobs/train_c0_resnet.sh` / `train_c0_vit.sh`, `arch_setup.sh <arch>`, `submit_arch.sh <arch>` |
| — | Diffusion counterfactuals (optional) | per task | `DISEASE=<task> bsub < jobs/cf_levels.sh` |

Tasks: `atelectasis cardiomegaly consolidation edema effusion`. Results go to
`$THESIS_RESULTS/C2_final_results/<task>/knn_correct_cf/cf_<K>/`. Then run the
notebooks; `TABLES.ipynb` writes every LaTeX table in `tables/`. The
[repository README](../README.md#notebooks-by-thesis-section) maps notebooks to
thesis sections, and `HANDOVER.md` maps them to the paper.

## Dependencies outside this folder

- `../code/c1/c1_build_attribute_vector.py`, `../code/c2/c2_feature_spec.py` and
  `../code/c2/c2_prepare_data_simulated_cf.py` are imported from the legacy code
  tree; everything else there is earlier work, not used here.
- Diffusion counterfactuals need [FastDiME_Med](https://github.com/nina-weng/FastDiME_Med)
  cloned into `../FastDiME_Med/` with its CheXpert diffusion checkpoint.
