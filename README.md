# Confidence is Not Enough: Exploring Counterfactuals for Selective Classification in Medical Imaging

Code for the MSc thesis (Instituto Superior Técnico, 2026) by **João Maria Apolónia da Mata**,
supervised by Dr. Joris Fournel and Prof. Ana Catarina Fidalgo Barata, and for the MIDL 2027 paper
built on it.

Can **counterfactual explanations** (the smallest change to an image that flips a classifier's
prediction) tell when a chest X-ray prediction is wrong, and why? For a DenseNet-121 trained on
five CheXpert findings, we retrieve counterfactuals (nearest unlike neighbours in a 461-attribute
space) and generate them (classifier-guided diffusion), then train confidence scores on them.

- Counterfactuals add correctness signal beyond the input image alone.
- Most of that signal is already in the classifier's own confidence. Our ensemble is the only method
  tested that beats a threshold-adjusted MSP (+0.003 AUROC on average, significant on 3 of 5 findings).
- Their main value is explanation: they show which predictions get rejected, and why.

![Pipeline](final_experiment/figures/readme/pipeline.png)

## Where to start

**Everything is in [`final_experiment/`](final_experiment/).** Its
[guide](final_experiment/README.md) covers setup, the backup, answering reviewers, and which
notebook produces which result.

```
final_experiment/   code, job scripts, notebooks, figures, tables, result summaries
code/               3 shared modules the pipeline imports (c1/, c2/)
archive/            earlier development code and notebooks, not used for the results
requirements.txt    Python 3.9 packages
```

The X-rays are not included. Download CheXpert-v1.0-small under its own data agreement.

## Citation

```bibtex
@mastersthesis{mata2026confidence,
  title  = {Confidence is Not Enough: Exploring Counterfactuals for Selective
            Classification in Medical Imaging},
  author = {Mata, Jo{\~a}o Maria Apol{\'o}nia da},
  school = {Instituto Superior T{\'e}cnico, Universidade de Lisboa},
  year   = {2026}
}
```

Builds on [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/),
[TorchXRayVision](https://github.com/mlmed/torchxrayvision) and
[FastDiME](https://github.com/nina-weng/FastDiME_Med).
