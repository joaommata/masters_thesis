"""Hypothesis-slide images: X-ray + counterfactual with the heart segmentation only, drawn as in
Thesis Fig 4.16 (attribute_explainability.ipynb overlay_organs: same PSPNet + preprocessing as C1,
mask at 320x320, soft fill + outline in the heart colour).

correct: TP patient35693/study3 (Fig 4.16) -> nearest correct CF patient31509/study1
wrong:   FP patient09047/study1, p=0.28 (thr 0.16); report findings "The heart is normal in size"
         (label blank: impression only mentions pulmonary hypertension) -> CF patient03157/study1
Run from final_experiment/:  python code/slide_hypothesis_heart.py
"""
import os, warnings
import numpy as np, torch, torchxrayvision as xrv
from PIL import Image
from matplotlib.colors import to_rgba
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_ROOT = os.environ.get("THESIS_DATA", "/work3/s251710/thesis_data")
OUT       = "figures/slides/hypothesis_cardiomegaly"
SIZE      = 320                     # DISPLAY_SIZE in the notebook: resized square, not cropped
HEART     = "#C0504D"               # ORGAN_GROUPS["heart"]
CASES = {
    "correct_input": "CheXpert-v1.0-small/train/patient35693/study3/view1_frontal.jpg",
    "correct_cf":    "CheXpert-v1.0-small/train/patient31509/study1/view1_frontal.jpg",
    "wrong_input":   "CheXpert-v1.0-small/train/patient09047/study1/view1_frontal.jpg",
    "wrong_cf":      "CheXpert-v1.0-small/train/patient03157/study1/view1_frontal.jpg",
    # the FP actually shown in Fig 4.16
    "wrong_fig416_input": "CheXpert-v1.0-small/train/patient48273/study1/view1_frontal.jpg",  # p=0.312
    "wrong_fig416_cf":    "CheXpert-v1.0-small/train/patient45046/study8/view1_frontal.jpg",
    # alternative TPs (not in Fig 4.16): compact heart masks (sphericity > 60th pct), area and ctr drop
    "correct2_input": "CheXpert-v1.0-small/train/patient32470/study3/view1_frontal.jpg",   # p=0.79 PA
    "correct2_cf":    "CheXpert-v1.0-small/train/patient26941/study1/view1_frontal.jpg",   # area -36.8%
    "correct3_input": "CheXpert-v1.0-small/train/patient18100/study8/view1_frontal.jpg",   # p=0.86 AP
    "correct3_cf":    "CheXpert-v1.0-small/train/patient60670/study1/view1_frontal.jpg",   # area -44.9%
}

model  = xrv.baseline_models.chestx_det.PSPNet().eval()
resize = xrv.datasets.XRayResizer(224)
H      = model.targets.index("Heart")

def heart_mask(path, clean=False):
    img = np.asarray(Image.open(os.path.join(DATA_ROOT, path)).convert("L"), dtype=np.float32)
    x = resize(xrv.datasets.normalize(img, 255)[None])
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = torch.sigmoid(model(torch.from_numpy(x)[None])).numpy()[0, H] >= 0.5
    m = np.asarray(Image.fromarray(m.astype(np.uint8)).resize((SIZE, SIZE), Image.NEAREST))
    if clean:   # DRAWING ONLY: a big disk opening finds the heart body (tails are thinner than the
        from scipy import ndimage   # disk); the original outline is kept wherever it hugs that body
        r = CLEAN_RADIUS
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        body = ndimage.binary_opening(m, structure=xx**2 + yy**2 <= r * r)
        lab, n = ndimage.label(body)
        if n > 1:
            body = lab == (np.argmax(ndimage.sum(body, lab, range(1, n + 1))) + 1)
        m = (m.astype(bool) & ndimage.binary_dilation(body, iterations=3))
        m = ndimage.binary_fill_holes(m).astype(np.uint8)
    return m

CLEAN      = os.environ.get("CLEAN", "0") == "1"   # CLEAN=1: write *_heart_clean.* (outline cleaned)
CLEAN_RADIUS = 16                                  # disk radius in display px (320 grid); tails are thinner
SUFFIX     = "_heart_clean" if CLEAN else "_heart"

os.makedirs(OUT, exist_ok=True)
fig_all, axs = plt.subplots(len(CASES) // 2, 2, figsize=(6, 3 * len(CASES) // 2))
for ax_all, (name, path) in zip(axs.flat, CASES.items()):
    img = Image.open(os.path.join(DATA_ROOT, path)).convert("L").resize((SIZE, SIZE))
    m = heart_mask(path, clean=CLEAN)
    print(f"{name:14s} heart {m.mean():.3f} of image  {path}")
    for ax in (ax_all, None):
        if ax is None:
            f = plt.figure(figsize=(3, 3)); ax = f.add_axes([0, 0, 1, 1])
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.contourf(m, levels=[0.5, 1.5], colors=[to_rgba(HEART, 0.22)])
        ax.contour(m, levels=[0.5], colors=[HEART], linewidths=1.5)
        ax.axis("off")
        if ax is not ax_all:
            for ext in ("png", "pdf"):
                f.savefig(f"{OUT}/{name}{SUFFIX}.{ext}", dpi=600 if ext == "png" else None)
            plt.close(f)
    ax_all.set_title(name)
fig_all.tight_layout(); fig_all.savefig(f"{OUT}/preview{SUFFIX}.png", dpi=120)
