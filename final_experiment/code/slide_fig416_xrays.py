"""The four X-rays of Thesis Fig 4.16 (cardiomegaly TP85478 vs FP89985), one file each, as
(1) segmentations only and (2) saliency + segmentations, for the input AND the counterfactual.

Drawn as case_card_combined.ipynb's pair card draws panels a/b: X-ray resized to 320x320
(bilinear), PSPNet organs with the C1 preprocessing (fill 0.22 + outline), and C0's Grad-CAM as two
layers (against = PRGn purple, supporting = PRGn green; alpha 0.85 * m**0.7), each upsampled alone.
Organs: inputs as panel a (Hila, Heart, Left Lung lower + Left Lung), CFs as panel b (Heart,
Left Lung). Saliency is oriented by each image's OWN call: the CFs are called negative, so green on
a CF = evidence for "no cardiomegaly" (the figure itself shows no saliency on the CFs).
Run from final_experiment/:  python code/slide_fig416_xrays.py
"""
import os, warnings
import numpy as np, torch, torchxrayvision as xrv
from PIL import Image
from matplotlib.colors import to_rgba
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_ROOT = os.environ.get("THESIS_DATA", "/work3/s251710/thesis_data")
RESULTS   = os.environ.get("THESIS_RESULTS", "/work3/s251710/thesis_results")
CAM_BASE  = os.path.join(RESULTS, "C0_final", "multilabel_ignore", "cardiomegaly", "gradcam")
CAM_SPLITS = ("C2_dataset", "Original_Test", "CF_levels")
OUT       = "figures/slides/fig416_xrays"
SIZE      = 320
CAM_ALPHA, CAM_GAMMA = 0.85, 0.7          # PC_CAM_ALPHA, PC_CAM_GAMMA
FILL, LW  = 0.22, 1.2                     # PC_ORGAN_FILL; outline 0.7 pt at the card's ~45 mm,
FIG_IN    = 3.0                           # scaled to this 3-inch square
COLOR     = {"Heart": "#C0504D", "Left Lung": "#4F81BD", "Left Lung lower": "#4F81BD",
             "Hila": "#8064A2"}
ORG_IN    = ["Hila", "Heart", "Left Lung lower", "Left Lung"]     # panel a
ORG_CF    = ["Heart", "Left Lung"]                                # panel b
T = "CheXpert-v1.0-small/train/{}/view1_frontal.jpg"
CASES = {   # name: (path, C0's call on this image, organs)
    "tp_input": (T.format("patient35693/study3"), 1, ORG_IN),   # p = 0.353
    "tp_cf":    (T.format("patient31509/study1"), 0, ORG_CF),   # p = 0.057
    "fp_input": (T.format("patient48273/study1"), 1, ORG_IN),   # p = 0.312
    "fp_cf":    (T.format("patient45046/study8"), 0, ORG_CF),   # p = 0.007
}

model  = xrv.baseline_models.chestx_det.PSPNet().eval()
resize = xrv.datasets.XRayResizer(224)

def organ_masks(path):
    img = np.asarray(Image.open(os.path.join(DATA_ROOT, path)).convert("L"), dtype=np.float32)
    x = resize(xrv.datasets.normalize(img, 255)[None])
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = torch.sigmoid(model(torch.from_numpy(x)[None])).numpy()[0]
    m = {n: np.asarray(Image.fromarray((o >= 0.5).astype(np.uint8)).resize((SIZE, SIZE), Image.NEAREST))
         for n, o in zip(model.targets, out)}
    lung = m["Left Lung"].astype(bool)                     # lower half: split at the lung's bbox mid row
    rows = np.where(lung.any(axis=1))[0]
    mid  = (rows.min() + rows.max()) / 2 if len(rows) else 0
    m["Left Lung lower"] = (lung & ~(np.arange(SIZE)[:, None] <= mid)).astype(np.uint8)
    m["Hila"] = (m["Left Hilus Pulmonis"].astype(bool) | m["Right Hilus Pulmonis"].astype(bool)).astype(np.uint8)
    return m

def load_maps(path, call):
    fname = path.replace("/", "_") + ".npz"
    for split in CAM_SPLITS:
        fp = os.path.join(CAM_BASE, split, fname)
        if os.path.exists(fp):
            z = np.load(fp)
            return (z["cam_pos"], z["cam_neg"]) if call == 1 else (z["cam_neg"], z["cam_pos"])
    raise FileNotFoundError(path)

def draw(ax, path, call, organs, masks, saliency):
    img = Image.open(os.path.join(DATA_ROOT, path)).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    ax.imshow(img, cmap="gray", zorder=1)
    if saliency:
        cmap = plt.get_cmap("PRGn")
        up = lambda m: np.clip(np.asarray(Image.fromarray(m.astype(np.float32), mode="F")
                                          .resize((SIZE, SIZE), Image.BILINEAR)), 0, 1)
        sup, opp = (up(m) for m in load_maps(path, call))
        for m, end in [(opp, 0.0), (sup, 1.0)]:
            rgba = np.zeros((SIZE, SIZE, 4)); rgba[...] = cmap(0.5 + 0.5 * (2 * end - 1) * 0.9)
            rgba[..., 3] = CAM_ALPHA * m ** CAM_GAMMA
            ax.imshow(rgba, extent=(-0.5, SIZE - 0.5, SIZE - 0.5, -0.5), zorder=2)
    for o in organs:
        m = masks[o]
        if m.any():
            ax.contourf(m, levels=[0.5, 1.5], colors=[to_rgba(COLOR[o], FILL)], zorder=1.5)
            ax.contour(m, levels=[0.5], colors=[COLOR[o]], linewidths=LW, zorder=3)
    ax.set_xlim(-0.5, SIZE - 0.5); ax.set_ylim(SIZE - 0.5, -0.5); ax.axis("off")

os.makedirs(OUT, exist_ok=True)
prev, axs = plt.subplots(4, 2, figsize=(6, 12))
for i, (name, (path, call, organs)) in enumerate(CASES.items()):
    masks = organ_masks(path)
    for j, (sal, tag) in enumerate([(False, "seg"), (True, "seg_saliency")]):
        f = plt.figure(figsize=(FIG_IN, FIG_IN)); ax = f.add_axes([0, 0, 1, 1])
        draw(ax, path, call, organs, masks, sal)
        for ext in ("png", "pdf"):
            f.savefig(f"{OUT}/{name}_{tag}.{ext}", dpi=600 if ext == "png" else None)
        plt.close(f)
        draw(axs[i, j], path, call, organs, masks, sal); axs[i, j].set_title(f"{name}_{tag}", fontsize=9)
    print(name, path)
prev.tight_layout(); prev.savefig(f"{OUT}/preview.png", dpi=110)
