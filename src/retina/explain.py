"""Grad-CAM gallery: test fundus photos with true vs predicted grade and the regions behind the score.

    python -m retina.explain --data-root data --run runs/effnet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data import GRADES, build_transforms
from .utils import get_device, load_checkpoint


def grad_cam(model: torch.nn.Module, x: torch.Tensor) -> tuple[np.ndarray, float]:
    """Grad-CAM of the severity score w.r.t. the last feature map (timm forward_features / forward_head)."""
    model.zero_grad(set_to_none=True)
    feats = model.forward_features(x)
    feats.retain_grad()
    score = model.forward_head(feats).squeeze()
    score.backward()
    weights = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8), float(score.item())


def pick_examples(labels: np.ndarray, pred: np.ndarray, scores: np.ndarray) -> list[tuple[int, str]]:
    """Per grade, the correct prediction closest to the grade centre; then the two worst misses."""
    picks = []
    for g in range(len(GRADES)):
        ok = np.where((labels == g) & (pred == g))[0]
        if len(ok):
            picks.append((int(ok[np.argmin(np.abs(scores[ok] - g))]), "correct"))
    wrong = np.where(pred != labels)[0]
    for i in wrong[np.argsort(-np.abs(scores[wrong] - labels[wrong]))][:2]:
        picks.append((int(i), "wrong"))
    return picks


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--run", default="runs/effnet")
    args = ap.parse_args(argv)

    device = get_device()
    run = Path(args.run)
    (run / "figures").mkdir(parents=True, exist_ok=True)
    model, ckpt = load_checkpoint(run, device)
    size = ckpt["args"]["img_size"]
    image_dir = Path(args.data_root) / f"images_{size}"
    tf = build_transforms(size, train=False)

    d = np.load(run / "test_predictions.npz", allow_pickle=True)
    labels, pred, scores, files = d["labels"], d["pred"], d["scores"], d["files"]
    picks = pick_examples(labels, pred, scores)

    cols = 2
    fig, axes = plt.subplots(len(picks), cols, figsize=(7, 3.6 * len(picks)), squeeze=False)
    for (ax_img, ax_cam), (i, tag) in zip(axes, picks):
        img = Image.open(image_dir / files[i]).convert("RGB")
        cam, _ = grad_cam(model, tf(img)[None].to(device))
        retina_mask = np.asarray(img).mean(-1) > 10
        ok = tag == "correct"
        ax_img.imshow(img)
        ax_img.set_title(f"true: {labels[i]} - {GRADES[labels[i]]}", fontsize=10)
        ax_cam.imshow(img)
        ax_cam.imshow(np.ma.masked_where(~retina_mask, cam), cmap="jet", alpha=0.4, vmin=0, vmax=1)
        ax_cam.set_title(f"predicted: {pred[i]} - {GRADES[pred[i]]} (score {scores[i]:.2f})  "
                         f"{'CORRECT' if ok else 'WRONG'}", fontsize=10,
                         color="tab:green" if ok else "tab:red", fontweight="bold")
        for ax in (ax_img, ax_cam):
            ax.axis("off")
    fig.suptitle("Diabetic retinopathy grading on unseen test patients\n"
                 "right: Grad-CAM - regions that pushed the severity score up", y=1.0)
    fig.tight_layout()
    fig.savefig(run / "figures" / "prediction_gallery.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved prediction gallery to {run / 'figures'}")


if __name__ == "__main__":
    main()
