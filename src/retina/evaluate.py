"""Evaluate on held-out test patients.

    python -m retina.evaluate --data-root data --run runs/effnet

Grade cut-points are optimized for QWK on the validation split, then applied unchanged to test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from .data import GRADES, REFERABLE, FundusDataset, load_splits
from .metrics import optimize_thresholds, qwk, to_grades
from .utils import get_device, load_checkpoint, predict


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data")
    p.add_argument("--run", default="runs/effnet")
    args = p.parse_args(argv)

    device = get_device()
    run = Path(args.run)
    (run / "figures").mkdir(parents=True, exist_ok=True)
    model, ckpt = load_checkpoint(run, device)
    a = ckpt["args"]
    s = load_splits(args.data_root, a["img_size"], a["seed"], a.get("limit"))
    image_dir = Path(args.data_root) / f"images_{a['img_size']}"

    def scores_for(split):
        loader = DataLoader(FundusDataset(s[split], image_dir, a["img_size"]), batch_size=64, num_workers=4)
        return predict(model, loader, device, tta=True)

    val_scores, val_labels = scores_for("val")
    test_scores, test_labels = scores_for("test")
    thr = optimize_thresholds(val_scores, val_labels)
    pred = to_grades(test_scores, thr)
    np.savez(run / "test_predictions.npz", scores=test_scores, labels=test_labels, pred=pred,
             files=s["test"]["file"].to_numpy())

    ref_true = test_labels >= REFERABLE
    ref_pred = pred >= REFERABLE
    tp, tn = int((ref_true & ref_pred).sum()), int((~ref_true & ~ref_pred).sum())
    fp, fn = int((~ref_true & ref_pred).sum()), int((ref_true & ~ref_pred).sum())
    cm = confusion_matrix(test_labels, pred, labels=range(5))

    metrics = {
        "checkpoint_epoch": ckpt["epoch"],
        "arch": a["arch"],
        "n_test_images": int(len(test_labels)),
        "n_test_patients": int(s["test"]["patient"].nunique()),
        "thresholds": thr,
        "val_qwk": qwk(val_labels, to_grades(val_scores, thr)),
        "test_qwk": qwk(test_labels, pred),
        "test_accuracy": float(accuracy_score(test_labels, pred)),
        "per_grade_recall": {g: float(cm[k, k] / max(cm[k].sum(), 1)) for k, g in enumerate(GRADES)},
        "referable_dr": {
            "definition": "grade >= 2 (moderate or worse)",
            "auc": float(roc_auc_score(ref_true, test_scores)),
            "sensitivity": tp / max(tp + fn, 1),
            "specificity": tn / max(tn + fp, 1),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        },
    }
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
    cmn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    a1.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(cm):
        a1.text(j, i, f"{v}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=8,
                color="white" if cmn[i, j] > 0.5 else "black")
    a1.set_xticks(range(5), GRADES, rotation=30, ha="right")
    a1.set_yticks(range(5), GRADES)
    a1.set(xlabel="predicted grade", ylabel="true grade", title=f"Confusion matrix (QWK {metrics['test_qwk']:.3f})")
    fpr, tpr, _ = roc_curve(ref_true, test_scores)
    r = metrics["referable_dr"]
    a2.plot(fpr, tpr, lw=2, label=f"AUC {r['auc']:.3f}")
    a2.scatter([1 - r["specificity"]], [r["sensitivity"]], color="tab:red", zorder=3,
               label=f"operating point: sens {r['sensitivity']:.2f}, spec {r['specificity']:.2f}")
    a2.plot([0, 1], [0, 1], "k--", lw=1)
    a2.set(xlabel="False positive rate", ylabel="True positive rate", title="Referable DR (grade >= 2) ROC")
    a2.legend(loc="lower right", fontsize=8)
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run / "figures" / "confusion_and_roc.png", dpi=150)
    plt.close(fig)

    print(f"Test: {metrics['n_test_images']} images from {metrics['n_test_patients']} patients\n")
    print("| Metric | Value |\n|---|---:|")
    print(f"| Quadratic weighted kappa | {metrics['test_qwk']:.3f} |")
    print(f"| Accuracy (5 grades) | {metrics['test_accuracy']:.3f} |")
    print(f"| Referable DR AUC | {r['auc']:.3f} |")
    print(f"| Referable DR sensitivity | {r['sensitivity']:.3f} |")
    print(f"| Referable DR specificity | {r['specificity']:.3f} |")
    for g, v in metrics["per_grade_recall"].items():
        print(f"| Recall - {g} | {v:.3f} |")


if __name__ == "__main__":
    main()
