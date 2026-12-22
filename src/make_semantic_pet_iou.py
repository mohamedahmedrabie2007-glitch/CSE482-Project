"""Per-image TEST pet IoU of the semantic model, for the comparison with Mask R-CNN (Milestone 2, section 3).

Reads the TEST masks saved by seg_eval.py (test_predictions.npz; classes 0 = pet, 1 = background, 2 = border,
256 x 256) and writes one row per TEST image, in splits/test.csv order:
    pet_iou              predicted pet vs true pet
    pet_plus_border_iou  predicted pet or border vs true pet or border (the Mask R-CNN target, border merged)
    pixel_acc            share of pixels with the right class
No model is run. An image with an empty trimap scores 0 if the model predicts any pet in it.

Run from anywhere:  python src/make_semantic_pet_iou.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from seg_metrics import metrics_from_confusion_matrix

REPO = Path(__file__).resolve().parents[1]
PET, BACKGROUND, BORDER = 0, 1, 2


def masks_iou(pred, true):
    """IoU of each pair of boolean masks in two (N, H, W) arrays; NaN where both masks are empty."""
    inter = (pred & true).sum(axis=(1, 2))
    union = (pred | true).sum(axis=(1, 2))
    return np.where(union > 0, inter / np.maximum(union, 1), np.nan)


def per_image_table(preds, targets, image_ids):
    return pd.DataFrame({
        "image_id": np.asarray(image_ids).astype(str),
        "pet_iou": masks_iou(preds == PET, targets == PET),
        "pet_plus_border_iou": masks_iou(preds != BACKGROUND, targets != BACKGROUND),
        "pixel_acc": (preds == targets).mean(axis=(1, 2)),
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", type=Path, default=REPO / "results/segmentation/seg_lr1e-04_ep15/test_predictions.npz")
    ap.add_argument("--out", type=Path, default=REPO / "results/seg_test_per_image_pet_iou.csv")
    args = ap.parse_args()

    z = np.load(args.npz)
    preds, targets, ids = z["preds"], z["targets"], z["image_ids"].astype(str)
    expected = pd.read_csv(REPO / "splits/test.csv")["image_id"].astype(str).tolist()
    if ids.tolist() != expected:
        raise ValueError("image_ids in the .npz do not match splits/test.csv")

    cm = np.bincount(3 * targets.ravel().astype(np.int64) + preds.ravel(), minlength=9).reshape(3, 3)
    m = metrics_from_confusion_matrix(cm)
    table = per_image_table(preds, targets, ids)
    table.to_csv(args.out, index=False)
    print(f"Whole TEST split: mIoU {m['mean_iou']:.4f}, pet IoU {m['iou_pet']:.4f} (should match table_2_2_final.csv)")
    print(f"Per-image mean: pet {table['pet_iou'].mean():.4f}, pet + border {table['pet_plus_border_iou'].mean():.4f}")
    print(f"Images with an empty trimap: {int((targets == BACKGROUND).all(axis=(1, 2)).sum())}")
    print(f"Saved {len(table)} rows to {args.out}")


if __name__ == "__main__":
    main()
