"""Evaluation helpers for instance segmentation.

Box AP and mask AP use torchmetrics' MeanAveragePrecision with the pycocotools backend (the official COCO
evaluator): AP@0.5 and AP averaged over IoU thresholds 0.50:0.05:0.95, up to 100 detections per image.

Pet IoU per image (for the comparison with the semantic model): the mask of the highest-scoring detection,
thresholded at 0.5, against the ground-truth pet mask. An image with no detection scores IoU 0.
"""
import numpy as np
import torch
from torchmetrics.detection import MeanAveragePrecision


def make_ap_metric() -> MeanAveragePrecision:
    return MeanAveragePrecision(iou_type=["bbox", "segm"], box_format="xyxy", backend="pycocotools")


def postprocess(outputs, mask_threshold: float = 0.5):
    """Mask R-CNN outputs -> CPU dicts with boolean (N, H, W) masks, as the AP metric expects."""
    return [{
        "boxes": o["boxes"].detach().cpu(),
        "scores": o["scores"].detach().cpu(),
        "labels": o["labels"].detach().cpu(),
        "masks": (o["masks"][:, 0] > mask_threshold).detach().cpu(),
    } for o in outputs]


def targets_for_metric(targets):
    return [{
        "boxes": t["boxes"].cpu(),
        "labels": t["labels"].cpu(),
        "masks": t["masks"].bool().cpu(),
    } for t in targets]


def ap_summary(result: dict) -> dict:
    """The four numbers Table 2.3 needs, as floats."""
    return {
        "box_AP50": float(result["bbox_map_50"]),
        "box_AP": float(result["bbox_map"]),
        "mask_AP50": float(result["segm_map_50"]),
        "mask_AP": float(result["segm_map"]),
    }


def top1_mask(pred: dict, shape) -> np.ndarray:
    """Boolean mask of the highest-scoring detection, or an empty mask when there is none."""
    if pred["scores"].numel() == 0:
        return np.zeros(shape, dtype=bool)
    return pred["masks"][int(torch.argmax(pred["scores"]))].numpy().astype(bool)


def binary_iou(pred_mask, true_mask) -> float:
    """IoU of two boolean masks; NaN when both are empty."""
    pred_mask = np.asarray(pred_mask, dtype=bool)
    true_mask = np.asarray(true_mask, dtype=bool)
    union = np.logical_or(pred_mask, true_mask).sum()
    if union == 0:
        return float("nan")
    return float(np.logical_and(pred_mask, true_mask).sum() / union)
