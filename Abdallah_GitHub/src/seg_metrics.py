"""Semantic segmentation metrics for Oxford-IIIT Pet trimap (0=pet, 1=background, 2=border)."""
from dataclasses import dataclass, field
import numpy as np

# Constants and optional PyTorch import
CLASS_NAMES, NUM_CLASSES, DEFAULT_IMAGE_SIZE = ("pet", "background", "border"), 3, (256, 256)
try:
    import torch
except ImportError:
    torch = None

# Helper: convert torch tensor or array to numpy
_to_np = lambda x: x.detach().cpu().numpy() if torch is not None and isinstance(x, torch.Tensor) else np.asarray(x)

# Convert [B,C,H,W]/[C,H,W] logits or label maps to int64 predictions
def logits_to_preds(x):
    if torch is not None and isinstance(x, torch.Tensor):
        t = x.detach()
        if t.ndim == 4: return t.argmax(1).cpu().numpy().astype(np.int64, copy=False)
        if t.ndim == 3 and t.shape[0] == NUM_CLASSES and t.is_floating_point(): return t.argmax(0).cpu().numpy().astype(np.int64, copy=False)
        return t.cpu().numpy().astype(np.int64, copy=False)
    a = np.asarray(x)
    if a.ndim == 4: return a.argmax(1).astype(np.int64, copy=False)
    if a.ndim == 3 and a.shape[0] == NUM_CLASSES and np.issubdtype(a.dtype, np.floating): return a.argmax(0).astype(np.int64, copy=False)
    return a.astype(np.int64, copy=False)

# Ensure targets are strictly in {0..num_classes-1} (plus optional ignore_index)
def validate_targets(targets, num_classes=NUM_CLASSES, ignore_index=None):
    valid = set(range(num_classes)) | ({ignore_index} if ignore_index is not None else set())
    bad = [int(v) for v in np.unique(targets) if int(v) not in valid]
    if bad:
        raise ValueError(f"Invalid target class values {bad}. Expected subset of {sorted(valid)}. Check that trimap was shifted with `trimap - 1`.")

# Build [C, C] confusion matrix (rows=target, cols=pred)
def compute_confusion_matrix(preds, targets, num_classes=NUM_CLASSES, ignore_index=None):
    p, t = logits_to_preds(preds), _to_np(targets).astype(np.int64, copy=False)
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch after argmax: pred_map={p.shape}, targets={t.shape}")
    validate_targets(t, num_classes, ignore_index)
    pf, tf = p.reshape(-1), t.reshape(-1)
    if ignore_index is not None:
        m = tf != ignore_index; pf, tf = pf[m], tf[m]
    v = (pf >= 0) & (pf < num_classes)
    return np.bincount(num_classes * tf[v] + pf[v], minlength=num_classes**2).reshape(num_classes, num_classes).astype(np.int64)

# Compute mIoU, per-class IoU, and pixel accuracy from confusion matrix
def metrics_from_confusion_matrix(cm, class_names=CLASS_NAMES):
    cm = np.asarray(cm, dtype=np.float64)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Confusion matrix must be square 2D array, got shape {cm.shape}")
    tp, union = np.diag(cm), cm.sum(1) + cm.sum(0) - np.diag(cm)
    per_cls = {n: (float("nan") if union[i] == 0 else float(tp[i] / union[i])) for i, n in enumerate(class_names)}
    vals = [v for v in per_cls.values() if not np.isnan(v)]
    tot = float(cm.sum())
    return {
        "mean_iou": float(np.mean(vals)) if vals else float("nan"),
        "pixel_accuracy": float(tp.sum() / tot) if tot > 0 else float("nan"),
        "per_class_iou": per_cls,
        "iou_pet": per_cls.get("pet", float("nan")),
        "iou_background": per_cls.get("background", float("nan")),
        "iou_border": per_cls.get("border", float("nan")),
        "total_pixels": int(tot),
    }

# One-shot batch metric computation
def compute_batch_metrics(preds_or_logits, targets, num_classes=NUM_CLASSES, class_names=CLASS_NAMES, ignore_index=None):
    return metrics_from_confusion_matrix(compute_confusion_matrix(preds_or_logits, targets, num_classes, ignore_index), class_names)

# Per-image IoU for the pet class (for Mask R-CNN comparison)
def compute_image_pet_iou(pred_mask, target_mask, pet_class=0):
    p, t = logits_to_preds(pred_mask), _to_np(target_mask).astype(np.int64, copy=False)
    if p.shape != t.shape: raise ValueError(f"Shape mismatch: pred={p.shape}, target={t.shape}")
    pp, tp = p == pet_class, t == pet_class
    u = int(np.logical_or(pp, tp).sum())
    return float("nan") if u == 0 else float(np.logical_and(pp, tp).sum() / u)

# Dataset-level confusion-matrix accumulator
@dataclass
class SegmentationMetricAccumulator:
    num_classes: int = NUM_CLASSES
    class_names: tuple = CLASS_NAMES
    ignore_index: int | None = None
    confusion_matrix: np.ndarray = field(init=False)
    num_batches: int = field(default=0, init=False)

    def __post_init__(self):
        if len(self.class_names) != self.num_classes:
            raise ValueError(f"len(class_names)={len(self.class_names)} must match num_classes={self.num_classes}")
        self.reset()

    def reset(self):
        self.confusion_matrix, self.num_batches = np.zeros((self.num_classes, self.num_classes), dtype=np.int64), 0

    def update(self, preds_or_logits, targets):
        self.confusion_matrix += compute_confusion_matrix(preds_or_logits, targets, self.num_classes, self.ignore_index)
        self.num_batches += 1

    def compute(self):
        return {**metrics_from_confusion_matrix(self.confusion_matrix, self.class_names), "num_batches": self.num_batches, "confusion_matrix": self.confusion_matrix.copy()}

# Single-line logging summary
def format_metrics_summary(m, prefix=""):
    return f"{f'[{prefix}] ' if prefix else ''}mIoU={m['mean_iou']:.4f} | pet={m['iou_pet']:.4f}, bg={m['iou_background']:.4f}, border={m['iou_border']:.4f} | pixAcc={m['pixel_accuracy']:.4f}"

# Verify one DataLoader batch matches expected shapes and {0,1,2} labels
def check_batch_alignment(images, targets, expected_size=DEFAULT_IMAGE_SIZE, num_classes=NUM_CLASSES):
    img, tgt = _to_np(images), _to_np(targets)
    if img.ndim != 4 or tgt.ndim != 3: raise ValueError(f"Expected images [B,C,H,W] & targets [B,H,W], got {img.shape} & {tgt.shape}")
    if tuple(img.shape[2:]) != expected_size or tuple(tgt.shape[1:]) != expected_size:
        raise ValueError(f"Expected spatial size {expected_size}, got images={tuple(img.shape[2:])}, targets={tuple(tgt.shape[1:])}")
    if img.shape[0] != tgt.shape[0]: raise ValueError(f"Batch size mismatch: images={img.shape[0]}, targets={tgt.shape[0]}")
    validate_targets(tgt, num_classes)
    u, c = np.unique(tgt, return_counts=True)
    return {"batch_size": int(img.shape[0]), "image_shape": tuple(map(int, img.shape)), "target_shape": tuple(map(int, tgt.shape)), "unique_target_values": [int(v) for v in u], "class_pixel_counts": {int(v): int(n) for v, n in zip(u, c)}, "ok": True}
