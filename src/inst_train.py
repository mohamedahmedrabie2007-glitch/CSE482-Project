"""Training and evaluation loops for Mask R-CNN (written by hand, as the brief requires).

Loss: torchvision's built-in multi-task loss, the sum of
    loss_objectness, loss_rpn_box_reg   (region proposal network)
    loss_classifier, loss_box_reg       (box head)
    loss_mask                           (mask head, per-pixel binary cross-entropy on 28 x 28 masks)
Optimiser: SGD with momentum, linear warm-up over the first iterations of epoch 1, then a cosine schedule.
Model selection: the epoch with the best VAL mask AP (0.5:0.95) is kept (early stopping on VAL mask AP).
Training runs in fp32 (no mixed precision) to keep the detection losses numerically safe.
"""
import copy
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from inst_dataset import PetInstanceDataset, collate_fn
from inst_metrics import ap_summary, binary_iou, make_ap_metric, postprocess, targets_for_metric, top1_mask

LOSS_KEYS = ("loss_classifier", "loss_box_reg", "loss_mask", "loss_objectness", "loss_rpn_box_reg")


# ---------------------------------------------------------------- reproducibility
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def make_loaders(data_root, splits_dir="splits", batch_size=8, num_workers=2, seed=42, size=256, merge_border=True):
    """TRAIN (shuffled, flipped), VAL and TEST loaders from the Milestone 1 split CSVs."""
    datasets = {
        name: PetInstanceDataset(os.path.join(splits_dir, f"{name}.csv"), data_root, train=(name == "train"),
                                 size=size, merge_border=merge_border)
        for name in ("train", "val", "test")
    }
    g = torch.Generator()
    g.manual_seed(seed)
    loaders = {
        name: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=collate_fn,
            worker_init_fn=seed_worker,
            generator=g if name == "train" else None,
            persistent_workers=num_workers > 0,
        )
        for name, ds in datasets.items()
    }
    return datasets, loaders


def _to_device(images, targets, device):
    images = [im.to(device, non_blocking=True) for im in images]
    targets = [{k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in t.items()}
               for t in targets]
    return images, targets


# ---------------------------------------------------------------- one pass
def train_one_epoch(model, loader, optimizer, device, warmup_iters: int = 0, warmup_factor: float = 0.001):
    """One TRAIN epoch. With warmup_iters > 0 the learning rate ramps linearly from warmup_factor x base
    to base over that many iterations (used in epoch 1 only). Returns the mean of each loss term and the total."""
    model.train()
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    sums = {k: 0.0 for k in LOSS_KEYS + ("loss_total",)}
    n = 0
    for it, (images, targets) in enumerate(loader):
        if it < warmup_iters:
            f = warmup_factor + (1 - warmup_factor) * it / warmup_iters
            for g, base in zip(optimizer.param_groups, base_lrs):
                g["lr"] = base * f
        elif it == warmup_iters and warmup_iters > 0:
            for g, base in zip(optimizer.param_groups, base_lrs):
                g["lr"] = base
        images, targets = _to_device(images, targets, device)
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"Loss is {loss.item()} at iteration {it}: {({k: v.item() for k, v in loss_dict.items()})}. "
                                     "Lower the learning rate.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        for k in LOSS_KEYS:
            sums[k] += loss_dict[k].item()
        sums["loss_total"] += loss.item()
        n += 1
    for g, base in zip(optimizer.param_groups, base_lrs):   # leave the base learning rate for the scheduler
        g["lr"] = base
    return {k: v / n for k, v in sums.items()}


@torch.no_grad()
def evaluate(model, loader, device, mask_threshold: float = 0.5, per_image: bool = False):
    """Box and mask AP on a split. With per_image=True also returns, for every image in loader order,
    the pet IoU of the top-scoring detection, its score and the number of detections."""
    model.eval()
    metric = make_ap_metric()
    rows = []
    for images, targets in loader:
        outputs = model([im.to(device, non_blocking=True) for im in images])
        preds = postprocess(outputs, mask_threshold)
        gts = targets_for_metric(targets)
        metric.update(preds, gts)
        if per_image:
            for p, t in zip(preds, gts):
                truth = t["masks"][0].numpy() if t["masks"].shape[0] > 0 else np.zeros(t["masks"].shape[1:], dtype=bool)
                rows.append({
                    "pet_iou": binary_iou(top1_mask(p, truth.shape), truth),
                    "top_score": float(p["scores"].max()) if p["scores"].numel() else 0.0,
                    "n_detections": int(p["scores"].numel()),
                })
    return ap_summary(metric.compute()), rows


# ---------------------------------------------------------------- full run
def fit(model, train_loader, val_loader, device, lr, momentum=0.9, weight_decay=1e-4, max_epochs=15, patience=4,
        warmup_iters=200, ckpt_path=None, log=print):
    """Train, early-stop on VAL mask AP, keep the best-VAL weights (also saved to ckpt_path).
    Returns (history, best, train_time_sec). If the loss becomes NaN/inf after a usable epoch, training stops and the
    best epoch so far is kept (best["diverged_at_epoch"] records it); if it happens in epoch 1, FloatingPointError is raised."""
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    warmup = min(warmup_iters, len(train_loader) - 1)

    history, best, best_state, bad_epochs = [], {"val_mask_AP": -1.0, "epoch": 0}, None, 0
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        te = time.time()
        try:
            tr = train_one_epoch(model, train_loader, optimizer, device, warmup_iters=warmup if epoch == 1 else 0)
        except FloatingPointError as e:
            log(f"Training diverged in epoch {epoch}: {e}")
            if best_state is None:          # nothing usable yet: let the caller record this run as diverged
                raise
            best["diverged_at_epoch"] = epoch
            break
        va, _ = evaluate(model, val_loader, device)
        scheduler.step()
        row = {"epoch": epoch, "lr": lr, **{f"train_{k}": v for k, v in tr.items()},
               **{f"val_{k}": v for k, v in va.items()}, "epoch_time_sec": time.time() - te}
        history.append(row)
        improved = va["mask_AP"] > best["val_mask_AP"]
        log(f"lr={lr:g} | epoch {epoch:02d}/{max_epochs} | train loss {tr['loss_total']:.4f} "
            f"(mask {tr['loss_mask']:.4f}) | VAL box AP {va['box_AP']:.4f} AP50 {va['box_AP50']:.4f} | "
            f"mask AP {va['mask_AP']:.4f} AP50 {va['mask_AP50']:.4f} | {row['epoch_time_sec']:.0f}s"
            + (" *" if improved else ""))
        if improved:
            best = {"epoch": epoch, **{f"val_{k}": v for k, v in va.items()}}
            best_state = copy.deepcopy(model.state_dict())
            if ckpt_path:
                torch.save(best_state, ckpt_path)
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log(f"Early stopping at epoch {epoch}; best VAL mask AP {best['val_mask_AP']:.4f} at epoch {best['epoch']}")
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    best["epochs_run"] = len(history)
    return history, best, train_time


# ---------------------------------------------------------------- cost
@torch.no_grad()
def inference_ms_per_image(model, images, device, n_warmup: int = 5, n_iters: int = 30):
    """Time per image in ms for one forward pass over a batch of real images (a list of (3, H, W) tensors),
    including Mask R-CNN's internal resize / normalisation and its post-processing (box decoding, NMS,
    mask pasting). Data loading is not included."""
    model.eval()
    images = [im.to(device) for im in images]
    for _ in range(n_warmup):
        model(images)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        model(images)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (n_iters * len(images)) * 1000
