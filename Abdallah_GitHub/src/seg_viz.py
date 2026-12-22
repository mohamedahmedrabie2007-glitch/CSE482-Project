"""Visualization and Table 2.2 CSV/Markdown logging helpers for Semantic Segmentation."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches, matplotlib.pyplot as plt, numpy as np, pandas as pd
from seg_metrics import CLASS_NAMES, compute_image_pet_iou

# Colormap (0=pet, 1=background, 2=border), ImageNet stats, and Table 2.2 schema
TRIMAP_COLORS = np.array([[231, 111, 81], [29, 53, 87], [244, 211, 94]], dtype=np.uint8)
TRIMAP_HEX = ["#E76F51", "#1D3557", "#F4D35E"]
IMAGENET_MEAN, IMAGENET_STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
TABLE_2_2_COLUMNS = [
    "run_name", "model_name", "split", "lr", "epochs_max", "best_epoch", "patience", "seed",
    "mean_iou", "iou_pet", "iou_background", "iou_border", "pixel_accuracy",
    "train_time_sec", "inference_time_sec", "ms_per_image", "num_images", "is_best_val", "checkpoint_path",
]

# Convert 2D mask {0,1,2} to RGB uint8 image
def colorize_mask(mask, colors=TRIMAP_COLORS):
    m = np.asarray(mask, dtype=np.int64)
    if m.ndim != 2: raise ValueError(f"Expected 2D mask (H, W), got shape {m.shape}")
    return colors[np.clip(m, 0, len(colors) - 1)]

# Convert CHW/HWC float or uint8 image to displayable uint8 HWC
def to_display_image(image, unnormalize=True, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    a = np.asarray(image)
    if a.ndim != 3: raise ValueError(f"Expected 3D image array, got shape {a.shape}")
    if a.shape[0] in (1, 3) and a.shape[2] not in (1, 3): a = np.transpose(a, (1, 2, 0))
    if a.dtype == np.uint8: return a
    a = a.astype(np.float32)
    if unnormalize and (a.min() < -0.05 or a.max() > 1.05): a = a * std.reshape(1, 1, 3) + mean.reshape(1, 1, 3)
    elif a.max() > 1.5: a = a / 255.0
    return (np.clip(a, 0.0, 1.0) * 255.0).round().astype(np.uint8)

# Plot side-by-side grid: Image | Ground Truth | Prediction (| Overlay)
def plot_predictions_grid(images, targets, preds, save_path, image_ids=None, title="Semantic Segmentation: Ground Truth vs Prediction", unnormalize=True, max_samples=8, show_overlay=False):
    save_path = Path(save_path); save_path.parent.mkdir(parents=True, exist_ok=True)
    n = min(len(images), len(targets), len(preds), max_samples)
    if n == 0: raise ValueError("Cannot plot empty sample list.")
    titles = ["Input Image", "Ground Truth", "Prediction"] + (["Pred Overlay"] if show_overlay else [])
    nc = len(titles)
    fig, axes = plt.subplots(n, nc, figsize=(3.2 * nc, 3.0 * n), squeeze=False)
    for r in range(n):
        img = to_display_image(images[r], unnormalize)
        gt, pr = np.asarray(targets[r], np.int64), np.asarray(preds[r], np.int64)
        pr_rgb = colorize_mask(pr)
        axes[r, 0].imshow(img); axes[r, 1].imshow(colorize_mask(gt)); axes[r, 2].imshow(pr_rgb)
        if image_ids is not None: axes[r, 0].set_ylabel(str(image_ids[r]), fontsize=9, fontweight="bold")
        axes[r, 2].set_xlabel(f"pet IoU={compute_image_pet_iou(pr, gt):.3f} | acc={(pr == gt).mean():.3f}", fontsize=8)
        if show_overlay: axes[r, 3].imshow(np.clip(0.55 * img + 0.45 * pr_rgb, 0, 255).astype(np.uint8))
        for c in range(nc):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0: axes[r, c].set_title(titles[c], fontsize=11, fontweight="bold")
    handles = [mpatches.Patch(color=TRIMAP_HEX[i], label=f"{i}: {CLASS_NAMES[i]}") for i in range(len(CLASS_NAMES))]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, frameon=True, fontsize=9)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02 if n <= 2 else 1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.965]); fig.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return save_path

# Load history from JSON (Ahmed Hatem's history.json), CSV, DataFrame, or list of dicts
def _load_history_df(history):
    if isinstance(history, (str, Path)):
        p = Path(history)
        if p.suffix.lower() == ".json":
            import json
            raw = json.loads(p.read_text(encoding="utf-8"))
            h = raw.get("history", raw)
            return pd.DataFrame(h), raw.get("best_epoch")
        return pd.read_csv(p), None
    return (history.copy() if isinstance(history, pd.DataFrame) else pd.DataFrame(list(history))), None

# Plot train/val loss and validation mIoU/pixel accuracy over epochs
def plot_training_curves(history, save_path, title="Semantic Segmentation Training Curves"):
    save_path = Path(save_path); save_path.parent.mkdir(parents=True, exist_ok=True)
    df, best_ep = _load_history_df(history)
    if df.empty: raise ValueError("Training history is empty.")
    ep = df["epoch"].values if "epoch" in df.columns else np.arange(1, len(df) + 1)
    has_metrics = any(c in df.columns for c in ("val_miou", "val_mean_iou", "train_miou", "val_pixel_acc", "val_pix_acc", "val_iou_pet"))
    fig, axes = plt.subplots(1, 2 if has_metrics else 1, figsize=(11 if has_metrics else 6.8, 4.2), squeeze=False)
    ax0 = axes[0, 0]
    # Loss subplot
    for col, lbl, mk in [("train_loss", "Train Loss", "o"), ("val_loss", "Val Loss", "s")]:
        if col in df.columns: ax0.plot(ep, df[col], marker=mk, label=lbl, lw=1.8)
    if best_ep is not None: ax0.axvline(best_ep, color="#E76F51", ls="--", lw=1.3, label=f"Best epoch ({best_ep})")
    ax0.set(title="Cross-Entropy Loss", xlabel="Epoch", ylabel="Loss"); ax0.grid(True, alpha=0.3); ax0.legend()
    # Metric subplot (only if logged in history)
    if has_metrics:
        ax1 = axes[0, 1]
        for col, lbl, kw in [
            ("val_miou", "Val mIoU", dict(marker="o", lw=1.8)), ("val_mean_iou", "Val mIoU", dict(marker="o", lw=1.8)),
            ("train_miou", "Train mIoU", dict(ls="--", lw=1.4)), ("val_pixel_acc", "Val Pixel Acc", dict(marker="^", lw=1.5)),
            ("val_pix_acc", "Val Pixel Acc", dict(marker="^", lw=1.5)), ("val_iou_pet", "Val Pet IoU", dict(ls=":", lw=1.4)),
        ]:
            if col in df.columns: ax1.plot(ep, df[col], label=lbl, **kw)
        ax1.set(title="Validation Metrics", xlabel="Epoch", ylabel="Score", ylim=(0, 1.05)); ax1.grid(True, alpha=0.3); ax1.legend()
    fig.suptitle(title, fontsize=13, fontweight="bold"); fig.tight_layout(); fig.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return save_path

# Bar chart comparing VAL mIoU and per-class IoUs across tuning trials
def plot_tuning_comparison(tuning_df, save_path, title="Semantic Segmentation Tuning (VAL)"):
    save_path = Path(save_path); save_path.parent.mkdir(parents=True, exist_ok=True)
    df = tuning_df.copy()
    if "split" in df.columns and not df[df["split"].str.lower() == "val"].empty: df = df[df["split"].str.lower() == "val"]
    if df.empty: raise ValueError("No VAL rows found to plot.")
    df = df.sort_values("mean_iou", ascending=False).reset_index(drop=True)
    x, w = np.arange(len(df)), 0.2
    fig, ax = plt.subplots(figsize=(max(8, 1.8 * len(df)), 4.6))
    for i, (col, lbl, clr) in enumerate([("mean_iou", "mIoU", "#2A9D8F"), ("iou_pet", "Pet IoU", TRIMAP_HEX[0]), ("iou_background", "Bg IoU", TRIMAP_HEX[1]), ("iou_border", "Border IoU", TRIMAP_HEX[2])]):
        ax.bar(x + (i - 1.5) * w, df[col], w, label=lbl, color=clr)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['run_name']}\n(lr={r.get('lr', '?')}, ep={r.get('best_epoch', r.get('epochs_max', '?'))})" for _, r in df.iterrows()], rotation=15, ha="right", fontsize=8.5)
    ax.set(ylim=(0, 1.05), ylabel="IoU Score", title=title); ax.grid(True, axis="y", alpha=0.3); ax.legend(ncol=4, loc="upper right", fontsize=8.5)
    fig.tight_layout(); fig.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return save_path

# Build a normalized Table 2.2 dictionary row
def make_table_2_2_row(*, run_name, model_name, split, metrics, lr="", epochs_max="", best_epoch="", patience="", seed="", train_time_sec=None, inference_time_sec=None, num_images=None, is_best_val=False, checkpoint_path=""):
    return {
        "run_name": run_name, "model_name": model_name, "split": split.upper(), "lr": lr, "epochs_max": epochs_max,
        "best_epoch": best_epoch, "patience": patience, "seed": seed,
        "mean_iou": round(float(metrics["mean_iou"]), 6), "iou_pet": round(float(metrics["iou_pet"]), 6),
        "iou_background": round(float(metrics["iou_background"]), 6), "iou_border": round(float(metrics["iou_border"]), 6),
        "pixel_accuracy": round(float(metrics["pixel_accuracy"]), 6),
        "train_time_sec": round(float(train_time_sec), 3) if train_time_sec is not None else "",
        "inference_time_sec": round(float(inference_time_sec), 3) if inference_time_sec is not None else "",
        "ms_per_image": round((float(inference_time_sec) * 1000.0) / int(num_images), 3) if inference_time_sec is not None and num_images else "",
        "num_images": num_images if num_images is not None else "", "is_best_val": bool(is_best_val), "checkpoint_path": str(checkpoint_path),
    }

# Write or append Table 2.2 rows to CSV
def write_results_csv(rows, csv_path, columns=TABLE_2_2_COLUMNS, append=False):
    csv_path = Path(csv_path); csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = not (append and csv_path.exists() and csv_path.stat().st_size > 0)
    with csv_path.open("a" if append else "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        if header: w.writeheader()
        w.writerows(rows)
    return csv_path

# Render a clean Markdown table from Table 2.2 CSV
def save_table_2_2_markdown(csv_path, md_path):
    df, md_path = pd.read_csv(csv_path), Path(md_path); md_path.parent.mkdir(parents=True, exist_ok=True)
    keep = ["run_name", "model_name", "split", "lr", "best_epoch", "mean_iou", "iou_pet", "iou_background", "iou_border", "pixel_accuracy", "train_time_sec", "ms_per_image", "is_best_val"]
    cols = [c for c in keep if c in df.columns]
    fmt_cols = {"mean_iou", "iou_pet", "iou_background", "iou_border", "pixel_accuracy"}
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df[cols].iterrows():
        lines.append("| " + " | ".join("" if isinstance(r[c], float) and np.isnan(r[c]) else (f"{r[c]:.4f}" if isinstance(r[c], float) and c in fmt_cols else str(r[c])) for c in cols) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path
