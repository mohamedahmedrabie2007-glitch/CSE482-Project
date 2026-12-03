import csv
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from color_texture import extract_colour, extract_glcm, extract_lbp
from hog_features import extract_hog_pair
from knn import accuracy_score, one_nn_predict
from preprocessing import (
    contrast_stretching,
    gaussian_filter,
    histogram_equalization,
    mean_filter,
    median_filter,
    normalize_image,
    resize_image,
)


def load_split_csv(csv_path: str) -> list[dict]:
    """Read splits/train.csv or splits/val.csv."""
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_raw_rgb_images(rows: list[dict]) -> tuple[list[np.ndarray], np.ndarray]:
    """Load all RGB images and integer labels for a split."""
    images = []
    labels = []
    for row in rows:
        bgr = cv2.imread(row["image_path"])
        if bgr is None:
            raise FileNotFoundError(
                f"Could not read {row['image_path']}. Make sure dataset images exist in data/images/."
            )
        images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        labels.append(int(row["label"]))
    return images, np.array(labels, dtype=np.int64)


def extract_all_handcrafted(rgb: np.ndarray, gray: np.ndarray | None = None) -> np.ndarray:
    """Extract concatenated Method 1 features: colour + lbp + glcm + hog + pooled_hog."""
    if gray is None:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    c_vec = extract_colour(rgb)
    l_vec = extract_lbp(gray)
    g_vec = extract_glcm(gray)
    h_vec, p_vec = extract_hog_pair(gray)
    return np.concatenate([c_vec, l_vec, g_vec, h_vec, p_vec]).astype(np.float32)


def _norm_hsv_v_to_rgb(rgb: np.ndarray) -> np.ndarray:
    """Apply per-image min-max normalisation to the HSV V channel and return uint8 RGB."""
    hsv_norm = normalize_image(rgb, color_space="hsv", method="minmax")
    hsv_u8 = np.empty_like(rgb, dtype=np.uint8)
    hsv_u8[:, :, 0] = np.clip(np.round(hsv_norm[:, :, 0]), 0, 179).astype(np.uint8)
    hsv_u8[:, :, 1] = np.clip(np.round(hsv_norm[:, :, 1]), 0, 255).astype(np.uint8)
    hsv_u8[:, :, 2] = np.clip(np.round(hsv_norm[:, :, 2] * 255.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv_u8, cv2.COLOR_HSV2RGB)


def evaluate_config(
    name: str,
    category: str,
    train_raw: list[np.ndarray],
    y_train: np.ndarray,
    val_raw: list[np.ndarray],
    y_val: np.ndarray,
    size: int = 96,
    rgb_transform=None,
    gray_transform=None,
) -> dict:
    """
    Apply resizing + one preprocessing step to TRAIN and VAL, extract fixed handcrafted
    descriptors, and evaluate 1-NN accuracy on VAL.
    """
    print(f"\n--- Running config: {name} (size={size}x{size}) ---")
    total_sec = 0.0
    total_imgs = 0

    def _process_split(raw_imgs: list[np.ndarray], split_label: str) -> np.ndarray:
        nonlocal total_sec, total_imgs
        feats = []
        n = len(raw_imgs)
        for idx, img in enumerate(raw_imgs):
            t0 = time.perf_counter()
            rgb = resize_image(img, target_size=(size, size))

            if rgb_transform is not None:
                rgb = rgb_transform(rgb)

            if gray_transform is not None:
                gray = gray_transform(rgb)
            else:
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

            vec = extract_all_handcrafted(rgb, gray=gray)
            total_sec += time.perf_counter() - t0
            total_imgs += 1
            feats.append(vec)

            if (idx + 1) % 500 == 0 or (idx + 1) == n:
                elapsed_ms = (total_sec / total_imgs) * 1000.0
                print(f"  [{split_label}] {idx + 1}/{n}  ({elapsed_ms:.2f} ms/img)")

        return np.vstack(feats).astype(np.float32)

    X_train = _process_split(train_raw, "TRAIN")
    X_val = _process_split(val_raw, "VAL")

    preds = one_nn_predict(X_train, y_train, X_val, standardize=True)
    val_acc = accuracy_score(y_val, preds)
    ms_per_img = (total_sec / max(1, total_imgs)) * 1000.0

    result = {
        "config": name,
        "category": category,
        "resolution": f"{size}x{size}",
        "val_acc_1nn": round(val_acc, 4),
        "feature_count": int(X_train.shape[1]),
        "ms_per_image": round(ms_per_img, 3),
    }
    print(
        f"  => {name}: VAL 1-NN acc = {val_acc:.4f}, "
        f"features = {X_train.shape[1]}, time = {ms_per_img:.2f} ms/img"
    )
    return result


def plot_ablation_results(results: list[dict], save_path: str) -> None:
    """Save bar chart of 1-NN VAL accuracy for each preprocessing change."""
    names = [r["config"] for r in results]
    accs = [r["val_acc_1nn"] * 100.0 for r in results]
    baseline_acc = accs[0]

    color_map = {
        "Baseline": "#4C72B0",
        "Filtering": "#DD8452",
        "Contrast": "#55A868",
        "Normalisation": "#8172B3",
        "Resizing": "#C44E52",
    }
    colors = [color_map.get(r["category"], "#4C72B0") for r in results]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    bars = ax.bar(range(len(names)), accs, color=colors, edgecolor="black", linewidth=0.6)
    ax.axhline(baseline_acc, color="gray", linestyle="--", linewidth=1.1, label=f"Baseline ({baseline_acc:.2f}%)")

    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.3,
            f"{acc:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("VAL 1-NN Accuracy (%)")
    ax.set_title("Table 1.1: 1-NN VAL Accuracy per Preprocessing Change (Handcrafted Features)")
    ax.set_ylim(0, max(accs) + 5.0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"Saved figure to {save_path}")


def main():
    os.makedirs("results", exist_ok=True)

    print("Loading TRAIN and VAL images into memory...")
    train_rows = load_split_csv("splits/train.csv")
    val_rows = load_split_csv("splits/val.csv")
    train_raw, y_train = load_raw_rgb_images(train_rows)
    val_raw, y_val = load_raw_rgb_images(val_rows)
    print(f"Loaded {len(train_raw)} TRAIN and {len(val_raw)} VAL images.")

    # One change at a time relative to the 96x96 baseline
    configs = [
        ("baseline_96x96", "Baseline", 96, None, None),
        ("filter_mean_k3", "Filtering", 96, lambda im: mean_filter(im, k=3), None),
        ("filter_gaussian_k3", "Filtering", 96, lambda im: gaussian_filter(im, k=3, sigma=1.0), None),
        ("filter_median_k3", "Filtering", 96, lambda im: median_filter(im, k=3), None),
        ("contrast_stretching", "Contrast", 96, lambda im: contrast_stretching(im, 0, 255), None),
        ("hist_equalization", "Contrast", 96, histogram_equalization, None),
        ("norm_minmax_hsv", "Normalisation", 96, _norm_hsv_v_to_rgb, None),
        (
            "norm_minmax_gray",
            "Normalisation",
            96,
            None,
            lambda im: normalize_image(im, color_space="gray", method="minmax"),
        ),
        ("resize_128x128", "Resizing", 128, None, None),
        ("resize_64x64", "Resizing", 64, None, None),
    ]

    results = []
    for name, category, size, rgb_tf, gray_tf in configs:
        res = evaluate_config(
            name=name,
            category=category,
            train_raw=train_raw,
            y_train=y_train,
            val_raw=val_raw,
            y_val=y_val,
            size=size,
            rgb_transform=rgb_tf,
            gray_transform=gray_tf,
        )
        results.append(res)

    csv_path = "results/table_1_1_preprocessing.csv"
    fieldnames = ["config", "category", "resolution", "val_acc_1nn", "feature_count", "ms_per_image"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved Table 1.1 to {csv_path}")

    plot_ablation_results(results, "results/fig_preprocessing_ablation.png")

    best = max(results, key=lambda r: r["val_acc_1nn"])
    print(
        f"\nBest preprocessing config on VAL: {best['config']} "
        f"(1-NN VAL acc = {best['val_acc_1nn']:.4f}, features = {best['feature_count']}, "
        f"time = {best['ms_per_image']:.2f} ms/img)"
    )


if __name__ == "__main__":
    main()
