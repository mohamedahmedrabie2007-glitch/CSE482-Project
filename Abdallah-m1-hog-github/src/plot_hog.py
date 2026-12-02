import csv
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

from hog_features import (
    DEFAULT_BINS,
    DEFAULT_BLOCK_SIZE,
    DEFAULT_CELL_SIZE,
    _to_gray_float32,
    compute_gradients,
    compute_hog_blocks,
    extract_hog_pair,
)


def render_hog_glyphs(
    cell_hists: np.ndarray,
    cell_size: int = DEFAULT_CELL_SIZE,
    bins: int = DEFAULT_BINS,
) -> np.ndarray:
    """Render HOG cell orientation histograms as line segments perpendicular to gradient direction."""
    n_cells_y, n_cells_x, _ = cell_hists.shape
    canvas = np.zeros((n_cells_y * cell_size, n_cells_x * cell_size), dtype=np.float32)

    max_val = float(np.max(cell_hists))
    if max_val <= 1e-12:
        return canvas

    half = cell_size / 2.0
    radius = half * 0.9
    bin_width = np.pi / bins

    for cy in range(n_cells_y):
        center_y = cy * cell_size + half
        for cx in range(n_cells_x):
            center_x = cx * cell_size + half
            hist = cell_hists[cy, cx] / max_val
            for b in range(bins):
                weight = float(hist[b])
                if weight <= 0.02:
                    continue
                # Rotate gradient angle by 90 deg so segments trace visual edges
                theta = (b + 0.5) * bin_width + np.pi / 2.0
                dx = np.cos(theta) * radius * weight
                dy = np.sin(theta) * radius * weight

                x1 = int(round(center_x - dx))
                y1 = int(round(center_y - dy))
                x2 = int(round(center_x + dx))
                y2 = int(round(center_y + dy))
                cv2.line(canvas, (x1, y1), (x2, y2), color=weight, thickness=1, lineType=cv2.LINE_AA)

    return canvas


def main(size: int = 96):
    os.makedirs("results", exist_ok=True)

    samples = {}
    with open("splits/train.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            breed = row["breed"]
            if breed not in samples and os.path.exists(row["image_path"]):
                samples[breed] = row["image_path"]
            if len(samples) == 3:
                break

    if not samples:
        raise FileNotFoundError("No images found in data/images/.")

    # Figure 1: Original image, gradient magnitude, and HOG orientation glyphs
    fig, axes = plt.subplots(len(samples), 3, figsize=(11, 9))
    for row_idx, (breed, img_path) in enumerate(samples.items()):
        rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        gray_f = _to_gray_float32(rgb)
        mag, _ = compute_gradients(gray_f)
        _, cell_hists = compute_hog_blocks(
            rgb, cell_size=DEFAULT_CELL_SIZE, block_size=DEFAULT_BLOCK_SIZE, bins=DEFAULT_BINS
        )
        hog_vis = render_hog_glyphs(cell_hists, cell_size=DEFAULT_CELL_SIZE, bins=DEFAULT_BINS)

        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].set_title(f"{breed} ({size}x{size})")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(mag, cmap="inferno")
        axes[row_idx, 1].set_title("Gradient Magnitude")
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(hog_vis, cmap="gray")
        axes[row_idx, 2].set_title("HOG Orientations (8x8 cells, 9 bins)")
        axes[row_idx, 2].axis("off")

    plt.tight_layout()
    plt.savefig("results/fig_hog_examples.png", dpi=200)
    plt.close()

    # Figure 2: Pooled HOG regional orientation profiles across breeds
    region_names = ("Global", "Top-Left", "Top-Right", "Bottom-Left", "Bottom-Right")
    fig, axes = plt.subplots(len(samples), 2, figsize=(11, 8))
    angles = [f"{b * 20}°" for b in range(DEFAULT_BINS)]

    for row_idx, (breed, img_path) in enumerate(samples.items()):
        rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        _, pooled = extract_hog_pair(rgb)

        # Reshape (5 regions, 4 cells/block, 9 bins) and average across the 4 block cells
        pooled_reshaped = pooled.reshape(5, 4, DEFAULT_BINS).mean(axis=1)

        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].set_title(breed)
        axes[row_idx, 0].axis("off")

        im = axes[row_idx, 1].imshow(pooled_reshaped, cmap="viridis", aspect="auto")
        axes[row_idx, 1].set_yticks(range(5))
        axes[row_idx, 1].set_yticklabels(region_names)
        axes[row_idx, 1].set_xticks(range(DEFAULT_BINS))
        axes[row_idx, 1].set_xticklabels(angles)
        axes[row_idx, 1].set_title("Pooled HOG Orientation Profile (180-d)")
        fig.colorbar(im, ax=axes[row_idx, 1], fraction=0.03, pad=0.04)

    plt.tight_layout()
    plt.savefig("results/fig_hog_pooled_profiles.png", dpi=200)
    plt.close()
    print("Saved HOG visualisations to results/")


if __name__ == "__main__":
    main()
