import numpy as np
import cv2
import matplotlib.pyplot as plt

def mean_filter(img, k=3):
    H, W = img.shape[:2]
    pad = k // 2
    img_pad = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect").astype(np.float32)
    output = np.zeros_like(img, dtype=np.float32)
    for y in range(H):
        for x in range(W):
            window = img_pad[y:y + k, x:x + k]
            output[y, x] = np.mean(window, axis=(0, 1))
    return np.clip(output, 0, 255).astype(np.uint8)
  
def median_filter(img, k=3):
    H, W = img.shape[:2]
    pad = k // 2
    img_pad = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect").astype(np.float32)
    output = np.zeros_like(img, dtype=np.float32)
    for y in range(H):
        for x in range(W):
            window = img_pad[y:y + k, x:x + k]
            output[y, x] = np.median(window, axis=(0, 1))
    return np.clip(output, 0, 255).astype(np.uint8)

def gaussian_filter(img, k=3, sigma=1.0):
    H, W = img.shape[:2]
    pad = k // 2
    img_pad = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect").astype(np.float32)
    output = np.zeros_like(img, dtype=np.float32)

    # Create Gaussian kernel
    ax = np.arange(-pad, pad + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    kernel /= np.sum(kernel)

    for y in range(H):
        for x in range(W):
            window = img_pad[y:y + k, x:x + k]
            output[y, x] = np.sum(window * kernel[:, :, np.newaxis], axis=(0, 1))
    return np.clip(output, 0, 255).astype(np.uint8)

def contrast_stretching(img, s_min = 0, s_max = 255):
    r = img.astype(np.float32)
    r_min = np.min(img)
    r_max = np.max(img)
    if r_min == r_max:
        return img
    s = s_min + ((r - r_min)/(r_max - r_min)) * (s_max - s_min)
    return np.clip(s, 0, 255).astype(np.uint8)

def gamma_correction(img, gamma=1.0, s_min = 0, s_max = 255):
    r = img.astype(np.float32)
    r_min = np.min(img)
    r_max = np.max(img)
    if r_min == r_max:
        return img
    s = s_min + ((r**gamma - r_min**gamma)/(r_max**gamma - r_min**gamma)) * (s_max - s_min)
    return np.clip(s, 0, 255).astype(np.uint8)

def histogram_equalization(img):
    # Convert RGB to YCrCb so we only equalize the brightness (Y) channel
    ycrcb = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    Y = ycrcb[:, :, 0]

    # 1. Count occurrences of each intensity 0..255
    hist = np.bincount(Y.flatten(), minlength=256)

    # 2. Compute PDF (probabilities) and 3. CDF (running sum)
    pdf = hist / Y.size
    cdf = np.cumsum(pdf)

    # 4. Build the 0..255 lookup table and map the Y channel
    lut = np.round(cdf * 255).astype(np.uint8)
    ycrcb[:, :, 0] = lut[Y]

    # Convert back to RGB
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)

def normalize_image(img, color_space="gray", method="minmax"):
    # 1. Convert to the requested color space and pick the intensity channel
    if color_space == "gray":
        if img.ndim == 3:
            target = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        else:
            target = img.astype(np.float32)
    elif color_space == "hsv":
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        target = hsv[:, :, 2]  # V (Value/brightness) channel
    else:
        raise ValueError("color_space must be 'gray' or 'hsv'")

    # 2. Normalize the target intensity channel
    if method == "minmax":
        min_val = np.min(target)
        max_val = np.max(target)
        if max_val == min_val:
            norm_target = np.zeros_like(target)
        else:
            norm_target = (target - min_val) / (max_val - min_val)
    elif method == "zscore":
        mean = np.mean(target)
        std = np.std(target)
        if std == 0:
            norm_target = np.zeros_like(target)
        else:
            norm_target = (target - mean) / std
    else:
        raise ValueError("method must be 'minmax' or 'zscore'")

    # 3. Return the normalized grayscale image or the HSV image with updated V
    if color_space == "hsv":
        hsv[:, :, 2] = norm_target
        return hsv
    return norm_target

def resize_image(img, target_size=(128, 128)):
    new_h, new_w = target_size
    H, W = img.shape[:2]
    img_float = img.astype(np.float32)

    # 1. Map destination pixel centers back to source coordinates
    y_src = np.clip((np.arange(new_h) + 0.5) * (H / new_h) - 0.5, 0, H - 1)
    x_src = np.clip((np.arange(new_w) + 0.5) * (W / new_w) - 0.5, 0, W - 1)

    # 2. Find the 4 surrounding integer pixel indices
    y0 = np.floor(y_src).astype(np.int32)
    x0 = np.floor(x_src).astype(np.int32)
    y1 = np.minimum(y0 + 1, H - 1)
    x1 = np.minimum(x0 + 1, W - 1)

    # 3. Compute fractional interpolation weights
    wy = (y_src - y0)[:, np.newaxis]
    wx = (x_src - x0)[np.newaxis, :]
    if img.ndim == 3:
        wy = wy[:, :, np.newaxis]
        wx = wx[:, :, np.newaxis]

    # 4. Build 2D index grids and perform bilinear interpolation
    yy0, xx0 = np.meshgrid(y0, x0, indexing="ij")
    yy1, xx1 = np.meshgrid(y1, x1, indexing="ij")

    top = img_float[yy0, xx0] * (1.0 - wx) + img_float[yy0, xx1] * wx
    bottom = img_float[yy1, xx0] * (1.0 - wx) + img_float[yy1, xx1] * wx
    resized = top * (1.0 - wy) + bottom * wy

    if img.dtype == np.uint8:
        return np.clip(np.round(resized), 0, 255).astype(np.uint8)
    return resized.astype(np.float32)

def plot_intensity_hist(ax, image):
    if image.dtype == np.uint8:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        hist = np.bincount(gray.ravel(), minlength=256)
        ax.plot(range(256), hist, color="black", linewidth=1.2)
        ax.set_xlim(0, 255)
        ax.set_xlabel("Intensity (0–255)")
    else:
        ax.hist(image.ravel(), bins=64, color="black", alpha=0.8)
        ax.set_xlabel("Normalized Intensity")
    ax.set_ylabel("Pixel Count")

# ---------------------------------------------------------------------------
# Figures: example images and their histograms before and after each step
# ---------------------------------------------------------------------------
# TRAIN images from three different breeds. Every step is shown at the working
# resolution used for the handcrafted features (96x96, from-scratch bilinear resize),
# with the same settings as the preprocessing ablation (filters k=3, Gaussian sigma=1.0).
EXAMPLE_IMAGES = [
    "data/images/Abyssinian_128.jpg",
    "data/images/beagle_101.jpg",
    "data/images/Persian_101.jpg",
]
WORK_SIZE = (96, 96)


def load_rgb(path):
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(f"Could not read {path}. Run from the repo root with data/images/ present.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def show_image(ax, image, title=None):
    if image.ndim == 2:
        ax.imshow(image, cmap="gray")
    else:
        ax.imshow(image)
    if title:
        ax.set_title(title, fontsize=10)
    ax.axis("off")


def before_after_figure(originals, steps, save_path, suptitle, prepare=None):
    """
    One image row and one histogram row per example image.
    Columns: the original, then one column per (label, function) in `steps`.
    `prepare` is applied to each original first (e.g. resizing to the working size);
    the resizing figure passes prepare=None so each step starts from the full image.
    """
    n_cols = 1 + len(steps)
    n_rows = 2 * len(originals)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.6 * n_rows))
    for i, original in enumerate(originals):
        base = prepare(original) if prepare is not None else original
        img_row, hist_row = axes[2 * i], axes[2 * i + 1]

        show_image(img_row[0], base, "Original" if i == 0 else None)
        plot_intensity_hist(hist_row[0], base)

        for j, (label, fn) in enumerate(steps, start=1):
            out = fn(base)
            show_image(img_row[j], out, label if i == 0 else None)
            plot_intensity_hist(hist_row[j], out)

    fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved {save_path}")


def to_work_size(img):
    return resize_image(img, target_size=WORK_SIZE)


if __name__ == "__main__":
    originals = [load_rgb(p) for p in EXAMPLE_IMAGES]
    gamma_val = 0.7

    # 1) Filtering
    before_after_figure(
        originals,
        [
            ("Mean filter (k=3)", lambda im: mean_filter(im, k=3)),
            ("Gaussian filter (k=3, sigma=1.0)", lambda im: gaussian_filter(im, k=3, sigma=1.0)),
            ("Median filter (k=3)", lambda im: median_filter(im, k=3)),
        ],
        "results/filter_comparison.png",
        "Filtering at 96x96: images and grey-level histograms",
        prepare=to_work_size,
    )

    # 2) Contrast stretching
    before_after_figure(
        originals,
        [("Contrast stretching (0-255)", lambda im: contrast_stretching(im, s_min=0, s_max=255))],
        "results/contrast_stretching.png",
        "Contrast stretching at 96x96: images and grey-level histograms",
        prepare=to_work_size,
    )

    # 3) Histogram equalisation
    before_after_figure(
        originals,
        [("Histogram equalisation (Y channel)", histogram_equalization)],
        "results/histogram_equalization.png",
        "Histogram equalisation at 96x96: images and grey-level histograms",
        prepare=to_work_size,
    )

    # 4) Gamma correction (extra step, not required by the assignment)
    before_after_figure(
        originals,
        [(f"Gamma correction (gamma={gamma_val})", lambda im: gamma_correction(im, gamma=gamma_val))],
        "results/gamma_correction.png",
        "Gamma correction at 96x96: images and grey-level histograms",
        prepare=to_work_size,
    )

    # 5) Per-image intensity normalisation (outputs are float, so histograms use normalised units)
    before_after_figure(
        originals,
        [
            ("Min-max (grey)", lambda im: normalize_image(im, color_space="gray", method="minmax")),
            ("Z-score (grey)", lambda im: normalize_image(im, color_space="gray", method="zscore")),
            ("Min-max (HSV V channel)",
             lambda im: normalize_image(im, color_space="hsv", method="minmax")[:, :, 2]),
            ("Z-score (HSV V channel)",
             lambda im: normalize_image(im, color_space="hsv", method="zscore")[:, :, 2]),
        ],
        "results/normalization.png",
        "Per-image intensity normalisation at 96x96: images and histograms",
        prepare=to_work_size,
    )

    # 6) Resizing: each size is made from the full-resolution image
    before_after_figure(
        originals,
        [(f"{h}x{w}", (lambda im, s=(h, w): resize_image(im, target_size=s)))
         for (h, w) in [(128, 128), (96, 96), (64, 64)]],
        "results/resizing.png",
        "Resizing (bilinear, from scratch): images and grey-level histograms",
        prepare=None,
    )
