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

if __name__ == "__main__":
    img = cv2.imread("data/images/Abyssinian_128.jpg")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    print(img.shape, img.dtype)

    filter_k = 5
    gauss_sigma = 1.5
    gamma_val = 0.7
    sizes = [(128, 128), (96, 96), (64, 64)]

    mean_img = mean_filter(img, k=filter_k)
    median_img = median_filter(img, k=filter_k)
    gaussian_img = gaussian_filter(img, k=5, sigma=gauss_sigma)
    contrast_img = contrast_stretching(img, s_min=0, s_max=255)
    gamma_img = gamma_correction(img, gamma=gamma_val)
    histogram_img = histogram_equalization(img)

    # Window 1: Spatial Filters
    fig1, axes1 = plt.subplots(2, 2, figsize=(20, 5))
    axes1[0, 0].imshow(img)
    axes1[0, 0].set_title("Original")
    axes1[0, 1].imshow(mean_img)
    axes1[0, 1].set_title("Mean Filter (k=5)")
    axes1[1, 0].imshow(median_img)
    axes1[1, 0].set_title("Median Filter (k=5)")
    axes1[1, 1].imshow(gaussian_img)
    axes1[1, 1].set_title("Gaussian Filter (k=5, sigma=1.5)")
    plot_intensity_hist(axes1[0, 0], img)
    plot_intensity_hist(axes1[0, 1], mean_img)
    plot_intensity_hist(axes1[1, 0], median_img)
    plot_intensity_hist(axes1[1, 1], gaussian_img)
    fig1.savefig("results/filter_comparison.png")

    # Window 2: Contrast Stretching
    fig2, axes2 = plt.subplots(1, 2, figsize=(10, 5))
    axes2[0].imshow(img)
    axes2[0].set_title("Original")
    axes2[1].imshow(contrast_img)
    axes2[1].set_title("Contrast Stretching")
    fig2.savefig("results/contrast_stretching.png")

    # Window 3: Gamma Correction
    fig3, axes3 = plt.subplots(2, 2, figsize=(10, 8))

    axes3[0, 0].imshow(img)
    axes3[0, 0].set_title("Original")
    axes3[0, 0].axis("off")
    plot_intensity_hist(axes3[1, 0], img)

    axes3[0, 1].imshow(gamma_img)
    axes3[0, 1].set_title(f"Gamma Correction (gamma={gamma_val})")
    axes3[0, 1].axis("off")
    plot_intensity_hist(axes3[1, 1], gamma_img)

    fig3.tight_layout()
    fig3.savefig("results/gamma_correction.png", dpi=150)

    # Window 4: Histogram Equalization
    fig4, axes4 = plt.subplots(1, 2, figsize=(10, 5))
    axes4[0].imshow(img)
    axes4[0].set_title("Original")
    axes4[1].imshow(histogram_img)
    axes4[1].set_title("Histogram Equalization")
    fig4.savefig("results/histogram_equalization.png")

   # Window 5: Image Normalization
    fig5, axes5 = plt.subplots(1, 5, figsize=(15, 5))

    axes5[0].imshow(img)
    axes5[0].set_title("Original")

    axes5[1].imshow(normalize_image(img, color_space="gray", method="minmax"), cmap="gray")
    axes5[1].set_title("Min-Max (Gray)")

    axes5[2].imshow(normalize_image(img, color_space="hsv", method="minmax")[:, :, 2], cmap="gray")
    axes5[2].set_title("Min-Max (HSV - V)")

    axes5[3].imshow(normalize_image(img, color_space="gray", method="zscore"), cmap="gray")
    axes5[3].set_title("Z-Score (Gray)")

    axes5[4].imshow(normalize_image(img, color_space="hsv", method="zscore")[:, :, 2], cmap="gray")
    axes5[4].set_title("Z-Score (HSV - V)")

    fig5.savefig("results/normalization.png")

    # Window 6: Image Resizing
    fig6, axes6 = plt.subplots(1, 2, figsize=(10, 5))
    axes6[0].imshow(img)
    axes6[0].set_title("Original")
    axes6[1].imshow(resize_image(img, target_size=(128, 128)))
    axes6[1].set_title("Resized (128x128)")
    fig6.savefig("results/resizing.png")
    
    plt.show()


