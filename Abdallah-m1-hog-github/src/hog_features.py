import cv2
import numpy as np


DEFAULT_CELL_SIZE = 8
DEFAULT_BLOCK_SIZE = 2
DEFAULT_BINS = 9
POOLED_REGIONS = ("global", "top_left", "top_right", "bottom_left", "bottom_right")


def _to_gray_float32(img: np.ndarray) -> np.ndarray:
    """Convert an RGB or grayscale image to float32 grayscale in [0, 1]."""
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        if arr.ndim == 3:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        else:
            gray = arr
        return gray.astype(np.float32) / 255.0

    arr_f = arr.astype(np.float32)
    if arr_f.ndim == 3:
        arr_f = cv2.cvtColor(arr_f, cv2.COLOR_RGB2GRAY)
    if arr_f.size > 0 and np.max(arr_f) > 1.5:
        arr_f = arr_f / 255.0
    return arr_f


def compute_gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute central-difference gradients via 2D convolution and return (magnitude, unsigned_angle_deg)."""
    kx = np.array([[-1.0, 0.0, 1.0]], dtype=np.float32)
    ky = np.array([[-1.0], [0.0], [1.0]], dtype=np.float32)

    gx = cv2.filter2D(gray, ddepth=cv2.CV_32F, kernel=kx, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.filter2D(gray, ddepth=cv2.CV_32F, kernel=ky, borderType=cv2.BORDER_REPLICATE)

    mag = np.hypot(gx, gy).astype(np.float32)
    angle = (np.rad2deg(np.arctan2(gy, gx)) % 180.0).astype(np.float32)
    return mag, angle


def compute_cell_histograms(
    mag: np.ndarray,
    angle: np.ndarray,
    cell_size: int = DEFAULT_CELL_SIZE,
    bins: int = DEFAULT_BINS,
) -> np.ndarray:
    """Accumulate gradient magnitudes into orientation histograms per cell using linear bin interpolation."""
    h, w = mag.shape
    n_cells_y = h // cell_size
    n_cells_x = w // cell_size
    if n_cells_y < 1 or n_cells_x < 1:
        raise ValueError(f"Image shape {(h, w)} is smaller than cell_size={cell_size}.")

    mag_crop = mag[: n_cells_y * cell_size, : n_cells_x * cell_size]
    ang_crop = angle[: n_cells_y * cell_size, : n_cells_x * cell_size]

    bin_width = 180.0 / bins
    bin_float = ang_crop / bin_width
    b0 = np.floor(bin_float).astype(np.int32) % bins
    b1 = (b0 + 1) % bins
    w1 = (bin_float - np.floor(bin_float)).astype(np.float32)
    w0 = 1.0 - w1

    # Group pixels into (n_cells_y * n_cells_x, cell_size * cell_size)
    def _to_cells(arr: np.ndarray) -> np.ndarray:
        return (
            arr.reshape(n_cells_y, cell_size, n_cells_x, cell_size)
            .transpose(0, 2, 1, 3)
            .reshape(n_cells_y * n_cells_x, cell_size * cell_size)
        )

    mag_c = _to_cells(mag_crop)
    b0_c = _to_cells(b0)
    b1_c = _to_cells(b1)
    contrib0 = mag_c * _to_cells(w0)
    contrib1 = mag_c * _to_cells(w1)

    cell_hists = np.zeros((n_cells_y * n_cells_x, bins), dtype=np.float32)
    for b in range(bins):
        cell_hists[:, b] = np.sum(
            np.where(b0_c == b, contrib0, 0.0) + np.where(b1_c == b, contrib1, 0.0),
            axis=1,
        )

    return cell_hists.reshape(n_cells_y, n_cells_x, bins)


def compute_hog_blocks(
    img: np.ndarray,
    cell_size: int = DEFAULT_CELL_SIZE,
    block_size: int = DEFAULT_BLOCK_SIZE,
    bins: int = DEFAULT_BINS,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute L2-normalised overlapping HOG block tensor and raw cell orientation histograms."""
    gray = _to_gray_float32(img)
    mag, angle = compute_gradients(gray)
    cell_hists = compute_cell_histograms(mag, angle, cell_size=cell_size, bins=bins)

    n_cells_y, n_cells_x, _ = cell_hists.shape
    n_blocks_y = n_cells_y - block_size + 1
    n_blocks_x = n_cells_x - block_size + 1
    if n_blocks_y < 1 or n_blocks_x < 1:
        raise ValueError(
            f"Cell grid {(n_cells_y, n_cells_x)} is smaller than block_size={block_size}."
        )

    block_dim = block_size * block_size * bins
    blocks = np.empty((n_blocks_y, n_blocks_x, block_dim), dtype=np.float32)
    for by in range(n_blocks_y):
        for bx in range(n_blocks_x):
            blocks[by, bx] = cell_hists[by : by + block_size, bx : bx + block_size, :].ravel()

    norms = np.sqrt(np.sum(blocks ** 2, axis=-1, keepdims=True) + eps ** 2)
    blocks_norm = (blocks / norms).astype(np.float32)
    return blocks_norm, cell_hists


def _pool_blocks(blocks_norm: np.ndarray) -> np.ndarray:
    """Mean-pool L2-normalised HOG blocks over global + 2x2 spatial quadrants."""
    h_b, w_b, _ = blocks_norm.shape
    mid_y = max(1, h_b // 2)
    mid_x = max(1, w_b // 2)

    regions = [
        blocks_norm,
        blocks_norm[:mid_y, :mid_x],
        blocks_norm[:mid_y, mid_x:],
        blocks_norm[mid_y:, :mid_x],
        blocks_norm[mid_y:, mid_x:],
    ]
    pooled = [np.mean(r, axis=(0, 1)) for r in regions]
    return np.concatenate(pooled).astype(np.float32)


def extract_hog_pair(
    img: np.ndarray,
    cell_size: int = DEFAULT_CELL_SIZE,
    block_size: int = DEFAULT_BLOCK_SIZE,
    bins: int = DEFAULT_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return both (hog, pooled_hog) 1D float32 vectors from a single gradient pass."""
    blocks_norm, _ = compute_hog_blocks(
        img, cell_size=cell_size, block_size=block_size, bins=bins
    )
    hog_vec = blocks_norm.ravel().astype(np.float32)
    pooled_vec = _pool_blocks(blocks_norm)
    return hog_vec, pooled_vec


def extract_hog(
    img: np.ndarray,
    cell_size: int = DEFAULT_CELL_SIZE,
    block_size: int = DEFAULT_BLOCK_SIZE,
    bins: int = DEFAULT_BINS,
) -> np.ndarray:
    """Extract L2-normalised HOG feature vector as a flat 1D float32 array."""
    blocks_norm, _ = compute_hog_blocks(
        img, cell_size=cell_size, block_size=block_size, bins=bins
    )
    return blocks_norm.ravel().astype(np.float32)


def extract_pooled_hog(
    img: np.ndarray,
    cell_size: int = DEFAULT_CELL_SIZE,
    block_size: int = DEFAULT_BLOCK_SIZE,
    bins: int = DEFAULT_BINS,
) -> np.ndarray:
    """Extract spatial-pyramid mean-pooled HOG feature vector as a flat 1D float32 array."""
    blocks_norm, _ = compute_hog_blocks(
        img, cell_size=cell_size, block_size=block_size, bins=bins
    )
    return _pool_blocks(blocks_norm)


def build_hog_feature_dict(
    size: int = 96,
    prep: str = "resize_96x96",
    cell_size: int = DEFAULT_CELL_SIZE,
    block_size: int = DEFAULT_BLOCK_SIZE,
    bins: int = DEFAULT_BINS,
) -> list[dict]:
    """Build JSON metadata entries for every HOG and Pooled HOG column."""
    n_cells = size // cell_size
    n_blocks = n_cells - block_size + 1
    block_dim = block_size * block_size * bins
    hog_dim = n_blocks * n_blocks * block_dim
    pooled_dim = len(POOLED_REGIONS) * block_dim
    res = f"{size}x{size}"

    items = []
    hog_desc = f"L2-norm HOG (cell={cell_size}, block={block_size}, bins={bins})"
    for i in range(hog_dim):
        items.append({
            "index": len(items),
            "name": f"hog_{i}",
            "method": "Handcrafted_HOG",
            "how_computed": hog_desc,
            "preprocessing": prep,
            "resolution": res,
        })

    pooled_desc = (
        f"Spatial pyramid mean-pooled L2-norm HOG (global+2x2, "
        f"cell={cell_size}, block={block_size}, bins={bins})"
    )
    for i in range(pooled_dim):
        items.append({
            "index": len(items),
            "name": f"pooled_hog_{i}",
            "method": "Handcrafted_Pooled_HOG",
            "how_computed": pooled_desc,
            "preprocessing": prep,
            "resolution": res,
        })

    return items
