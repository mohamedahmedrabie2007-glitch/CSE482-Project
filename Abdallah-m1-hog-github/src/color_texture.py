import cv2
import numpy as np


def extract_colour(rgb, rgb_bins=16, hue_bins=18):
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    channels = [
        rgb[:, :, 0] / 255.0,
        rgb[:, :, 1] / 255.0,
        rgb[:, :, 2] / 255.0,
        hsv[:, :, 0] / 180.0,
        hsv[:, :, 1] / 255.0,
        hsv[:, :, 2] / 255.0,
    ]

    stats = []
    for ch in channels:
        mean = np.mean(ch)
        std = np.std(ch)
        if std > 1e-8:
            z = (ch - mean) / std
            skew = np.mean(z ** 3)
            kurt = np.mean(z ** 4) - 3.0
        else:
            skew = 0.0
            kurt = 0.0
        stats.extend([mean, std, skew, kurt])

    hists = []
    for c in range(3):
        h, _ = np.histogram(rgb[:, :, c], bins=rgb_bins, range=(0, 256))
        hists.append(h / (h.sum() + 1e-8))

    h_hue, _ = np.histogram(hsv[:, :, 0], bins=hue_bins, range=(0, 180))
    hists.append(h_hue / (h_hue.sum() + 1e-8))

    return np.concatenate([stats] + hists).astype(np.float32)
def make_uniform_lut():
    lut = np.full(256, 58, dtype=np.int32)
    bin_id = 0
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        flips = 0
        for i in range(8):
            if bits[i] != bits[(i + 1) % 8]:
                flips += 1
        if flips <= 2:
            lut[code] = bin_id
            bin_id += 1
    return lut


UNIFORM_LUT = make_uniform_lut()
def compute_lbp_image(gray):
    """Creates a 2D map of Uniform LBP codes (values 0..58) for every pixel."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)

    # Pad border by 1 pixel so edge pixels also have 8 neighbors
    padded = np.pad(gray.astype(np.float32), 1, mode="edge")
    center = padded[1:-1, 1:-1]
    H, W = center.shape

    # Clockwise neighbor shifts (dy, dx) and their binary weights
    neighbors = [
        (-1, -1, 1), (-1, 0, 2), (-1, 1, 4), (0, 1, 8),
        (1, 1, 16), (1, 0, 32), (1, -1, 64), (0, -1, 128),
    ]

    code = np.zeros((H, W), dtype=np.uint8)
    for dy, dx, weight in neighbors:
        shifted = padded[1 + dy : 1 + dy + H, 1 + dx : 1 + dx + W]
        is_brighter = (shifted >= center).astype(np.uint8)
        code += is_brighter * weight

    return UNIFORM_LUT[code]


def extract_lbp(gray):
    """Returns 295 texture features: 1 global + 4 grid histograms (5 x 59 = 295)."""
    lbp_map = compute_lbp_image(gray)
    H, W = lbp_map.shape
    mid_y, mid_x = H // 2, W // 2

    regions = [
        lbp_map,                    # Whole image
        lbp_map[:mid_y, :mid_x],    # Top-left
        lbp_map[:mid_y, mid_x:],    # Top-right
        lbp_map[mid_y:, :mid_x],    # Bottom-left
        lbp_map[mid_y:, mid_x:],    # Bottom-right
    ]

    hists = []
    for region in regions:
        h = np.bincount(region.ravel(), minlength=59).astype(np.float32)
        hists.append(h / (h.sum() + 1e-8))

    return np.concatenate(hists)
def extract_glcm(gray, levels=16):
    """Returns 40 texture features: 2 distances x 4 angles x 5 stats."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    if gray.dtype != np.uint8:
        gray = np.clip(gray * 255, 0, 255).astype(np.uint8)

    # Compress 256 shades of gray into 16 levels (0..15)
    q = (gray // 16).astype(np.int32)
    H, W = q.shape
    i, j = np.indices((levels, levels))

    directions = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]  # 0, 45, 90, 135 degrees
    feats = []

    for dist in (1, 2):
        for dy, dx in directions:
            sy, sx = dist * dy, dist * dx
            r0, r1 = max(0, -sy), min(H, H - sy)
            c0, c1 = max(0, -sx), min(W, W - sx)

            p1 = q[r0:r1, c0:c1].ravel()
            p2 = q[r0 + sy : r1 + sy, c0 + sx : c1 + sx].ravel()

            # Count how often each (p1, p2) gray pair occurs
            pair_ids = p1 * levels + p2
            glcm = np.bincount(pair_ids, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
            glcm = glcm + glcm.T  # Make symmetric
            glcm = glcm / (glcm.sum() + 1e-12)

            contrast = np.sum(glcm * (i - j) ** 2)
            homogeneity = np.sum(glcm / (1.0 + (i - j) ** 2))
            energy = np.sqrt(np.sum(glcm ** 2))

            idx = np.arange(levels)
            px = glcm.sum(axis=1)
            py = glcm.sum(axis=0)
            ux = np.sum(idx * px)
            uy = np.sum(idx * py)
            sx_std = np.sqrt(np.sum((idx - ux) ** 2 * px))
            sy_std = np.sqrt(np.sum((idx - uy) ** 2 * py))

            if sx_std * sy_std > 1e-8:
                correlation = np.sum((i - ux) * (j - uy) * glcm) / (sx_std * sy_std)
            else:
                correlation = 0.0

            nonzero = glcm[glcm > 0]
            entropy = -np.sum(nonzero * np.log2(nonzero))

            feats.extend([contrast, homogeneity, energy, correlation, entropy])

    return np.array(feats, dtype=np.float32)

def build_feature_dict(size=96, prep="resize_96x96"):
    """Builds the JSON metadata describing each of the 425 columns."""
    res = f"{size}x{size}"
    items = []

    def add(name, method, desc):
        items.append({
            "index": len(items),
            "name": name,
            "method": method,
            "how_computed": desc,
            "preprocessing": prep,
            "resolution": res,
        })

    for ch in ("R", "G", "B", "H", "S", "V"):
        for stat in ("mean", "std", "skew", "kurt"):
            add(f"color_{ch}_{stat}", "Handcrafted_Colour", f"{stat} of {ch} channel")
    for ch in ("R", "G", "B"):
        for b in range(16):
            add(f"color_{ch}_bin{b}", "Handcrafted_Colour", f"16-bin normalized {ch} histogram")
    for b in range(18):
        add(f"color_H_bin{b}", "Handcrafted_Colour", "18-bin normalized Hue histogram")

    for region in ("global", "top_left", "top_right", "bottom_left", "bottom_right"):
        for b in range(59):
            add(f"lbp_{region}_bin{b}", "Handcrafted_LBP", f"Uniform LBP (P=8, R=1) on {region}")

    for dist in (1, 2):
        for ang in (0, 45, 90, 135):
            for stat in ("contrast", "homogeneity", "energy", "correlation", "entropy"):
                add(f"glcm_d{dist}_a{ang}_{stat}", "Handcrafted_GLCM", f"16-level GLCM {stat}, d={dist}, angle={ang}")

    return items