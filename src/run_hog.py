import csv
import json
import os
import platform
import time

import cv2
import numpy as np

from preprocessing import gaussian_filter

from hog_features import (
    DEFAULT_BINS,
    DEFAULT_BLOCK_SIZE,
    DEFAULT_CELL_SIZE,
    build_hog_feature_dict,
    extract_hog_pair,
)


def load_split_csv(csv_path: str) -> list[dict]:
    """Read splits/train.csv, splits/val.csv, or splits/test.csv."""
    with open(csv_path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(
    size: int = 96,
    prep_fn=None,
    prep_desc: str = "resize_96x96",
    cell_size: int = DEFAULT_CELL_SIZE,
    block_size: int = DEFAULT_BLOCK_SIZE,
    bins: int = DEFAULT_BINS,
):
    os.makedirs("features", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    total_sec = 0.0
    total_imgs = 0
    memory_bytes = {}
    dims = {}

    for split_name in ("train", "val", "test"):
        rows = load_split_csv(f"splits/{split_name}.csv")
        hog_list, pooled_list, labels = [], [], []

        for row in rows:
            bgr = cv2.imread(row["image_path"])
            if bgr is None:
                raise FileNotFoundError(
                    f"Could not read {row['image_path']}. Make sure dataset images exist in data/images/."
                )

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)

            if prep_fn is not None:
                rgb = prep_fn(rgb)
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)

            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

            t0 = time.perf_counter()
            hog_vec, pooled_vec = extract_hog_pair(
                gray, cell_size=cell_size, block_size=block_size, bins=bins
            )
            total_sec += time.perf_counter() - t0
            total_imgs += 1

            hog_list.append(hog_vec)
            pooled_list.append(pooled_vec)
            labels.append(int(row["label"]))

        hog_mat = np.vstack(hog_list).astype(np.float32)
        pooled_mat = np.vstack(pooled_list).astype(np.float32)
        label_arr = np.array(labels, dtype=np.int64)

        if not np.isfinite(hog_mat).all() or not np.isfinite(pooled_mat).all():
            raise ValueError(f"Non-finite values detected in {split_name} HOG features.")

        np.save(f"features/{split_name}_hog.npy", hog_mat)
        np.save(f"features/{split_name}_pooled_hog.npy", pooled_mat)
        if not os.path.exists(f"features/{split_name}_labels.npy"):
            np.save(f"features/{split_name}_labels.npy", label_arr)

        memory_bytes[split_name] = {
            "hog_bytes": int(hog_mat.nbytes),
            "pooled_hog_bytes": int(pooled_mat.nbytes),
        }
        dims = {"hog": int(hog_mat.shape[1]), "pooled_hog": int(pooled_mat.shape[1])}
        print(
            f"Saved {split_name}: hog={hog_mat.shape} ({hog_mat.nbytes / 1e6:.2f} MB), "
            f"pooled_hog={pooled_mat.shape} ({pooled_mat.nbytes / 1e6:.2f} MB)"
        )

    hog_dict = build_hog_feature_dict(
        size=size,
        prep=prep_desc,
        cell_size=cell_size,
        block_size=block_size,
        bins=bins,
    )
    expected_dim = dims["hog"] + dims["pooled_hog"]
    if len(hog_dict) != expected_dim:
        raise AssertionError(
            f"Dictionary length ({len(hog_dict)}) != feature dimensions ({expected_dim})."
        )

    with open("features/dict_hog.json", "w", encoding="utf-8") as f:
        json.dump(hog_dict, f, indent=2)

    total_hog_bytes = sum(v["hog_bytes"] for v in memory_bytes.values())
    total_pooled_bytes = sum(v["pooled_hog_bytes"] for v in memory_bytes.values())
    cost = {
        "part": "hog",
        "total_images": total_imgs,
        "total_sec": round(total_sec, 3),
        "ms_per_image": round((total_sec / max(1, total_imgs)) * 1000, 3),
        "dims": dims,
        "params": {
            "cell_size": cell_size,
            "block_size": block_size,
            "bins": bins,
            "pooling": "global+2x2_mean",
        },
        "memory_mb": {
            "hog_all_splits": round(total_hog_bytes / (1024 * 1024), 3),
            "pooled_hog_all_splits": round(total_pooled_bytes / (1024 * 1024), 3),
            "total": round((total_hog_bytes + total_pooled_bytes) / (1024 * 1024), 3),
        },
        "resolution": f"{size}x{size}",
        "preprocessing": prep_desc,
        "hardware": f"{platform.system()} {platform.machine()} ({platform.processor()})",
    }
    with open("results/hog_cost.json", "w", encoding="utf-8") as f:
        json.dump(cost, f, indent=2)
    print("Done!", json.dumps(cost, indent=2))


if __name__ == "__main__":
    main(
        size=96,
        prep_fn=lambda im: gaussian_filter(im, k=3, sigma=1.0),
        prep_desc="resize_96x96+gaussian_k3_sigma1.0",
    )