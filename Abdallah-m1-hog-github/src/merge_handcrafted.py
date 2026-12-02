import json
import os

import numpy as np


FAMILIES = ("colour", "lbp", "glcm", "hog", "pooled_hog")
SPLITS = ("train", "val", "test")


def merge_feature_matrices() -> dict:
    """Stack colour, lbp, glcm, hog, and pooled_hog matrices in exact order per split."""
    split_shapes = {}
    memory_mb = {}

    for split in SPLITS:
        arrays = []
        family_dims = {}
        n_rows = None

        for family in FAMILIES:
            path = f"features/{split}_{family}.npy"
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Missing feature matrix '{path}'. Run both extraction scripts first."
                )
            arr = np.load(path)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D array in '{path}', got shape {arr.shape}.")
            if n_rows is None:
                n_rows = arr.shape[0]
            elif arr.shape[0] != n_rows:
                raise ValueError(
                    f"Row mismatch in '{path}': expected {n_rows}, got {arr.shape[0]}."
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values found in '{path}'.")

            arr_f32 = arr.astype(np.float32, copy=False)
            arrays.append(arr_f32)
            family_dims[family] = int(arr_f32.shape[1])

        labels_path = f"features/{split}_labels.npy"
        if os.path.exists(labels_path):
            labels = np.load(labels_path)
            if labels.shape[0] != n_rows:
                raise ValueError(
                    f"Label count mismatch in '{labels_path}': {labels.shape[0]} vs {n_rows}."
                )

        merged = np.hstack(arrays).astype(np.float32, copy=False)
        out_path = f"features/{split}_handcrafted.npy"
        np.save(out_path, merged)

        split_shapes[split] = {
            "rows": int(merged.shape[0]),
            "cols": int(merged.shape[1]),
            "family_dims": family_dims,
        }
        memory_mb[split] = round(merged.nbytes / (1024 * 1024), 3)
        print(f"Saved {out_path}: shape={merged.shape}, dtype={merged.dtype} ({memory_mb[split]} MB)")

    return {"splits": split_shapes, "memory_mb": memory_mb}


def merge_feature_dictionary(expected_cols: int) -> int:
    """Concatenate dict_color_texture.json + dict_hog.json and re-number index 0..N-1."""
    ct_path = "features/dict_color_texture.json"
    hog_path = "features/dict_hog.json"

    for p in (ct_path, hog_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing feature dictionary '{p}'.")

    with open(ct_path, "r", encoding="utf-8") as f:
        dict_ct = json.load(f)
    with open(hog_path, "r", encoding="utf-8") as f:
        dict_hog = json.load(f)

    merged = []
    for entry in dict_ct + dict_hog:
        updated = dict(entry)
        updated["index"] = len(merged)
        merged.append(updated)

    if len(merged) != expected_cols:
        raise ValueError(
            f"Merged dictionary length ({len(merged)}) != handcrafted matrix cols ({expected_cols})."
        )

    out_path = "features/handcrafted_feature_dictionary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    print(f"Saved {out_path}: {len(merged)} feature entries")
    return len(merged)


def merge_cost_logs(matrix_info: dict) -> dict:
    """Combine color_texture and hog extraction costs for Table 1.5 reporting."""
    ct_cost_path = "results/cost_color_texture.json"
    hog_cost_path = "results/hog_cost.json"

    for p in (ct_cost_path, hog_cost_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing cost log '{p}'.")

    with open(ct_cost_path, "r", encoding="utf-8") as f:
        ct_cost = json.load(f)
    with open(hog_cost_path, "r", encoding="utf-8") as f:
        hog_cost = json.load(f)

    total_ms_per_img = round(ct_cost["ms_per_image"] + hog_cost["ms_per_image"], 3)
    total_sec = round(ct_cost["total_sec"] + hog_cost["total_sec"], 3)

    dims = {}
    dims.update(ct_cost["dims"])
    dims.update(hog_cost["dims"])

    combined_cost = {
        "method": "Method_1_Handcrafted_All",
        "total_images": ct_cost.get("total_images", hog_cost.get("total_images")),
        "components": {
            "color_texture_ms_per_image": ct_cost["ms_per_image"],
            "hog_and_pooled_ms_per_image": hog_cost["ms_per_image"],
        },
        "total_ms_per_image": total_ms_per_img,
        "total_sec": total_sec,
        "dims": dims,
        "total_features": sum(dims.values()),
        "handcrafted_memory_mb": {
            **matrix_info["memory_mb"],
            "total": round(sum(matrix_info["memory_mb"].values()), 3),
        },
        "resolution": hog_cost["resolution"],
        "preprocessing": hog_cost["preprocessing"],
        "hardware": hog_cost.get("hardware", "unknown"),
    }

    out_path = "results/handcrafted_cost.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(combined_cost, f, indent=2)
    print(f"Saved {out_path}: total_ms_per_image={total_ms_per_img} ms")
    return combined_cost


def main():
    matrix_info = merge_feature_matrices()
    expected_cols = matrix_info["splits"]["train"]["cols"]
    merge_feature_dictionary(expected_cols)
    merge_cost_logs(matrix_info)
    print("Method 1 Handcrafted merge completed successfully!")


if __name__ == "__main__":
    main()
