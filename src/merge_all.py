import json
from pathlib import Path

import numpy as np

FEATURES_DIR = Path("features")
RESULTS_DIR = Path("results")
SPLITS = ("train", "val", "test")


def load_and_verify_split(split: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load Method 1, Method 2, and Method 3 matrices/labels for one split and verify alignment."""
    m1_X = np.load(FEATURES_DIR / f"{split}_handcrafted.npy")
    m1_y = np.load(FEATURES_DIR / f"{split}_labels.npy")

    m2_X = np.load(FEATURES_DIR / f"backbone_{split}_X.npy")
    m2_y = np.load(FEATURES_DIR / f"backbone_{split}_y.npy")

    m3_X = np.load(FEATURES_DIR / "bovw" / f"{split}_features.npy")
    m3_y = np.load(FEATURES_DIR / "bovw" / f"{split}_labels.npy")

    # Verify labels and row counts match across all three methods
    if not (np.array_equal(m1_y, m2_y) and np.array_equal(m1_y, m3_y)):
        raise ValueError(f"Label mismatch across methods in '{split}' split.")
    if not (m1_X.shape[0] == m2_X.shape[0] == m3_X.shape[0] == m1_y.shape[0]):
        raise ValueError(
            f"Row count mismatch in '{split}': "
            f"M1={m1_X.shape[0]}, M2={m2_X.shape[0]}, M3={m3_X.shape[0]}, y={m1_y.shape[0]}"
        )

    for name, arr in (("Method 1", m1_X), ("Method 2", m2_X), ("Method 3", m3_X)):
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values detected in {name} ({split}).")

    all_X = np.hstack([
        m1_X.astype(np.float32, copy=False),
        m2_X.astype(np.float32, copy=False),
        m3_X.astype(np.float32, copy=False),
    ])
    dims = {
        "handcrafted": int(m1_X.shape[1]),
        "backbone": int(m2_X.shape[1]),
        "bovw": int(m3_X.shape[1]),
        "all": int(all_X.shape[1]),
    }
    return all_X, m1_y.astype(np.int64, copy=False), dims


def build_backbone_dict(backbone_dim: int) -> list[dict]:
    """Generate per-column feature dictionary entries for Method 2 from backbone_meta.json."""
    meta_path = FEATURES_DIR / "backbone_meta.json"
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    model_name = meta.get("model", "swin_tiny_patch4_window7_224.ms_in1k")
    prep = meta.get(
        "input",
        "RGB, resized to 224x224 (bilinear), scaled to 0-1, ImageNet mean/std normalisation",
    )
    how = (
        f"Frozen pretrained {model_name} pooled embedding dimension "
        f"(num_classes=0, eval mode)"
    )

    return [
        {
            "index": i,
            "name": f"backbone_dim_{i:03d}",
            "method": "Backbone_Swin_Tiny",
            "how_computed": f"{how} [dim {i}]",
            "preprocessing": prep,
            "resolution": "224x224",
        }
        for i in range(backbone_dim)
    ]


def build_master_dictionary(dims: dict) -> list[dict]:
    """Merge Method 1, Method 2, and Method 3 dictionaries with unified keys and 0..N-1 indices."""
    with (FEATURES_DIR / "handcrafted_feature_dictionary.json").open("r", encoding="utf-8") as f:
        dict_m1 = json.load(f)

    dict_m2 = build_backbone_dict(dims["backbone"])

    with (FEATURES_DIR / "bovw" / "metadata" / "feature_dictionary.json").open("r", encoding="utf-8") as f:
        raw_m3 = json.load(f)

    # Align BoVW's 'computation' key to 'how_computed' so all entries share one schema
    dict_m3 = []
    for entry in raw_m3:
        dict_m3.append({
            "index": entry["index"],
            "name": entry["name"],
            "method": entry["method"],
            "how_computed": entry.get("how_computed", entry.get("computation", "")),
            "preprocessing": entry["preprocessing"],
            "resolution": entry["resolution"],
        })

    master = []
    for entry in dict_m1 + dict_m2 + dict_m3:
        item = dict(entry)
        item["index"] = len(master)
        master.append(item)

    if len(master) != dims["all"]:
        raise ValueError(
            f"Master dictionary length ({len(master)}) != ALL feature count ({dims['all']})."
        )
    return master


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"splits": {}, "memory_mb": {}}
    dims = None

    for split in SPLITS:
        all_X, labels, dims = load_and_verify_split(split)
        out_X = FEATURES_DIR / f"{split}_all.npy"
        out_y = FEATURES_DIR / f"{split}_all_labels.npy"

        np.save(out_X, all_X)
        np.save(out_y, labels)

        mb = round(all_X.nbytes / (1024 * 1024), 3)
        summary["splits"][split] = {"rows": int(all_X.shape[0]), "cols": int(all_X.shape[1])}
        summary["memory_mb"][split] = mb
        print(f"Saved {out_X}: shape={all_X.shape}, dtype={all_X.dtype} ({mb} MB)")

    master_dict = build_master_dictionary(dims)
    dict_path = FEATURES_DIR / "feature_dictionary.json"
    with dict_path.open("w", encoding="utf-8") as f:
        json.dump(master_dict, f, indent=2)
    print(f"Saved {dict_path}: {len(master_dict)} feature entries")

    summary["dims"] = dims
    summary["memory_mb"]["total"] = round(sum(summary["memory_mb"].values()), 3)
    summary_path = RESULTS_DIR / "all_features_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {summary_path}")
    print("Step 5 ALL feature merge completed successfully!")


if __name__ == "__main__":
    main()