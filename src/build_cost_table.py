"""
Table 1.5 (Cost): collects the cost numbers recorded by the other Milestone 1 scripts
into one table. Nothing is re-measured here except feature-matrix sizes on disk.

Reads:
  features/backbone_meta.json                       Method 2 extraction time, GPU memory, device
  results/handcrafted_cost.json                     Method 1 extraction time, hardware
  results/cost_color_texture.json, hog_cost.json    Method 1 per-family extraction times
  features/bovw/metadata/extraction_times.json      Method 3 SIFT + histogram time per image
  features/bovw/metadata/bovw_metadata.json         Method 3 chosen vocabulary size
  features/bovw/metadata/vocab_fit_info_<K>.json    Method 3 vocabulary fitting time
  results/table_1_4_mrmr.csv                        mRMR selection and prediction time per k
  results/knn_prediction_cost.csv                   K-NN prediction time per feature set, K, distance
  results/knn_chosen_settings.json                  hardware that ran the K-NN and mRMR scripts

Writes:
  results/table_1_5_cost.csv          every cost row (extraction, mRMR, K-NN)
  results/table_1_5_knn_pivot.csv     K-NN prediction time as a feature set x (K, distance) grid

Run from the repo root (after eval_knn.py and mrmr_select.py):
  python src/build_cost_table.py
"""

import csv
import json
from pathlib import Path

FEATURES_DIR = Path("features")
RESULTS_DIR = Path("results")

# Feature-matrix files per method (TRAIN + VAL + TEST), used for the memory column
MATRIX_FILES = {
    "Handcrafted (all 5 families)": [f"features/{s}_handcrafted.npy" for s in ("train", "val", "test")],
    "  colour + LBP + GLCM":        [f"features/{s}_{f}.npy" for s in ("train", "val", "test")
                                     for f in ("colour", "lbp", "glcm")],
    "  HOG + pooled HOG":           [f"features/{s}_{f}.npy" for s in ("train", "val", "test")
                                     for f in ("hog", "pooled_hog")],
    "Backbone (Swin-Tiny)":         [f"features/backbone_{s}_X.npy" for s in ("train", "val", "test")],
    "BoVW (SIFT + k-means)":        [f"features/bovw/{s}_features.npy" for s in ("train", "val", "test")],
    "ALL (concatenation)":          [f"features/{s}_all.npy" for s in ("train", "val", "test")],
}

COLUMNS = ["group", "item", "setting", "n_features", "extraction_ms_per_image", "memory_mb",
           "selection_time_s", "prediction_ms_per_image", "hardware", "notes"]


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def size_mb(files):
    """Total size of the matrix files on disk in MB, or '' if any file is missing."""
    paths = [Path(p) for p in files]
    if not all(p.exists() for p in paths):
        return ""
    return round(sum(p.stat().st_size for p in paths) / 2**20, 2)


def row(**kw):
    return {c: kw.get(c, "") for c in COLUMNS}


def main():
    rows = []

    # ---------------- Feature extraction: one row per method -----------------
    hc = load_json(RESULTS_DIR / "handcrafted_cost.json")
    ct = load_json(RESULTS_DIR / "cost_color_texture.json")
    hog = load_json(RESULTS_DIR / "hog_cost.json")
    rows.append(row(
        group="Extraction", item="Handcrafted (all 5 families)",
        setting=f"{hc['resolution']}, {hc['preprocessing']}",
        n_features=hc["total_features"], extraction_ms_per_image=hc["total_ms_per_image"],
        memory_mb=size_mb(MATRIX_FILES["Handcrafted (all 5 families)"]),
        hardware=f"CPU: {hc['hardware']}",
        notes="sum of the two rows below; time excludes image loading and resizing",
    ))
    rows.append(row(
        group="Extraction", item="  colour + LBP + GLCM", setting=ct["resolution"],
        n_features=sum(ct["dims"].values()), extraction_ms_per_image=ct["ms_per_image"],
        memory_mb=size_mb(MATRIX_FILES["  colour + LBP + GLCM"]), hardware=f"CPU: {hc['hardware']}",
    ))
    rows.append(row(
        group="Extraction", item="  HOG + pooled HOG", setting=hog["resolution"],
        n_features=sum(hog["dims"].values()), extraction_ms_per_image=hog["ms_per_image"],
        memory_mb=size_mb(MATRIX_FILES["  HOG + pooled HOG"]), hardware=f"CPU: {hog['hardware']}",
    ))

    bb = load_json(FEATURES_DIR / "backbone_meta.json")
    bb_ms = sum(bb["ms_per_image"].values()) / len(bb["ms_per_image"])
    rows.append(row(
        group="Extraction", item="Backbone (Swin-Tiny)", setting=f"{bb['model']}, 224x224, frozen",
        n_features=bb["dim"], extraction_ms_per_image=round(bb_ms, 3),
        memory_mb=size_mb(MATRIX_FILES["Backbone (Swin-Tiny)"]), hardware=f"GPU: {bb['device']}",
        notes=f"{bb['params_millions']}M parameters; peak GPU memory {bb['peak_gpu_memory_mb']} MB; "
              f"time includes image loading and preprocessing",
    ))

    bv_meta = load_json(FEATURES_DIR / "bovw" / "metadata" / "bovw_metadata.json")
    bv_times = load_json(FEATURES_DIR / "bovw" / "metadata" / "extraction_times.json")
    vocab_k = bv_meta["selected_K"]
    vocab = load_json(FEATURES_DIR / "bovw" / "metadata" / f"vocab_fit_info_{vocab_k}.json")
    n_total = sum(bv_times[s]["n_images"] for s in ("train", "val", "test"))
    sift_s = sum(bv_times[s]["total_time_s"] for s in ("train", "val", "test")) / n_total
    hist_s = sum(bv_times["histogram_time_per_image_s"][s] * bv_times[s]["n_images"]
                 for s in ("train", "val", "test")) / n_total
    rows.append(row(
        group="Extraction", item="BoVW (SIFT + k-means)",
        setting=f"{bv_meta['resolution']}x{bv_meta['resolution']}, vocabulary K={vocab_k}",
        n_features=vocab_k, extraction_ms_per_image=round(1000 * (sift_s + hist_s), 3),
        memory_mb=size_mb(MATRIX_FILES["BoVW (SIFT + k-means)"]),
        hardware="not recorded (run on Google Colab, judging by the /content/ image paths)",
        notes=f"SIFT {1000 * sift_s:.2f} ms + histogram {1000 * hist_s:.2f} ms per image; "
              f"one-off vocabulary fit {vocab['fit_time_s']:.1f} s on {vocab['n_descriptors_used']} TRAIN descriptors",
    ))

    rows.append(row(
        group="Extraction", item="ALL (concatenation)", setting="handcrafted + backbone + BoVW",
        n_features="", memory_mb=size_mb(MATRIX_FILES["ALL (concatenation)"]),
        notes="no extra extraction; cost is the sum of the three methods",
    ))

    # ---------------- mRMR: one row per k --------------------------------------
    knn_hw = load_json(RESULTS_DIR / "knn_chosen_settings.json")["_info"]["hardware"]
    for r in load_csv(RESULTS_DIR / "table_1_4_mrmr.csv"):
        rows.append(row(
            group="mRMR", item="ALL", setting=f"k={r['k_features']}", n_features=r["k_features"],
            selection_time_s=r["selection_time_s"], prediction_ms_per_image=r["prediction_ms_per_image"],
            hardware=f"CPU: {knn_hw}",
            notes="selection fitted on TRAIN; prediction = K-NN with the Table 1.3 ALL setting"
                  + ("; chosen k" if r["chosen"] == "True" else ""),
        ))

    # ---------------- K-NN: one row per feature set, K and distance ----------
    knn_rows = load_csv(RESULTS_DIR / "knn_prediction_cost.csv")
    for r in knn_rows:
        rows.append(row(
            group="K-NN", item=r["feature_set"], setting=f"K={r['k']}, {r['metric']}",
            prediction_ms_per_image=r["ms_per_image"], hardware=f"CPU: {knn_hw}",
            notes="VAL queries against all TRAIN images, includes standardisation",
        ))

    with open(RESULTS_DIR / "table_1_5_cost.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    # ---------------- Compact K-NN grid for the report ------------------------
    settings = list(dict.fromkeys(f"K={r['k']} {r['metric']}" for r in knn_rows))
    sets = list(dict.fromkeys(r["feature_set"] for r in knn_rows))
    lookup = {(r["feature_set"], f"K={r['k']} {r['metric']}"): r["ms_per_image"] for r in knn_rows}
    with open(RESULTS_DIR / "table_1_5_knn_pivot.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["feature_set (ms per image)"] + settings)
        for s in sets:
            writer.writerow([s] + [lookup.get((s, st), "") for st in settings])

    print(f"Saved results/table_1_5_cost.csv ({len(rows)} rows) and results/table_1_5_knn_pivot.csv")


if __name__ == "__main__":
    main()