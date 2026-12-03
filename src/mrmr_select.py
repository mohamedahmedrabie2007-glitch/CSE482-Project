"""
Step 6: mRMR feature selection on ALL.

For each k in {20, 50, 100} this script
  1. fits mRMR on TRAIN only (library: mrmr_selection, function mrmr_classif),
  2. takes the selected columns of ALL with their ORIGINAL values,
  3. classifies VAL and TEST with the K-NN setting chosen for ALL in Table 1.3
     (read from results/knn_chosen_settings.json; K is not re-tuned here),
  4. records accuracy, macro-F1, selection time, prediction time and which method
     each selected feature comes from.
k is then chosen on VAL accuracy only.

Outputs (in results/):
  table_1_4_mrmr.csv              VAL and TEST accuracy / macro-F1, selection time, prediction time,
                                  selected features per method, for each k
  mrmr_selected_features.json     the selected columns (index, name, method) for each k, in selection order
  mrmr_info.json                  package, version, relevance / redundancy measures, how they are combined,
                                  K-NN setting used, chosen k
  fig_mrmr_val_acc_vs_k.png       VAL (and TEST) accuracy versus k

Run from the repo root:
  python src/mrmr_select.py
"""

import csv
import json
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mrmr import mrmr_classif

from knn import accuracy_score, knn_predict, macro_f1_score

FEATURES_DIR = Path("features")
RESULTS_DIR = Path("results")
K_FEATURES = [20, 50, 100]


def load_all():
    data = {}
    for split in ("train", "val", "test"):
        X = np.load(FEATURES_DIR / f"{split}_all.npy").astype(np.float32, copy=False)
        y = np.load(FEATURES_DIR / f"{split}_all_labels.npy").astype(np.int64)
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"{split}: {X.shape[0]} rows but {y.shape[0]} labels")
        data[split] = (X, y)
    return data


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    # --- Inputs ---------------------------------------------------------------
    data = load_all()
    X_tr, y_tr = data["train"]
    X_va, y_va = data["val"]
    X_te, y_te = data["test"]

    with open(FEATURES_DIR / "feature_dictionary.json", encoding="utf-8") as f:
        dictionary = json.load(f)
    if len(dictionary) != X_tr.shape[1]:
        raise ValueError(f"Dictionary has {len(dictionary)} entries but ALL has {X_tr.shape[1]} columns")
    names = [d["name"] for d in dictionary]
    if len(set(names)) != len(names):
        raise ValueError("Feature names in the dictionary are not unique")
    name_to_index = {n: i for i, n in enumerate(names)}

    with open(RESULTS_DIR / "knn_chosen_settings.json", encoding="utf-8") as f:
        knn_setting = json.load(f)["all"]           # from Table 1.3 (run eval_knn.py first)
    K_NN, METRIC = int(knn_setting["k"]), knn_setting["metric"]
    print(f"Using the Table 1.3 K-NN setting for ALL: K={K_NN}, {METRIC}")

    # --- Drop columns that are constant on TRAIN (their F-statistic is undefined) ---
    keep = X_tr.std(axis=0) > 1e-12
    n_dropped = int((~keep).sum())
    print(f"Dropping {n_dropped} constant TRAIN columns before mRMR")
    keep_idx = np.flatnonzero(keep)
    X_tr_df = pd.DataFrame(X_tr[:, keep_idx], columns=[names[i] for i in keep_idx])
    y_tr_s = pd.Series(y_tr, name="label")

    # --- Fit mRMR on TRAIN only, once per k, and evaluate -----------------------
    rows, selected_all = [], {}
    methods_order = list(dict.fromkeys(d["method"] for d in dictionary))

    for k in K_FEATURES:
        t0 = time.perf_counter()
        selected_names = mrmr_classif(X=X_tr_df, y=y_tr_s, K=k, show_progress=False)
        sel_time = time.perf_counter() - t0
        sel_idx = np.array([name_to_index[n] for n in selected_names])

        # Original (unscaled) values of the selected columns; knn_predict standardises with TRAIN stats
        Xs_tr, Xs_va, Xs_te = X_tr[:, sel_idx], X_va[:, sel_idx], X_te[:, sel_idx]

        t1 = time.perf_counter()
        p_va = knn_predict(Xs_tr, y_tr, Xs_va, k=K_NN, metric=METRIC, standardize=True)
        ms_per_image = 1000 * (time.perf_counter() - t1) / len(y_va)
        p_te = knn_predict(Xs_tr, y_tr, Xs_te, k=K_NN, metric=METRIC, standardize=True)

        per_method = Counter(dictionary[i]["method"] for i in sel_idx)
        row = {
            "k_features": k,
            "val_acc": round(accuracy_score(y_va, p_va), 4),
            "val_macro_f1": round(macro_f1_score(y_va, p_va), 4),
            "test_acc": round(accuracy_score(y_te, p_te), 4),
            "test_macro_f1": round(macro_f1_score(y_te, p_te), 4),
            "selection_time_s": round(sel_time, 2),
            "prediction_ms_per_image": round(ms_per_image, 3),
        }
        for m in methods_order:
            row[f"n_{m}"] = per_method.get(m, 0)
        rows.append(row)
        selected_all[str(k)] = [
            {"rank": r + 1, "index": int(i), "name": names[i], "method": dictionary[i]["method"]}
            for r, i in enumerate(sel_idx)
        ]
        print(f"k={k:3d}: VAL acc={row['val_acc']:.4f}  TEST acc={row['test_acc']:.4f}  "
              f"selection {sel_time:.1f}s  per method: {dict(per_method)}")

    # --- Choose k on VAL only (ties -> smaller k) -----------------------------
    best = max(rows, key=lambda r: (r["val_acc"], -r["k_features"]))
    for r in rows:
        r["chosen"] = r is best
    print(f"\nChosen k on VAL: {best['k_features']}  (VAL {best['val_acc']:.4f}, TEST {best['test_acc']:.4f})")

    # --- Save -----------------------------------------------------------------
    with open(RESULTS_DIR / "table_1_4_mrmr.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(RESULTS_DIR / "mrmr_selected_features.json", "w", encoding="utf-8") as f:
        json.dump(selected_all, f, indent=2)

    info = {
        "package": "mrmr_selection",
        "version": version("mrmr_selection"),
        "function": "mrmr_classif(X, y, K) with default settings",
        "relevance": "ANOVA F-statistic between each feature and the breed label (relevance='f')",
        "redundancy": "absolute Pearson correlation with each already-selected feature (redundancy='c')",
        "combination": "ratio: score = relevance / mean(redundancy with selected features) (denominator='mean')",
        "fitted_on": "TRAIN only",
        "constant_train_columns_dropped": n_dropped,
        "classifier": f"K-NN from src/knn.py, K={K_NN}, {METRIC}, TRAIN standardisation (Table 1.3 setting for ALL)",
        "classifier_input": "original values of the selected ALL columns",
        "k_candidates": K_FEATURES,
        "chosen_k": best["k_features"],
        "chosen_by": "VAL accuracy; TEST not used for any decision",
    }
    with open(RESULTS_DIR / "mrmr_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    fig, ax = plt.subplots(figsize=(6, 4))
    ks = [r["k_features"] for r in rows]
    ax.plot(ks, [r["val_acc"] * 100 for r in rows], "o-", label="VAL")
    ax.plot(ks, [r["test_acc"] * 100 for r in rows], "s--", alpha=0.6, label="TEST (reported, not used to choose)")
    ax.axvline(best["k_features"], color="gray", linestyle=":", label=f"chosen k = {best['k_features']}")
    ax.set_xticks(ks)
    ax.set_xlabel("Number of selected features k")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"mRMR on ALL: accuracy vs k (K-NN K={K_NN}, {METRIC})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_mrmr_val_acc_vs_k.png", dpi=150)
    plt.close(fig)

    print("Saved Table 1.4, selected features, mRMR info and figure to results/")


if __name__ == "__main__":
    main()