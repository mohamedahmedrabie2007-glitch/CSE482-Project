"""
Step 7: nearest-neighbour evaluation for every Milestone 1 feature set.

For each feature set this script
  1. runs 1-NN (Euclidean) on VAL and TEST,
  2. grid-searches K-NN on VAL over K in {3, 5, 9, 15} and distance in {euclidean, cosine},
  3. picks the best setting on VAL only, then evaluates it ONCE on TEST,
  4. saves the confusion matrix of that TEST evaluation,
  5. times prediction for every setting (Table 1.5).

Outputs (in results/):
  table_1_2_feature_sets.csv     feature count, 1-NN and tuned K-NN accuracy + macro-F1 on VAL and TEST
  table_1_3_knn_grid.csv         VAL accuracy for every (K, distance), chosen setting, TEST accuracy once
  knn_prediction_cost.csv        prediction time per image for every setting (VAL)
  knn_chosen_settings.json       chosen setting per feature set (Step 6 reads the ALL entry)
  fig_val_acc_vs_K.png           VAL accuracy versus K for every feature set, both distances
  confusion_matrices/<set>.png   row-normalised TEST confusion matrix of the tuned K-NN
  confusion_matrices/<set>.csv   raw counts of the same matrix

Run from the repo root:
  python src/eval_knn.py
"""

import csv
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from knn import accuracy_score, knn_predict, macro_f1_score

FEATURES_DIR = Path("features")
RESULTS_DIR = Path("results")
CM_DIR = RESULTS_DIR / "confusion_matrices"

K_VALUES = [3, 5, 9, 15]
METRICS = ["euclidean", "cosine"]
N_CLASSES = 37

# name -> file pattern for each split ({split} is replaced by train/val/test)
FEATURE_SETS = {
    "colour":      "features/{split}_colour.npy",
    "lbp":         "features/{split}_lbp.npy",
    "glcm":        "features/{split}_glcm.npy",
    "hog":         "features/{split}_hog.npy",
    "pooled_hog":  "features/{split}_pooled_hog.npy",
    "handcrafted": "features/{split}_handcrafted.npy",
    "backbone":    "features/backbone_{split}_X.npy",
    "bovw":        "features/bovw/{split}_features.npy",
    "all":         "features/{split}_all.npy",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_labels() -> dict:
    """One shared label array per split (all feature files use the split CSV row order)."""
    return {s: np.load(FEATURES_DIR / f"{s}_labels.npy").astype(np.int64) for s in ("train", "val", "test")}


def load_set(pattern: str, labels: dict) -> dict:
    data = {}
    for split in ("train", "val", "test"):
        X = np.load(pattern.format(split=split)).astype(np.float32, copy=False)
        if X.shape[0] != labels[split].shape[0]:
            raise ValueError(f"{pattern.format(split=split)}: {X.shape[0]} rows, "
                             f"but {labels[split].shape[0]} labels")
        data[split] = X
    return data


def timed_predict(X_train, y_train, X_query, k, metric):
    """Predict and return (predictions, milliseconds per query image)."""
    t0 = time.perf_counter()
    pred = knn_predict(X_train, y_train, X_query, k=k, metric=metric, standardize=True)
    ms = 1000 * (time.perf_counter() - t0) / len(X_query)
    return pred, ms


def confusion_matrix(y_true, y_pred, n_classes=N_CLASSES) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def breed_names() -> list[str]:
    """Label index -> breed name, read from the split CSV."""
    names = [""] * N_CLASSES
    with open("splits/train.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            names[int(row["label"])] = row["breed"]
    return names


def plot_confusion(cm, names, title, path):
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = cm / np.maximum(row_sums, 1)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(N_CLASSES))
    ax.set_yticks(range(N_CLASSES))
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel("Predicted breed")
    ax.set_ylabel("True breed")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Fraction of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_acc_vs_k(grid_rows, path):
    sets = list(FEATURE_SETS)
    ncols = 3
    nrows = int(np.ceil(len(sets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.4 * nrows), sharex=True)
    for ax, name in zip(axes.ravel(), sets):
        for metric, style in zip(METRICS, ("o-", "s--")):
            accs = [r["val_acc"] for r in grid_rows if r["feature_set"] == name and r["metric"] == metric]
            ax.plot(K_VALUES, [a * 100 for a in accs], style, label=metric)
        ax.set_title(name)
        ax.set_xticks(K_VALUES)
        ax.grid(alpha=0.3)
        ax.set_ylabel("VAL accuracy (%)")
    for ax in axes.ravel()[len(sets):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("K")
    axes.ravel()[0].legend()
    fig.suptitle("K-NN VAL accuracy versus K for every feature set")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    names = breed_names()
    y_tr, y_va, y_te = labels["train"], labels["val"], labels["test"]

    table_12, table_13, cost_rows, chosen = [], [], [], {}

    for name, pattern in FEATURE_SETS.items():
        print(f"\n=== {name} ===")
        d = load_set(pattern, labels)
        X_tr, X_va, X_te = d["train"], d["val"], d["test"]

        # 1) 1-NN, Euclidean: no settings, so differences come from the features
        p_va_1, ms_1 = timed_predict(X_tr, y_tr, X_va, 1, "euclidean")
        p_te_1, _ = timed_predict(X_tr, y_tr, X_te, 1, "euclidean")
        cost_rows.append({"feature_set": name, "k": 1, "metric": "euclidean", "ms_per_image": round(ms_1, 3)})

        # 2) Grid search on VAL only
        grid = []
        for metric in METRICS:
            for k in K_VALUES:
                p_va, ms = timed_predict(X_tr, y_tr, X_va, k, metric)
                row = {
                    "feature_set": name,
                    "k": k,
                    "metric": metric,
                    "val_acc": accuracy_score(y_va, p_va),
                    "val_macro_f1": macro_f1_score(y_va, p_va),
                }
                grid.append(row)
                cost_rows.append({"feature_set": name, "k": k, "metric": metric, "ms_per_image": round(ms, 3)})
                print(f"  K={k:2d} {metric:9s}  VAL acc={row['val_acc']:.4f}")

        # 3) Choose on VAL: highest accuracy, then macro-F1, then smaller K, then Euclidean
        best = max(grid, key=lambda r: (r["val_acc"], r["val_macro_f1"], -r["k"], r["metric"] == "euclidean"))

        # 4) Evaluate the chosen setting ONCE on TEST
        p_te, _ = timed_predict(X_tr, y_tr, X_te, best["k"], best["metric"])
        test_acc = accuracy_score(y_te, p_te)
        test_f1 = macro_f1_score(y_te, p_te)
        print(f"  chosen: K={best['k']} {best['metric']}  ->  TEST acc={test_acc:.4f}")

        for r in grid:
            is_best = r is best
            table_13.append({
                "feature_set": name,
                "k": r["k"],
                "metric": r["metric"],
                "val_acc": round(r["val_acc"], 4),
                "chosen": is_best,
                "test_acc": round(test_acc, 4) if is_best else "",
            })

        table_12.append({
            "feature_set": name,
            "feature_count": int(X_tr.shape[1]),
            "1nn_val_acc": round(accuracy_score(y_va, p_va_1), 4),
            "1nn_val_macro_f1": round(macro_f1_score(y_va, p_va_1), 4),
            "1nn_test_acc": round(accuracy_score(y_te, p_te_1), 4),
            "1nn_test_macro_f1": round(macro_f1_score(y_te, p_te_1), 4),
            "knn_k": best["k"],
            "knn_metric": best["metric"],
            "knn_val_acc": round(best["val_acc"], 4),
            "knn_val_macro_f1": round(best["val_macro_f1"], 4),
            "knn_test_acc": round(test_acc, 4),
            "knn_test_macro_f1": round(test_f1, 4),
        })
        chosen[name] = {"k": best["k"], "metric": best["metric"], "val_acc": round(best["val_acc"], 4)}

        # 5) Confusion matrix of the TEST evaluation
        cm = confusion_matrix(y_te, p_te)
        np.savetxt(CM_DIR / f"{name}.csv", cm, fmt="%d", delimiter=",")
        plot_confusion(cm, names,
                       f"{name}: K-NN (K={best['k']}, {best['metric']}) TEST, acc={test_acc:.3f}",
                       CM_DIR / f"{name}.png")

    write_csv(table_12, RESULTS_DIR / "table_1_2_feature_sets.csv")
    write_csv(table_13, RESULTS_DIR / "table_1_3_knn_grid.csv")
    write_csv(cost_rows, RESULTS_DIR / "knn_prediction_cost.csv")
    plot_acc_vs_k(table_13, RESULTS_DIR / "fig_val_acc_vs_K.png")

    chosen["_info"] = {
        "selection": "highest VAL accuracy; ties -> higher VAL macro-F1 -> smaller K -> euclidean",
        "standardisation": "per feature, TRAIN mean/std only",
        "test_used_for_decisions": False,
        "hardware": f"{platform.system()} {platform.machine()} ({platform.processor()})",
    }
    with open(RESULTS_DIR / "knn_chosen_settings.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)

    print("\nSaved Tables 1.2 and 1.3, prediction cost, chosen settings, plots and confusion matrices.")


if __name__ == "__main__":
    main()