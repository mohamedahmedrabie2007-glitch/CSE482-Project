#!/usr/bin/env python
"""
Method 3: Bag of Visual Words (SIFT + k-means) for the CSE480 Oxford-IIIT Pet project.

Pipeline: BGR->gray -> resize 224x224 -> OpenCV SIFT (float32, all keypoints)
 -> k-means vocabulary fitted on TRAIN only (<=200 sampled descriptors per image)
 -> nearest-word histogram per image -> L1 normalisation.
K in {100,200,500} is chosen on VAL accuracy (1-NN). TEST is never used for any decision.

Usage:  python src/bovw.py [--repo .] [--force] [--drive-backup DIR]
"""
import argparse, json, pickle, shutil, time
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

SEED = 42
RES = 224
MAX_DESC_PER_IMAGE_FOR_VOCAB = 200
VOCAB_SIZES = [100, 200, 500]
SPLITS = ["train", "val", "test"]
EXPECTED = {"train": 2944, "val": 736, "test": 3669}


# ----------------------------------------------------------------- paths / data
def find_image_dir(repo: Path) -> Path:
    for c in [repo / "data/oxford-iiit-pet/images", repo / "data/images",
              repo / "data/oxford-iiit-pet/oxford-iiit-pet/images"]:
        if c.is_dir() and any(c.glob("*.jpg")):
            return c
    raise FileNotFoundError("Could not find the Oxford-IIIT Pet images folder under data/.")


def load_split(repo: Path, split: str, img_index: dict) -> pd.DataFrame:
    """Read the team's CSV unchanged and add a resolved 'abs_path' column."""
    df = pd.read_csv(repo / "splits" / f"{split}.csv")
    for col in ["image_id", "image_path", "label", "breed"]:
        if col not in df.columns:
            raise KeyError(f"{split}.csv is missing column '{col}'")
    paths, missing = [], []
    for _, r in df.iterrows():
        stem = Path(str(r["image_id"])).stem
        p = img_index.get(stem) or img_index.get(Path(str(r["image_path"])).stem)
        if p is None:
            missing.append(str(r["image_id"]))
        paths.append(p)
    if missing:
        raise FileNotFoundError(f"{split}: {len(missing)} images not found, e.g. {missing[:5]}")
    df["abs_path"] = [str(p) for p in paths]
    return df


# ----------------------------------------------------------------- SIFT
def sift_descriptors(path: str, sift) -> np.ndarray:
    """Return (n,128) float32 SIFT descriptors; (0,128) if none/failed. Raises on unreadable image."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"cannot read {path}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (RES, RES), interpolation=cv2.INTER_AREA)
    _, d = sift.detectAndCompute(gray, None)
    if d is None or len(d) == 0:
        return np.zeros((0, 128), np.float32)
    return d.astype(np.float32)


def extract_split(df: pd.DataFrame, split: str, desc_dir: Path, force: bool) -> dict:
    cache = desc_dir / f"{split}_descriptors.pkl"
    ids = df["image_id"].astype(str).tolist()
    if cache.exists() and not force:
        with open(cache, "rb") as f:
            obj = pickle.load(f)
        if obj["image_ids"] == ids:
            print(f"[{split}] loaded cached descriptors ({len(ids)} images)")
            return obj
        print(f"[{split}] cache does not match the CSV, recomputing")
    sift = cv2.SIFT_create()
    descs, failed = [], []
    t0 = time.perf_counter()
    for i, p in enumerate(df["abs_path"]):
        try:
            descs.append(sift_descriptors(p, sift))
        except Exception as e:
            failed.append({"image_id": ids[i], "error": str(e)})
            descs.append(np.zeros((0, 128), np.float32))
        if (i + 1) % 500 == 0 or i + 1 == len(ids):
            print(f"[{split}] SIFT {i+1}/{len(ids)}  ({time.perf_counter()-t0:.0f}s)")
    total = time.perf_counter() - t0
    obj = {"image_ids": ids, "descriptors": descs, "total_time_s": total,
           "time_per_image_s": total / len(ids), "failed": failed}
    with open(cache, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    return obj


# ----------------------------------------------------------------- vocabulary
def sample_for_vocab(descs: list, rng: np.random.Generator) -> np.ndarray:
    parts = []
    for d in descs:
        if len(d) == 0:
            continue
        if len(d) > MAX_DESC_PER_IMAGE_FOR_VOCAB:
            d = d[rng.choice(len(d), MAX_DESC_PER_IMAGE_FOR_VOCAB, replace=False)]
        parts.append(d)
    return np.vstack(parts).astype(np.float32)


def get_vocabulary(K: int, train_descs: list, vocab_dir: Path, meta_dir: Path, force: bool):
    path = vocab_dir / f"vocabulary_{K}.joblib"
    info_path = meta_dir / f"vocab_fit_info_{K}.json"
    if path.exists() and info_path.exists() and not force:
        print(f"[K={K}] loaded cached vocabulary")
        return joblib.load(path), json.load(open(info_path))
    rng = np.random.default_rng(SEED)      # same sample for every K
    X = sample_for_vocab(train_descs, rng)
    if len(X) < K:
        raise ValueError(f"Only {len(X)} TRAIN descriptors for K={K}")
    t0 = time.perf_counter()
    km = MiniBatchKMeans(n_clusters=K, batch_size=4096, n_init=3, max_iter=100,
                         random_state=SEED).fit(X)
    info = {"K": K, "fit_time_s": time.perf_counter() - t0,
            "n_descriptors_used": int(len(X)), "fit_split": "train",
            "max_desc_per_image": MAX_DESC_PER_IMAGE_FOR_VOCAB, "seed": SEED}
    print(f"[K={K}] k-means fitted on {len(X)} TRAIN descriptors in {info['fit_time_s']:.0f}s")
    joblib.dump(km, path)
    json.dump(info, open(info_path, "w"), indent=2)
    return km, info


# ----------------------------------------------------------------- histograms
def build_histograms(descs: list, km, chunk: int = 200_000) -> np.ndarray:
    """Nearest-word counts for ALL descriptors of each image, then L1 normalisation."""
    n, K = len(descs), km.n_clusters
    counts = np.array([len(d) for d in descs])
    if counts.sum() == 0:
        return np.zeros((n, K), np.float32)
    allD = np.vstack([d for d in descs if len(d)]).astype(np.float32)
    owner = np.repeat(np.arange(n, dtype=np.int64), counts)
    words = np.concatenate([km.predict(allD[i:i + chunk]) for i in range(0, len(allD), chunk)])
    H = np.bincount(owner * K + words, minlength=n * K).reshape(n, K).astype(np.float64)
    s = H.sum(1, keepdims=True)
    H = np.divide(H, s, out=np.zeros_like(H), where=s > 0)     # empty image -> zero histogram
    return H.astype(np.float32)


# ----------------------------------------------------------------- 1-NN (VAL selection only)
def one_nn_accuracy(Xtr, ytr, Xq, yq) -> float:
    """Euclidean 1-NN, features standardised with TRAIN statistics. Replace with the team's
    1-NN if you want identical code; the result should be the same."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    A = ((Xtr - mu) / sd).astype(np.float64)
    B = ((Xq - mu) / sd).astype(np.float64)
    d2 = (B ** 2).sum(1)[:, None] - 2 * B @ A.T + (A ** 2).sum(1)[None, :]
    return float((ytr[d2.argmin(1)] == yq).mean())


# ----------------------------------------------------------------- plots
def make_plots(results, bestK, H_train, df_train, train_descs, res_dir: Path):
    res_dir.mkdir(parents=True, exist_ok=True)
    Ks = sorted(results)
    plt.figure(figsize=(5, 3.5))
    plt.plot(Ks, [results[k]["val_acc_1nn"] for k in Ks], "o-")
    plt.xlabel("Vocabulary size K"); plt.ylabel("VAL 1-NN accuracy")
    plt.title("BoVW: VAL accuracy vs vocabulary size"); plt.grid(alpha=.3)
    plt.xticks(Ks); plt.tight_layout()
    plt.savefig(res_dir / "bovw_val_acc_vs_K.png", dpi=150); plt.close()

    # histograms of 4 images from different breeds
    labels = df_train["label"].values
    picks, seen = [], set()
    for i, l in enumerate(labels):
        if l not in seen:
            seen.add(l); picks.append(i)
        if len(picks) == 4:
            break
    fig, axs = plt.subplots(2, 2, figsize=(10, 5), sharey=True)
    for ax, i in zip(axs.ravel(), picks):
        ax.bar(range(H_train.shape[1]), H_train[i], width=1.0)
        ax.set_title(f"{df_train['breed'].iloc[i]}  ({len(train_descs[i])} descriptors)", fontsize=9)
    fig.suptitle(f"BoVW histograms (K={bestK}, L1-normalised)")
    fig.supxlabel("visual word"); fig.tight_layout()
    fig.savefig(res_dir / "bovw_example_histograms.png", dpi=150); plt.close(fig)

    # keypoint visualisation for the same images
    sift = cv2.SIFT_create()
    fig, axs = plt.subplots(1, len(picks), figsize=(3.2 * len(picks), 3.4))
    for ax, i in zip(np.atleast_1d(axs), picks):
        bgr = cv2.resize(cv2.imread(df_train["abs_path"].iloc[i]), (RES, RES), interpolation=cv2.INTER_AREA)
        kp = sift.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None)
        vis = cv2.drawKeypoints(bgr, kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)); ax.axis("off")
        ax.set_title(f"{df_train['breed'].iloc[i]}\n{len(kp)} keypoints", fontsize=8)
    fig.tight_layout(); fig.savefig(res_dir / "bovw_keypoints.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------- validation
def validate(out: Path, dfs: dict, bestK: int, meta: dict):
    print("\n=== FINAL VALIDATION ===")
    ok = True
    def check(name, cond):
        nonlocal ok
        print(("PASS  " if cond else "FAIL  ") + name); ok &= bool(cond)
    for s in SPLITS:
        X = np.load(out / f"{s}_features.npy"); y = np.load(out / f"{s}_labels.npy")
        check(f"{s}: rows = {EXPECTED[s]} (got {X.shape[0]})", X.shape[0] == EXPECTED[s])
        check(f"{s}: dim = K = {bestK} (got {X.shape[1]})", X.shape[1] == bestK)
        check(f"{s}: labels equal the CSV", np.array_equal(y, dfs[s]["label"].values))
        sums = X.sum(1)
        check(f"{s}: each histogram sums to 1 or is all-zero",
              bool(np.all((np.abs(sums - 1) < 1e-4) | (sums == 0))))
        check(f"{s}: no NaN/inf", bool(np.isfinite(X).all()))
        print(f"      zero histograms: {int((sums == 0).sum())}")
    fd = json.load(open(out / "metadata/feature_dictionary.json"))
    check("feature dictionary has K entries", len(fd) == bestK)
    check("vocabulary fitted on TRAIN only", meta["vocabulary_fit_split"] == "train")
    check("K selected on VAL only; TEST accuracy never computed",
          meta["selection_split"] == "val" and meta["test_used_for_decisions"] is False)
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return ok


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=None)
    ap.add_argument("--force", action="store_true", help="recompute descriptors and vocabularies")
    ap.add_argument("--drive-backup", default=None, help="copy features/bovw to this folder")
    a = ap.parse_args()
    repo = Path(a.repo).resolve() if a.repo else (
        Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd())
    t_start = time.perf_counter()

    out = repo / "features" / "bovw"
    desc_dir, vocab_dir, meta_dir = out / "descriptors", out / "vocabularies", out / "metadata"
    for d in [desc_dir, vocab_dir, meta_dir, repo / "results"]:
        d.mkdir(parents=True, exist_ok=True)

    img_dir = find_image_dir(repo)
    img_index = {p.stem: p for ext in ("*.jpg", "*.jpeg", "*.png") for p in img_dir.glob(ext)}
    print("Images:", img_dir, f"({len(img_index)} files)")
    dfs = {s: load_split(repo, s, img_index) for s in SPLITS}
    for s in SPLITS:
        assert len(dfs[s]) == EXPECTED[s], f"{s}: {len(dfs[s])} rows, expected {EXPECTED[s]}"
        print(f"{s}: {len(dfs[s])} images, {dfs[s]['label'].nunique()} classes")

    # 1) SIFT (cached per split)
    D = {s: extract_split(dfs[s], s, desc_dir, a.force) for s in SPLITS}
    counts = {s: np.array([len(d) for d in D[s]["descriptors"]]) for s in SPLITS}
    times = {s: {"total_time_s": D[s]["total_time_s"], "time_per_image_s": D[s]["time_per_image_s"],
                 "n_images": len(counts[s]), "total_descriptors": int(counts[s].sum()),
                 "mean_descriptors_per_image": float(counts[s].mean()),
                 "min_descriptors": int(counts[s].min()), "max_descriptors": int(counts[s].max()),
                 "images_with_zero_descriptors": int((counts[s] == 0).sum()),
                 "failed_images": D[s]["failed"]} for s in SPLITS}
    for s in SPLITS:
        t = times[s]
        print(f"{s}: {t['time_per_image_s']*1000:.1f} ms/img, {t['total_descriptors']} descriptors, "
              f"{len(t['failed_images'])} failed, {t['images_with_zero_descriptors']} empty")

    ytr, yva = dfs["train"]["label"].values, dfs["val"]["label"].values

    # 2) vocabularies + VAL selection (TRAIN and VAL only)
    results = {}
    for K in VOCAB_SIZES:
        km, info = get_vocabulary(K, D["train"]["descriptors"], vocab_dir, meta_dir, a.force)
        t0 = time.perf_counter()
        Htr = build_histograms(D["train"]["descriptors"], km)
        Hva = build_histograms(D["val"]["descriptors"], km)
        h_time = (time.perf_counter() - t0) / (len(Htr) + len(Hva))
        acc = one_nn_accuracy(Htr, ytr, Hva, yva)
        results[K] = {"val_acc_1nn": acc, "vocab_fit_time_s": info["fit_time_s"],
                      "n_descriptors_used_for_vocab": info["n_descriptors_used"],
                      "histogram_time_per_image_s": h_time}
        print(f"[K={K}] VAL 1-NN accuracy = {acc:.4f}")
    bestK = max(sorted(results), key=lambda k: results[k]["val_acc_1nn"])   # ties -> smaller K
    print(f"\nChosen vocabulary size (VAL only): K={bestK}")

    # 3) final features with the chosen vocabulary
    km = joblib.load(vocab_dir / f"vocabulary_{bestK}.joblib")
    shutil.copyfile(vocab_dir / f"vocabulary_{bestK}.joblib", vocab_dir / "best_vocabulary.joblib")
    feats, h_times = {}, {}
    for s in SPLITS:
        t0 = time.perf_counter()
        feats[s] = build_histograms(D[s]["descriptors"], km)
        h_times[s] = (time.perf_counter() - t0) / len(feats[s])
        np.save(out / f"{s}_features.npy", feats[s])
        np.save(out / f"{s}_labels.npy", dfs[s]["label"].values.astype(np.int64))
    times["histogram_time_per_image_s"] = h_times

    # 4) metadata
    fdict = [{"index": j, "name": f"bovw_word_{j:03d}", "method": "BoVW (SIFT + k-means)",
              "computation": f"L1-normalised frequency of visual word {j} among all SIFT descriptors "
                             f"of the image (K={bestK}, nearest-centroid assignment)",
              "preprocessing": "BGR->grayscale, resize to 224x224 (INTER_AREA), OpenCV SIFT, float32",
              "resolution": f"{RES}x{RES}"} for j in range(bestK)]
    json.dump(fdict, open(meta_dir / "feature_dictionary.json", "w"), indent=2)
    json.dump(times, open(meta_dir / "extraction_times.json", "w"), indent=2)
    json.dump({str(k): v for k, v in results.items()}, open(meta_dir / "vocabulary_results.json", "w"), indent=2)
    meta = {"method": "BoVW", "selected_K": bestK, "candidate_K": VOCAB_SIZES, "seed": SEED,
            "resolution": RES, "max_desc_per_image_for_vocab": MAX_DESC_PER_IMAGE_FOR_VOCAB,
            "kmeans": "sklearn MiniBatchKMeans(batch_size=4096, n_init=3, max_iter=100)",
            "selection_classifier": "1-NN, Euclidean, TRAIN-standardised features",
            "selection_split": "val", "vocabulary_fit_split": "train",
            "test_used_for_decisions": False,
            "split_sizes": {s: len(dfs[s]) for s in SPLITS},
            "feature_matrix_MB": {s: feats[s].nbytes / 1e6 for s in SPLITS},
            "total_runtime_s": time.perf_counter() - t_start,
            "image_dir": str(img_dir)}
    json.dump(meta, open(meta_dir / "bovw_metadata.json", "w"), indent=2)

    make_plots(results, bestK, feats["train"], dfs["train"], D["train"]["descriptors"], repo / "results")
    ok = validate(out, dfs, bestK, meta)

    if a.drive_backup:
        shutil.copytree(out, Path(a.drive_backup), dirs_exist_ok=True)
        print("Backed up to", a.drive_backup)
    print(f"Total runtime: {time.perf_counter()-t_start:.0f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
