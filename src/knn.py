import numpy as np


def fit_standardizer(X_train: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean and std on TRAIN only."""
    X_train = np.asarray(X_train, dtype=np.float64)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std < eps, 1.0, std)  # avoid division by zero for constant features
    return mean, std


def apply_standardizer(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Standardise a feature matrix using precomputed TRAIN statistics."""
    return (np.asarray(X, dtype=np.float64) - mean) / std


def euclidean_distances(X_query: np.ndarray, X_train: np.ndarray) -> np.ndarray:
    """Vectorised pairwise Euclidean distance matrix of shape (n_query, n_train)."""
    q_sq = np.sum(X_query ** 2, axis=1, keepdims=True)
    t_sq = np.sum(X_train ** 2, axis=1, keepdims=True).T
    d2 = q_sq + t_sq - 2.0 * (X_query @ X_train.T)
    return np.sqrt(np.maximum(d2, 0.0))


def cosine_distances(X_query: np.ndarray, X_train: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Vectorised pairwise cosine distance (1 - cosine similarity) of shape (n_query, n_train)."""
    q_norm = np.linalg.norm(X_query, axis=1, keepdims=True)
    t_norm = np.linalg.norm(X_train, axis=1, keepdims=True)

    Q = np.divide(X_query, q_norm, out=np.zeros_like(X_query), where=q_norm > eps)
    T = np.divide(X_train, t_norm, out=np.zeros_like(X_train), where=t_norm > eps)

    sim = np.clip(Q @ T.T, -1.0, 1.0)
    return 1.0 - sim


def _majority_vote_with_tiebreak(sorted_nbr_labels: np.ndarray) -> int:
    """
    Majority vote over K neighbour labels sorted by ascending distance.
    Ties are broken by choosing the label whose closest neighbour has the smallest distance.
    """
    labels, first_idx, counts = np.unique(
        sorted_nbr_labels, return_index=True, return_counts=True
    )
    max_count = counts.max()
    tied_mask = counts == max_count
    # Because sorted_nbr_labels is ordered nearest-first, the smallest first_idx wins the tie
    winner_pos = np.argmin(first_idx[tied_mask])
    return int(labels[tied_mask][winner_pos])


def knn_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
    k: int = 1,
    metric: str = "euclidean",
    standardize: bool = True,
    batch_size: int = 512,
) -> np.ndarray:
    """
    Predict class labels for X_query using K-NN with uniform weighting.

    Parameters
    ----------
    X_train : (N_train, D) array
    y_train : (N_train,) integer label array
    X_query : (N_query, D) array
    k       : number of nearest neighbours (k >= 1)
    metric  : 'euclidean' or 'cosine'
    standardize : if True, standardise features using TRAIN mean/std only
    batch_size  : number of query images processed per vectorised matrix multiply
    """
    if k < 1 or k > len(X_train):
        raise ValueError(f"k must be between 1 and {len(X_train)}, got {k}.")
    if metric not in ("euclidean", "cosine"):
        raise ValueError(f"metric must be 'euclidean' or 'cosine', got '{metric}'.")

    y_train = np.asarray(y_train, dtype=np.int64)

    if standardize:
        mean, std = fit_standardizer(X_train)
        X_tr = apply_standardizer(X_train, mean, std)
        X_q = apply_standardizer(X_query, mean, std)
    else:
        X_tr = np.asarray(X_train, dtype=np.float64)
        X_q = np.asarray(X_query, dtype=np.float64)

    dist_fn = euclidean_distances if metric == "euclidean" else cosine_distances
    n_query = X_q.shape[0]
    preds = np.empty(n_query, dtype=np.int64)

    for start in range(0, n_query, batch_size):
        end = min(start + batch_size, n_query)
        dists = dist_fn(X_q[start:end], X_tr)  # (batch, N_train)

        if k == 1:
            nearest = np.argmin(dists, axis=1)
            preds[start:end] = y_train[nearest]
        else:
            # Grab the K smallest distances, then sort those K in ascending order
            top_k_idx = np.argpartition(dists, kth=k - 1, axis=1)[:, :k]
            row_idx = np.arange(end - start)[:, None]
            top_k_dists = dists[row_idx, top_k_idx]
            order = np.argsort(top_k_dists, axis=1)
            sorted_idx = top_k_idx[row_idx, order]
            sorted_labels = y_train[sorted_idx]

            for i in range(end - start):
                preds[start + i] = _majority_vote_with_tiebreak(sorted_labels[i])

    return preds


def one_nn_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
    standardize: bool = True,
    batch_size: int = 512,
) -> np.ndarray:
    """1-NN classifier under Euclidean distance with TRAIN-only standardisation."""
    return knn_predict(
        X_train,
        y_train,
        X_query,
        k=1,
        metric="euclidean",
        standardize=standardize,
        batch_size=batch_size,
    )


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute classification accuracy."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def macro_f1_score(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 37) -> float:
    """Compute macro-averaged F1 score across all classes using NumPy only."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    f1s = []
    for c in range(n_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


if __name__ == "__main__":
    # Quick sanity check for 1-NN, K-NN, and tie-breaking
    X_tr = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [10.0, 10.0]])
    y_tr = np.array([1, 2, 2, 1])
    X_te = np.array([[0.1, 0.0], [1.5, 0.0]])

    # For [0.1, 0.0], k=3 neighbours are labels [1, 2, 2] -> majority is 2
    # For [0.1, 0.0], k=2 neighbours are labels [1, 2] -> tie broken by nearest (label 1)
    print("1-NN:", one_nn_predict(X_tr, y_tr, X_te, standardize=False))
    print("2-NN (tie-break):", knn_predict(X_tr, y_tr, X_te, k=2, standardize=False))
    print("3-NN (euclidean):", knn_predict(X_tr, y_tr, X_te, k=3, metric="euclidean", standardize=False))
    print("3-NN (cosine):", knn_predict(X_tr, y_tr, X_te, k=3, metric="cosine", standardize=False))