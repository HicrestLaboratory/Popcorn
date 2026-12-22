"""Shared code of the delta-V experiments: data, starts, float64 objective."""
import os
import numpy as np

SRC = os.path.expanduser("~/m4646/hoon/popcorn_artifact/experiments/datasets")
CACHE = os.path.join(os.environ.get("SCRATCH", "."), "popcorn-bench/multi/data")


def load_svm(name):
    """A libsvm file of the Popcorn artifact as a dense float32 array (cached as .npy)"""
    path = os.path.join(CACHE, name + ".npy")
    if os.path.exists(path):
        return np.load(path)
    rows, cols, vals, n = [], [], [], 0
    with open(os.path.join(SRC, name + ".svm")) as f:
        for line in f:
            for p in line.split()[1:]:
                j, v = p.split(":")
                rows.append(n)
                cols.append(int(j) - 1)
                vals.append(float(v))
            n += 1
    X = np.zeros((n, max(cols) + 1), dtype=np.float32)
    X[np.array(rows), np.array(cols)] = np.array(vals, dtype=np.float32)
    os.makedirs(CACHE, exist_ok=True)
    np.save(path, X)
    return X


def load(data):
    """Dataset name, or synth:n:d:centers (gaussian blobs, seed 0). Returns the
    z-score normalized points as float32; the library runs with zscore off, so
    all methods and the float64 checks use the same values."""
    if data.startswith("synth"):
        _, n, d, c = data.split(":")
        n, d, c = int(n), int(d), int(c)
        rng = np.random.default_rng(0)
        centers = rng.normal(0, 4.0, size=(c, d))
        X = (centers[rng.integers(0, c, size=n)] + rng.normal(0, 1.0, size=(n, d))).astype(np.float32)
    else:
        X = load_svm(data)
    X = X.astype(np.float64)
    return ((X - X.mean(0)) / np.maximum(X.std(0), 1e-6)).astype(np.float32)


def seed_starts(X, k, s, seed=1):
    """s starts: each point goes to the nearest of k random points (float64)"""
    Xd = X.astype(np.float64)
    sq = (Xd ** 2).sum(1)
    rng = np.random.default_rng(seed)
    starts = []
    for _ in range(s):
        seeds = rng.choice(X.shape[0], size=k, replace=False)
        d2 = sq[seeds][None, :] - 2.0 * (Xd @ Xd[seeds].T)
        starts.append(np.argmin(d2, axis=1).astype(np.int32))
    return np.stack(starts)


def objective64(X, labels, gamma, block=4096):
    """Kernel k-means objective of the labels for the gaussian kernel, in
    float64: sum_i K_ii - sum_c (1/|c|) sum_{i,j in c} K_ij"""
    Xd = X.astype(np.float64)
    sq = (Xd ** 2).sum(1)
    total = float(X.shape[0])   # K_ii = 1
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        Xc, sc = Xd[idx], sq[idx]
        s = 0.0
        for a in range(0, len(idx), block):
            G = Xc[a:a + block] @ Xc.T
            s += np.exp(-gamma * np.maximum(sc[a:a + block, None] + sc[None, :] - 2.0 * G, 0.0)).sum()
        total -= s / len(idx)
    return total
