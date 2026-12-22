"""Check of the stacked delta mode against an exact float64 NumPy kernel k-means.

A subset of a dataset, gaussian kernel, s starts, a fixed number of iterations.
For Popcorn and FlashKKM, stacked runs with and without delta: number of labels
of each run that differ from the float64 result (after renumbering of the
clusters, which the stacked driver may permute) and the float64 objective."""
import argparse
import numpy as np
from scipy.optimize import linear_sum_assignment
from popcorn import _popcorn
from common import load, seed_starts, objective64

p = argparse.ArgumentParser()
p.add_argument("data")
p.add_argument("-k", type=int, default=10)
p.add_argument("-s", type=int, default=4)
p.add_argument("--n", type=int, default=5000)
p.add_argument("--iters", type=int, default=30)
a = p.parse_args()

X = np.ascontiguousarray(load(a.data)[:a.n])
n, d = X.shape
gamma = 1.0 / d
starts = seed_starts(X, a.k, a.s)
Xd = X.astype(np.float64)
sq = (Xd ** 2).sum(1)
K = np.exp(-gamma * np.maximum(sq[:, None] + sq[None, :] - 2.0 * Xd @ Xd.T, 0.0))


def reference(labels):
    labels = labels.copy()
    for _ in range(a.iters):
        Z = np.zeros((n, a.k))
        Z[np.arange(n), labels] = 1.0
        size = Z.sum(0)
        F = K @ Z
        with np.errstate(divide="ignore", invalid="ignore"):
            D = -2.0 * F / size + (Z * F).sum(0) / size ** 2
        D[:, size == 0] = np.inf
        labels = np.argmin(D, axis=1).astype(np.int32)
    return labels


def differ(x, y):
    O = np.zeros((a.k, a.k), dtype=np.int64)
    np.add.at(O, (x, y), 1)
    r, c = linear_sum_assignment(-O)
    return int(n - O[r, c].sum())


refs = [reference(starts[t]) for t in range(a.s)]
print(f"{a.data} n={n} d={d} k={a.k} s={a.s} iters={a.iters}")
print("  float64 objectives:", " ".join(f"{objective64(X, r, gamma):.8e}" for r in refs))
for alg in ["popcorn", "flash"]:
    for delta in [None, dict(enabled=True), dict(enabled=True, threshold=0.0)]:
        r = _popcorn.fit(X, a.k, algorithm=alg, kernel="gaussian", gamma=gamma, zscore=False, fp16=False,
                         max_iter=a.iters, check_convergence=False, init_labels=starts,
                         stacked=dict(n_runs=a.s), delta=delta)
        name = alg + ("" if delta is None else ("_delta" if "threshold" not in delta else "_delta_thr0"))
        extra = "" if delta is None else f"  delta updates {int(r['iter_delta'].sum())}"
        print(f"  {name:20s} labels differ from float64: {[differ(r['run_labels'][t], refs[t]) for t in range(a.s)]}"
              f"  objectives {' '.join(f'{objective64(X, r['run_labels'][t], gamma):.8e}' for t in range(a.s))}{extra}")
