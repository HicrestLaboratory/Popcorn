"""Check of the delta-V mode against an exact float64 NumPy kernel k-means.

A subset of a dataset (first --n points), gaussian kernel, one start, a fixed
number of iterations. Prints, for each method, the number of labels that
differ from the float64 result and the float64 objective."""
import argparse
import numpy as np
from popcorn import _popcorn
from common import load, seed_starts, objective64

p = argparse.ArgumentParser()
p.add_argument("data")
p.add_argument("-k", type=int, default=10)
p.add_argument("--n", type=int, default=5000)
p.add_argument("--iters", type=int, default=30)
a = p.parse_args()

X = np.ascontiguousarray(load(a.data)[:a.n])
n, d = X.shape
gamma = 1.0 / d
start = seed_starts(X, a.k, 1)[0]

Xd = X.astype(np.float64)
sq = (Xd ** 2).sum(1)
K = np.exp(-gamma * np.maximum(sq[:, None] + sq[None, :] - 2.0 * Xd @ Xd.T, 0.0))
labels = start.copy()
moved = []
for _ in range(a.iters):
    Z = np.zeros((n, a.k))
    Z[np.arange(n), labels] = 1.0
    size = Z.sum(0)
    F = K @ Z
    with np.errstate(divide="ignore", invalid="ignore"):
        ct = (Z * F).sum(0) / size ** 2
        D = -2.0 * F / size + ct
    D[:, size == 0] = np.inf
    new = np.argmin(D, axis=1).astype(np.int32)
    moved.append(int((new != labels).sum()))
    labels = new
print(f"{a.data} n={n} d={d} k={a.k} iters={a.iters}; float64 moved per iteration: {moved}")
print(f"  float64        objective {objective64(X, labels, gamma):.10e}")
for m, delta in [("popcorn", None), ("popcorn", dict(enabled=True)), ("flash", None), ("flash", dict(enabled=True)),
                 ("popcorn", dict(enabled=True, threshold=0.0)), ("flash", dict(enabled=True, threshold=0.0))]:
    r = _popcorn.fit(X, a.k, algorithm=m, kernel="gaussian", gamma=gamma, zscore=False, fp16=False,
                     max_iter=a.iters, check_convergence=False, init_labels=start, delta=delta)
    name = m + ("" if delta is None else ("_delta" if "threshold" not in delta else "_full"))
    extra = "" if delta is None else f"  delta updates {int(r['iter_delta'].sum())}  moved {r['iter_moved'].tolist()}"
    print(f"  {name:14s} objective {objective64(X, r['labels'], gamma):.10e}  labels differ from float64: "
          f"{int((r['labels'] != labels).sum())}{extra}")
