"""Would the delta-V update work with stacked runs? Counts only, no timing.

s single Popcorn delta-V runs from s different starts (the starts of the
stacked-run study), with the labels of every iteration recorded. For each
iteration t >= 2 and run r, M_r is the set of points that changed cluster in
iteration t - 1. Printed and saved per iteration:
  sum_m    sum_r |M_r|     a stacked delta V has 2 sum_m nonzeros (plain stacked V: s n)
  union    |union_r M_r|   columns of K that a shared FlashKKM delta pass must compute
                           (separate delta passes: sum_m columns; full shared pass: n)
"""
import argparse
import json
import numpy as np
from popcorn import _popcorn
from common import load, seed_starts

p = argparse.ArgumentParser()
p.add_argument("data")
p.add_argument("-k", type=int, default=100)
p.add_argument("-s", type=int, default=10)
p.add_argument("--iters", type=int, default=100)
p.add_argument("--json", default=None)
a = p.parse_args()

X = load(a.data)
n, d = X.shape
starts = seed_starts(X, a.k, a.s)
moved = np.zeros((a.s, a.iters, n), dtype=bool)
block_fraction = np.zeros(a.iters)   # run 0: see below
for r in range(a.s):
    res = _popcorn.fit(X, a.k, algorithm="popcorn", kernel="gaussian", gamma=1.0 / d, zscore=False, fp16=False,
                       max_iter=a.iters, check_convergence=False, init_labels=starts[r],
                       delta=dict(enabled=True, record_labels=True))
    H = np.concatenate([starts[r][None, :], res["iter_labels"]])   # labels before iteration 1, 2, ...
    moved[r] = H[1:] != H[:-1]                                      # moved[r, t]: changed in iteration t + 1
    if r == 0:
        # Block skipping without compaction (FlashKKM): points sorted by their cluster before the
        # change, blocks of 128; fraction of blocks with at least one moved point
        for t in range(a.iters):
            order = np.argsort(H[t], kind="stable")
            mv = moved[0, t][order]
            pad = (-n) % 128
            blocks = np.concatenate([mv, np.zeros(pad, dtype=bool)]).reshape(-1, 128)
            block_fraction[t] = blocks.any(axis=1).mean()
sum_m = moved.sum(axis=(0, 2))
union = moved.any(axis=0).sum(axis=1)
print(f"{a.data} n={n} d={d} k={a.k} s={a.s}")
print("  moved in iteration   sum_m/(s n)   union/n   sum_m/union   run 0: moved/n   blocks with a moved point")
for t in [0, 1, 2, 4, 9, 19, 29, 49, 99]:
    if t < a.iters:
        print(f"  {t + 1:5d}              {sum_m[t] / (a.s * n):10.4f}   {union[t] / n:8.4f}   "
              f"{sum_m[t] / max(union[t], 1):8.2f}   {moved[0, t].sum() / n:10.4f}   {block_fraction[t]:8.4f}")
if a.json:
    json.dump(dict(data=a.data, n=n, d=d, k=a.k, s=a.s, iters=a.iters, sum_m=sum_m.tolist(), union=union.tolist(),
                   run0_moved=moved[0].sum(axis=1).tolist(), run0_block_fraction=block_fraction.tolist()),
              open(a.json, "w"), indent=1)
