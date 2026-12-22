"""Delta-V update with stacked runs, for Popcorn and FlashKKM (TF32).

One dataset, one k, s starts (nearest of k random points, the same for all
methods), gaussian kernel with gamma = 1/d, a fixed number of iterations (no
convergence test, so no run leaves the stacked V). Methods, for each algorithm:
  <alg>_stacked         one stacked fit (existing code, cluster matching on)
  <alg>_stacked_delta   one stacked fit in delta mode
  <alg>_separate        s single fits, existing code; iteration times added over the fits
  <alg>_separate_delta  s single fits in delta mode; iteration times added over the fits
Timed: every iteration separately (host clock after a device synchronization).
init_seconds is reported one time for the separate methods (the kernel matrix
of Popcorn can be shared). The methods run in turn --reps times after a warm-up;
the median over the repetitions is taken per iteration. The float64 objective
of every run is computed on the CPU and not timed."""
import argparse
import json
import numpy as np
from popcorn import _popcorn
from common import load, seed_starts, objective64

p = argparse.ArgumentParser()
p.add_argument("data")
p.add_argument("-k", type=int, default=100)
p.add_argument("-s", type=int, default=10)
p.add_argument("--iters", type=int, default=100)
p.add_argument("--reps", type=int, default=3)
p.add_argument("--flash-threshold", type=float, default=-1.0)
p.add_argument("--algorithms", default="popcorn,flash")
p.add_argument("--json", default=None)
a = p.parse_args()

X = load(a.data)
n, d = X.shape
gamma = 1.0 / d
starts = seed_starts(X, a.k, a.s)
common = dict(kernel="gaussian", gamma=gamma, coef0=1.0, degree=2, zscore=False, fp16=False, tol=1e-4,
              check_convergence=False, device=0)


def run(method, iters):
    alg, kind = method.split("_", 1)
    delta = dict(enabled=True) if kind.endswith("delta") else dict(record_times=True)
    if kind.startswith("stacked"):
        if alg == "flash" and "enabled" in delta and a.flash_threshold >= 0:
            delta["threshold"] = a.flash_threshold
        r = _popcorn.fit(X, a.k, algorithm=alg, max_iter=iters, init_labels=starts, stacked=dict(n_runs=a.s),
                         delta=delta, **common)
        return dict(init=r["init_seconds"], run=r["run_seconds"], it=r["iter_seconds"],
                    moved=r["iter_moved"], delta=r["iter_delta"], labels=r["run_labels"])
    it, labels, init, total, moved = np.zeros(iters), [], 0.0, 0.0, np.zeros(iters)
    for t in range(a.s):
        r = _popcorn.fit(X, a.k, algorithm=alg, max_iter=iters, init_labels=starts[t], delta=delta, **common)
        it += r["iter_seconds"]
        total += r["run_seconds"]
        init = r["init_seconds"] if t == 0 else min(init, r["init_seconds"])
        labels.append(r["labels"])
        if "enabled" in delta:
            moved += r["iter_moved"]
    return dict(init=init, run=total, it=it, moved=moved, delta=np.zeros(iters), labels=np.stack(labels))


methods = [f"{alg}_{kind}" for alg in a.algorithms.split(",")
           for kind in ["stacked", "stacked_delta", "separate", "separate_delta"]]
print(f"{a.data} n={n} d={d} k={a.k} s={a.s} iters={a.iters} reps={a.reps}", flush=True)
for m in methods:   # warm-up, not timed
    if "separate" not in m:
        run(m, 3)
runs = {m: [] for m in methods}
for rep in range(a.reps):
    for m in methods:
        runs[m].append(run(m, a.iters))

out = dict(data=a.data, n=n, d=d, k=a.k, s=a.s, iters=a.iters, reps=a.reps, gamma=gamma,
           flash_threshold=a.flash_threshold, methods={})
for m in methods:
    rs = runs[m]
    it = np.median(np.stack([r["it"] for r in rs]), axis=0)
    last = rs[-1]
    obj = [objective64(X, last["labels"][t], gamma) for t in range(a.s)]
    out["methods"][m] = dict(init_seconds=float(np.median([r["init"] for r in rs])),
                             run_seconds=float(np.median([r["run"] for r in rs])),
                             iter_seconds=it.tolist(), iter_moved=np.asarray(last["moved"]).astype(float).tolist(),
                             iter_delta=np.asarray(last["delta"]).astype(int).tolist(), objective64=obj)
    print(f"  {m:24s} init {out['methods'][m]['init_seconds']:7.3f} s  first 20 it {1e3 * it[:20].sum():9.1f} ms  "
          f"all {1e3 * it.sum():9.1f} ms  last it {1e3 * it[-1]:7.2f} ms  delta updates "
          f"{int(np.sum(last['delta']))}  best objective {min(obj):.8e}  mean {np.mean(obj):.8e}", flush=True)
if a.json:
    with open(a.json, "w") as f:
        json.dump(out, f, indent=1)
