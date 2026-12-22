"""Delta-V update against the full product, for Popcorn and FlashKKM (TF32).

One dataset, one k, one start (nearest of k random points, the same for all
methods), gaussian kernel with gamma = 1/d, a fixed number of iterations (no
convergence test). Methods:
  popcorn        Kmeans::run as it is (SpMM with V, n nonzeros)
  popcorn_delta  delta-V mode (threshold 0.5)
  popcorn_full   delta-V code with threshold 0: a full product in every iteration
                 (control: cost of the new code path without delta updates)
  flash          FlashKmeans::run as it is
  flash_delta    delta-V mode (threshold from --flash-threshold)
  flash_full     control, as popcorn_full
Timed: every iteration separately (host clock after a device synchronization at
the end of the iteration; the first iteration includes the allocations of
run()), and init_seconds (data to the GPU; popcorn: the kernel matrix). Not
timed: loading the data, z-score, the starts, the float64 objective. The
methods run in turn (round robin) --reps times after one warm-up fit of each;
the median over the repetitions is taken per iteration."""
import argparse
import json
import numpy as np
from popcorn import _popcorn
from common import load, seed_starts, objective64

p = argparse.ArgumentParser()
p.add_argument("data")
p.add_argument("-k", type=int, default=100)
p.add_argument("--iters", type=int, default=100)
p.add_argument("--reps", type=int, default=3)
p.add_argument("--flash-threshold", type=float, default=0.25)
p.add_argument("--popcorn-threshold", type=float, default=0.5)
p.add_argument("--methods", default="popcorn,popcorn_delta,popcorn_full,flash,flash_delta,flash_full")
p.add_argument("--json", default=None)
a = p.parse_args()

X = load(a.data)
n, d = X.shape
gamma = 1.0 / d
start = seed_starts(X, a.k, 1)[0]

DELTA = {
    "popcorn": dict(record_times=True),
    "popcorn_delta": dict(enabled=True, threshold=a.popcorn_threshold),
    "popcorn_full": dict(enabled=True, threshold=0.0),
    "flash": dict(record_times=True),
    "flash_delta": dict(enabled=True, threshold=a.flash_threshold),
    "flash_full": dict(enabled=True, threshold=0.0),
}


def fit(method, iters, **extra):
    delta = dict(DELTA[method])
    delta.update(extra)
    return _popcorn.fit(X, a.k, algorithm=method.split("_")[0], kernel="gaussian", gamma=gamma, coef0=1.0, degree=2,
                        zscore=False, fp16=False, max_iter=iters, tol=1e-4, check_convergence=False, device=0,
                        init_labels=start, delta=delta)


methods = a.methods.split(",")
print(f"{a.data} n={n} d={d} k={a.k} iters={a.iters} reps={a.reps}", flush=True)
for m in methods:   # warm-up, not timed
    fit(m, 3)

runs = {m: [] for m in methods}
for rep in range(a.reps):
    for m in methods:
        runs[m].append(fit(m, a.iters))

out = dict(data=a.data, n=n, d=d, k=a.k, iters=a.iters, reps=a.reps, gamma=gamma,
           flash_threshold=a.flash_threshold, popcorn_threshold=a.popcorn_threshold, methods={})
base_labels = {}
for m in methods:
    rs = runs[m]
    it = np.median(np.stack([r["iter_seconds"] for r in rs]), axis=0)
    last = rs[-1]
    obj = objective64(X, last["labels"], gamma)
    entry = dict(init_seconds=float(np.median([r["init_seconds"] for r in rs])),
                 run_seconds=float(np.median([r["run_seconds"] for r in rs])),
                 run_seconds_all=[float(r["run_seconds"]) for r in rs],
                 iter_seconds=it.tolist(),
                 score=float(last["score"]), objective64=obj)
    if "delta" in m or "full" in m:
        entry["iter_moved"] = last["iter_moved"].tolist()
        entry["iter_delta"] = last["iter_delta"].tolist()
    alg = m.split("_")[0]
    if m == alg:
        base_labels[alg] = last["labels"]
    elif alg in base_labels:
        entry["labels_differ_from_base"] = int((last["labels"] != base_labels[alg]).sum())
    out["methods"][m] = entry
    print(f"  {m:14s} init {entry['init_seconds']:7.3f} s  run {entry['run_seconds']:8.3f} s  "
          f"first 10 it {1e3 * it[:10].sum():9.1f} ms  all {1e3 * it.sum():9.1f} ms  last it {1e3 * it[-1]:7.2f} ms  "
          f"objective {obj:.8e}  differ {entry.get('labels_differ_from_base', '-')}", flush=True)

# Error of the updated F after all iterations (separate runs, not timed)
for m in methods:
    if m.endswith("_delta"):
        r = fit(m, a.iters, check=True)
        out["methods"][m]["delta_error"] = float(r["delta_error"])
        out["methods"][m]["delta_scale"] = float(r["delta_scale"])
        r10 = fit(m, a.iters, refresh=10)
        out["methods"][m]["refresh10_objective64"] = objective64(X, r10["labels"], gamma)
        out["methods"][m]["refresh10_run_seconds"] = float(r10["run_seconds"])
        print(f"  {m}: max |F - F_full| = {r['delta_error']:.3e}, max |F_full| = {r['delta_scale']:.3e}; "
              f"refresh 10: objective {out['methods'][m]['refresh10_objective64']:.8e}, "
              f"run {r10['run_seconds']:.3f} s", flush=True)

if a.json:
    with open(a.json, "w") as f:
        json.dump(out, f, indent=1)
