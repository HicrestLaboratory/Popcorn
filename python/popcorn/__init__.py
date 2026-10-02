"""Kernel k-means on the GPU.

Two algorithms:

* ``"popcorn"``: stores the n x n kernel matrix on the GPU (4 n^2 bytes) and
  computes the distances with sparse linear algebra (cuSPARSE SpMM/SpMV).
* ``"flash"``: FlashKKM. Computes the kernel matrix block by block in every
  iteration and never stores it; GPU memory is O(n d + n k). TF32 tensor
  cores by default, FP16 with ``fp16=True``.

Example::

    import numpy as np
    import popcorn

    X = np.random.rand(10000, 64).astype(np.float32)
    km = popcorn.KernelKMeans(n_clusters=10, kernel="gaussian", zscore=True,
                              algorithm="flash").fit(X)
    km.labels_, km.score_, km.n_iter_
    km.predict(X_new)                       # clusters of new points

    # normalized cut of a gaussian affinity (weighted kernel k-means)
    nc = popcorn.KernelKMeansNormCut(n_clusters=10, affinity="gaussian", zscore=True).fit(X)
    nc.labels_, nc.ncut_
"""

import numpy as np

from . import _popcorn

__all__ = ["KMeans", "KernelKMeans", "KernelKMeansNormCut"]

_KERNELS = ("linear", "polynomial", "sigmoid", "gaussian", "precomputed")
_ALGORITHMS = ("popcorn", "flash")


def _is_sparse(A):
    try:
        import scipy.sparse
    except ImportError:
        return False
    return scipy.sparse.issparse(A)


def _symmetric_csr(A, what):
    """CSR arrays (indptr int64, indices int32, data float32) of a square
    symmetric scipy.sparse matrix, with sorted unique column indices."""
    A = A.tocsr().copy()
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"the {what} matrix must be square")
    A.sum_duplicates()   # also sorts the column indices (needed by cuSPARSE SpGEMM)
    A.sort_indices()
    asym = abs(A - A.T)
    if asym.nnz and asym.max() > 1e-5 * max(abs(A).max(), 1e-30):
        raise ValueError(f"the {what} matrix must be symmetric")
    return (np.ascontiguousarray(A.indptr, dtype=np.int64), np.ascontiguousarray(A.indices, dtype=np.int32),
            np.ascontiguousarray(A.data, dtype=np.float32))


def _sparse_points(X):
    """CSR arrays (indptr int64, indices int32, data float32) and n_features of
    a scipy.sparse points matrix, with sorted unique column indices."""
    X = X.tocsr().copy()
    X.sum_duplicates()
    X.sort_indices()
    return (np.ascontiguousarray(X.indptr, dtype=np.int64), np.ascontiguousarray(X.indices, dtype=np.int32),
            np.ascontiguousarray(X.data, dtype=np.float32), int(X.shape[1]))


def _check_sparse_points(algorithm, zscore, fp16):
    if algorithm != "popcorn":
        raise ValueError('sparse X needs algorithm="popcorn" (FlashKKM needs dense points)')
    if zscore or fp16:
        raise ValueError("zscore and fp16 cannot be used with sparse X")


def _cluster_counts(n_clusters):
    """(ks, is_list): the numbers of clusters as a list of ints"""
    if np.ndim(n_clusters) == 0:
        return [int(n_clusters)], False
    ks = [int(k) for k in np.asarray(n_clusters).ravel()]
    if len(ks) == 0:
        raise ValueError("n_clusters must not be empty")
    return ks, True


def _stacked_setup(init, random_state, n, ks, is_list, n_runs):
    """Initial clusters and the stacked-run options for the library.
    Returns (init_labels, stacked): stacked is None for one run from "mod",
    "random", or labels (the existing single-run code)."""
    n_runs = int(n_runs)
    if n_runs < 1:
        raise ValueError("n_runs must be at least 1")
    if is_list and n_runs != 1:
        raise ValueError("n_runs must be 1 when n_clusters is a list (each number of clusters runs once)")
    many = is_list or n_runs > 1
    if isinstance(init, str) and init == "auto":
        init = "seeds" if many else "mod"
    run_ks = ks if is_list else ks * n_runs
    rng = np.random.default_rng(random_state)
    if not many and not (isinstance(init, str) and init == "seeds"):
        return _init_labels(init, random_state, n, ks[0]), None
    stacked = dict(n_runs=n_runs, k_list=ks if is_list else None, init_seeds=False, seed=0, seed_points=None)
    if isinstance(init, str):
        if init == "seeds":
            if max(run_ks) > n:
                raise ValueError("n_clusters must be at most n_samples")
            stacked["init_seeds"] = True
            stacked["seed_points"] = np.concatenate([rng.choice(n, size=k, replace=False) for k in run_ks]).astype(np.int32)
            return None, stacked
        if init == "mod":
            if not is_list:
                raise ValueError('init="mod" gives the same start for every run; use "seeds" or "random" with n_runs > 1')
            return np.stack([np.arange(n) % k for k in run_ks]).astype(np.int32), stacked
        if init == "random":
            return np.stack([rng.integers(0, k, size=n) for k in run_ks]).astype(np.int32), stacked
        raise ValueError(f'init must be "auto", "seeds", "mod", "random", or an array of labels, not {init!r}')
    labels = np.asarray(init)
    if labels.ndim == 1 and len(run_ks) == 1:
        labels = labels[None, :]
    if labels.ndim != 2 or labels.shape != (len(run_ks), n):
        raise ValueError(f"init must have shape ({len(run_ks)}, {n}): one row of labels per run")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("init labels must be integers")
    for row, k in zip(labels, run_ks):
        if row.min() < 0 or row.max() >= k:
            raise ValueError("init labels must be integers in [0, n_clusters)")
    return np.ascontiguousarray(labels, dtype=np.int32), stacked


def _set_run_attributes(est, result, ks, is_list, ncut=False):
    """Fitted attributes from a library result (single or stacked runs)"""
    if "run_k" not in result:
        est.labels_ = result["labels"]
        est.score_ = result["score"]
        est.n_iter_ = result["n_iter"]
        est.n_clusters_ = ks[0]
        if ncut:
            est.ncut_ = result["ncut"]
        return
    est.run_labels_ = result["run_labels"]
    est.run_scores_ = result["run_score"]
    est.run_n_iter_ = result["run_n_iter"]
    if ncut:
        est.run_ncuts_ = result["run_ncut"]
    if is_list:
        est.labels_ = result["run_labels"]
        est.score_ = result["run_score"]
        est.n_iter_ = result["run_n_iter"]
        est.n_clusters_ = np.asarray(ks)
        if ncut:
            est.ncut_ = result["run_ncut"]
    else:
        b = int(result["best_run"])
        est.best_run_ = b
        est.labels_ = result["labels"]
        est.score_ = result["score"]
        est.n_iter_ = result["n_iter"]
        est.n_clusters_ = ks[0]
        if ncut:
            est.ncut_ = result["ncut"]


def _init_labels(init, random_state, n, k):
    """Initial clusters for the library: None (point i in cluster i mod k) or n int32 labels"""
    if isinstance(init, str):
        if init == "mod":
            return None
        if init == "random":
            return np.random.default_rng(random_state).integers(0, k, size=n).astype(np.int32)
        raise ValueError(f'init must be "mod", "random", or an array of labels, not {init!r}')
    labels = np.ascontiguousarray(init)
    if labels.ndim != 1 or labels.shape[0] != n:
        raise ValueError(f"init must have one label per point ({n})")
    if not np.issubdtype(labels.dtype, np.integer) or labels.min() < 0 or labels.max() >= k:
        raise ValueError("init labels must be integers in [0, n_clusters)")
    return labels.astype(np.int32)


class KernelKMeans:
    """Kernel k-means clustering on one GPU.

    Parameters
    ----------
    n_clusters : int or list of int
        Number of clusters. A list runs kernel k-means once for each value,
        stacked (see "Stacked runs"); labels_, score_, and n_iter_ then have
        one entry per value.
    kernel : {"gaussian", "linear", "polynomial", "sigmoid", "precomputed"}
        Kernel function (sklearn definitions):
        gaussian exp(-gamma ||x - y||^2), linear x.y,
        polynomial (gamma x.y + coef0)^degree, sigmoid tanh(gamma x.y + coef0).
        With "precomputed", ``fit`` takes a symmetric n x n kernel matrix,
        a dense ndarray or a scipy.sparse matrix (algorithm "popcorn" only).
        A dense matrix is stored on the GPU (4 n^2 bytes); a sparse one uses
        cuSPARSE SpGEMM (V K) in each iteration.
    gamma : float or None
        None: 1/d for gaussian, 1 for polynomial and sigmoid.
    coef0 : float
        Offset of the polynomial and sigmoid kernels.
    degree : int
        Degree of the polynomial kernel.
    algorithm : {"popcorn", "flash"}
        "popcorn" stores the kernel matrix; "flash" (FlashKKM) does not.
    fp16 : bool
        FP16 inputs for the Gram matrix X X^T (FP32 accumulation, tensor
        cores): in every FlashKKM pass, or once when "popcorn" builds the
        kernel matrix (which is still stored in FP32). The points are rounded
        to FP16. Needs |x| <= 65504 (use zscore=True or scale the data). Not
        for sparse X or kernel="precomputed"; predict with "popcorn" stays FP32.
    zscore : bool
        Z-score normalize each feature on the GPU before clustering.
    max_iter : int
        Maximum number of iterations.
    tol : float
        With check_convergence, stop when the objective changes by less than tol.
    check_convergence : bool
        False: always run max_iter iterations.
    device : int
        CUDA device.
    init : {"auto", "seeds", "mod", "random"} or array-like of int
        Initial clusters. "seeds": n_clusters distinct random points
        (random_state) are the first centroids, and each point starts in the
        cluster of the nearest seed in the kernel feature space. "mod" puts
        point i in cluster i mod n_clusters, "random" draws each label
        uniformly (random_state). An array gives the labels: shape
        (n_samples,), or (number of runs, n_samples) for stacked runs.
        "auto": "seeds" for stacked runs, else "mod".
    random_state : int or None
        Seed for init="seeds" and init="random".

    Attributes (after fit)
    ----------------------
    labels_ : ndarray of int32, shape (n_samples,)
        (n_clusters a list: shape (len(n_clusters), n_samples))
    score_ : float
        Kernel k-means objective sum_i ||phi(x_i) - mu_c(i)||^2 of the last iteration.
    n_iter_ : int
    n_clusters_ : int (n_clusters a list: ndarray)
    init_time_ : float
        Seconds for the setup (copy to the GPU; for "popcorn" also the kernel matrix).
    run_time_ : float
        Seconds for the iterations (stacked runs: all runs together).
    run_labels_, run_scores_, run_n_iter_ : stacked runs only, one entry per run
    best_run_ : int, fit with n_runs > 1 only: the run in labels_, score_, n_iter_

    Stacked runs
    ------------
    ``fit(X, n_runs=s)`` runs s instances from different initial clusters,
    and ``n_clusters=[k1, k2, ...]`` one instance per number of clusters.
    The instances share the kernel matrix (or the FlashKKM pass), and each
    iteration computes the cluster sums of all instances with one product
    with the stacked cluster indicator V (sum_t k_t rows). Each instance
    stops when it converges. With n_runs > 1 the run with the lowest score
    gives labels_, score_, and n_iter_. With "popcorn" the linear kernel also
    uses the stored kernel matrix.

    Sparse X
    --------
    ``fit`` also takes a scipy.sparse points matrix (algorithm "popcorn" only;
    no zscore or fp16). The Gram matrix X X^T is computed with cuSPARSE
    SpGEMM. If kappa(0) = 0 (linear; polynomial and sigmoid with coef0 = 0),
    K = kappa(X X^T) stays sparse and each iteration computes V K with
    SpGEMM. Otherwise (gaussian; polynomial and sigmoid with coef0 != 0) K is
    dense (4 n^2 bytes) and each iteration uses SpMM. ``predict`` is not
    available after a fit with sparse X.

    Notes
    -----
    ``predict`` needs the training points: ``fit`` keeps a float32 copy of X.
    With init="mod", the result depends on the order of the input rows.
    """

    def __init__(self, n_clusters=8, *, kernel="gaussian", gamma=None, coef0=1.0, degree=2,
                 algorithm="popcorn", fp16=False, zscore=False, max_iter=300, tol=1e-4,
                 check_convergence=True, device=0, init="auto", random_state=None):
        self.n_clusters = n_clusters
        self.kernel = kernel
        self.init = init
        self.random_state = random_state
        self.gamma = gamma
        self.coef0 = coef0
        self.degree = degree
        self.algorithm = algorithm
        self.fp16 = fp16
        self.zscore = zscore
        self.max_iter = max_iter
        self.tol = tol
        self.check_convergence = check_convergence
        self.device = device

    def fit(self, X, y=None, n_runs=1):
        """Cluster X (array-like, n_samples x n_features; or the kernel matrix
        for kernel="precomputed"). n_runs > 1: stacked runs from different
        initial clusters; the best (lowest score) is kept. Returns self."""
        if self.kernel not in _KERNELS:
            raise ValueError(f"kernel must be one of {_KERNELS}, not {self.kernel!r}")
        if self.algorithm not in _ALGORITHMS:
            raise ValueError(f"algorithm must be one of {_ALGORITHMS}, not {self.algorithm!r}")
        ks, is_list = _cluster_counts(self.n_clusters)
        init_labels, stacked = _stacked_setup(self.init, self.random_state, X.shape[0], ks, is_list, n_runs)
        k_arg = 0 if is_list else ks[0]
        if self.kernel == "precomputed":
            if self.algorithm != "popcorn":
                raise ValueError('kernel="precomputed" needs algorithm="popcorn"')
            if self.zscore or self.fp16:
                raise ValueError('zscore and fp16 cannot be used with kernel="precomputed"')
            common = dict(max_iter=int(self.max_iter), tol=float(self.tol),
                          check_convergence=bool(self.check_convergence), device=int(self.device),
                          init_labels=init_labels, stacked=stacked)
            if _is_sparse(X):
                indptr, indices, data = _symmetric_csr(X, "kernel")
                result = _popcorn.fit_precomputed_sparse(indptr, indices, data, k_arg, **common)
            else:
                X = np.ascontiguousarray(X, dtype=np.float32)
                result = _popcorn.fit_precomputed(X, k_arg, **common)
        elif _is_sparse(X):
            _check_sparse_points(self.algorithm, self.zscore, self.fp16)
            gamma = -1.0 if self.gamma is None else float(self.gamma)
            if gamma < 0.0 and self.gamma is not None:
                raise ValueError("gamma must be >= 0")
            indptr, indices, data, d = _sparse_points(X)
            result = _popcorn.fit_sparse(indptr, indices, data, d, k_arg, kernel=self.kernel,
                                         gamma=gamma, coef0=float(self.coef0), degree=int(self.degree),
                                         max_iter=int(self.max_iter), tol=float(self.tol),
                                         check_convergence=bool(self.check_convergence),
                                         device=int(self.device), init_labels=init_labels, stacked=stacked)
        else:
            X = np.ascontiguousarray(X, dtype=np.float32)
            gamma = -1.0 if self.gamma is None else float(self.gamma)
            if gamma < 0.0 and self.gamma is not None:
                raise ValueError("gamma must be >= 0")
            result = _popcorn.fit(X, k_arg, algorithm=self.algorithm, kernel=self.kernel,
                                  gamma=gamma, coef0=float(self.coef0), degree=int(self.degree),
                                  zscore=bool(self.zscore), fp16=bool(self.fp16),
                                  max_iter=int(self.max_iter), tol=float(self.tol),
                                  check_convergence=bool(self.check_convergence),
                                  device=int(self.device), init_labels=init_labels, stacked=stacked)

        _set_run_attributes(self, result, ks, is_list)
        self._X_fit = X if self.kernel != "precomputed" and not _is_sparse(X) else None
        self._cluster_norms = {}   # (algorithm, fp16, k) -> c~ for the labels of k
        self.init_time_ = result["init_seconds"]
        self.run_time_ = result["run_seconds"]
        return self

    def fit_predict(self, X, y=None, n_runs=1):
        """Cluster X and return labels_."""
        return self.fit(X, n_runs=n_runs).labels_

    def predict(self, X, algorithm=None, fp16=None, n_clusters=None):
        """Cluster of each row of X (array-like, n_samples x n_features):
        the nearest cluster centroid of the fit in the kernel feature space,
        argmin_c -2 (1/|c|) sum_{p in c} K(x, p) + (1/|c|^2) sum_{p,q in c} K(p, q).

        algorithm : {"popcorn", "flash"} or None
            "popcorn": cross kernel matrix K(X, X_fit) in row chunks of at most
            1 GB (FP32 cuBLAS GEMM) and cuSPARSE SpMM. "flash": FlashKKM cross
            mode, the cross kernel is never stored (TF32, or FP16 with fp16).
            None: the algorithm of fit.
        fp16 : bool or None
            "flash" only. None: the fp16 setting of fit (if the algorithm of
            fit is "flash"), else False.
        n_clusters : int or None
            Needed if n_clusters of the fit is a list: the clustering to use.

        The first call for an (algorithm, fp16) setting also computes the
        cluster norms of the fit, which costs about one iteration over the
        training points; later calls reuse them.
        """
        if not hasattr(self, "labels_"):
            raise RuntimeError("call fit before predict")
        if self.kernel == "precomputed":
            raise NotImplementedError('predict is not available for kernel="precomputed" '
                                      "(the training kernel matrix is not kept)")
        if self._X_fit is None:
            raise NotImplementedError("predict is not available after fit with sparse X")
        algorithm = self.algorithm if algorithm is None else algorithm
        if algorithm not in _ALGORITHMS:
            raise ValueError(f"algorithm must be one of {_ALGORITHMS}, not {algorithm!r}")
        if fp16 is None:
            fp16 = self.fp16 if algorithm == "flash" and self.algorithm == "flash" else False
        if fp16 and algorithm != "flash":
            raise ValueError('fp16 needs algorithm="flash"')
        X = np.ascontiguousarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self._X_fit.shape[1]:
            raise ValueError(f"X must have shape (n_samples, {self._X_fit.shape[1]})")

        kernel_args = dict(algorithm=algorithm, kernel=self.kernel,
                           gamma=-1.0 if self.gamma is None else float(self.gamma),
                           coef0=float(self.coef0), degree=int(self.degree), zscore=bool(self.zscore),
                           fp16=bool(fp16), device=int(self.device))
        if np.ndim(self.n_clusters_) == 0:
            if n_clusters is not None and int(n_clusters) != int(self.n_clusters_):
                raise ValueError(f"the fit has n_clusters={self.n_clusters_}")
            k, labels = int(self.n_clusters_), self.labels_
        else:
            if n_clusters is None:
                raise ValueError("n_clusters of the fit is a list: pass n_clusters to predict")
            matches = np.flatnonzero(self.n_clusters_ == int(n_clusters))
            if len(matches) == 0:
                raise ValueError(f"n_clusters={n_clusters} is not one of {list(self.n_clusters_)}")
            k, labels = int(n_clusters), np.ascontiguousarray(self.labels_[matches[0]])
        key = (algorithm, bool(fp16), k)
        if key not in self._cluster_norms:
            self._cluster_norms[key] = _popcorn.cluster_norms(self._X_fit, labels, k, **kernel_args)
        return _popcorn.predict(self._X_fit, labels, self._cluster_norms[key], X, **kernel_args)


class KernelKMeansNormCut:
    """Normalized cut as weighted kernel k-means, on one GPU.

    Dhillon, Guan, Kulis, "Kernel k-means, spectral clustering and normalized
    cuts", KDD 2004: minimizing the normalized cut of a symmetric affinity A
    is weighted kernel k-means with weights w = D (the degrees,
    D(a, a) = sum_b A(a, b)) and kernel K = sigma D^-1 + D^-1 A D^-1.

    K is never formed. With these weights, each iteration needs only
    F = A V^T for the 0/1 cluster indicator V:
    dist(a, c) = K(a, a) - 2 F(a, c) / (d_a s_c) + G_c / s_c^2 + sigma / s_c
    - 2 sigma [c(a) = c] / s_c, with s_c = sum_{b in c} d_b and
    G_c = sum_{b in c} F(b, c).

    Parameters
    ----------
    n_clusters : int or list of int
        A list runs once for each value, stacked (as in KernelKMeans).
    affinity : {"gaussian", "linear", "polynomial", "sigmoid", "precomputed"}
        A = kappa(X X^T) for the points X (same definitions as KernelKMeans),
        or "precomputed": fit takes A, a dense ndarray or a scipy.sparse
        matrix (n x n, symmetric). A must be nonnegative with positive degrees
        (for example, "linear" needs nonnegative features and no z-score).
    gamma, coef0, degree
        Kernel parameters (gamma=None: 1/d for gaussian, 1 otherwise).
    sigma : float
        Diagonal shift of K. sigma = 0 gives the normalized-cut assignments;
        a sigma large enough to make K positive semi-definite makes the
        objective decrease monotonically (the paper's condition).
    algorithm : {"popcorn", "flash"}
        For gaussian, polynomial, and sigmoid affinities: "popcorn" stores A
        on the GPU (4 n^2 bytes, FP32) and computes F with cuSPARSE SpMM;
        "flash" computes F with the FlashKKM kernel and never stores A (TF32,
        or FP16 with fp16=True). "linear" always uses F = X (X^T V^T),
        O(n d k) per iteration. A dense precomputed A uses SpMM, a sparse one
        cuSPARSE SpGEMM (V A) in each iteration. Sparse points X
        (scipy.sparse, "popcorn" only, no zscore or fp16): "linear" uses
        F = X (X^T V^T) with SpGEMM (V X) and SpMM, O(nnz(X) k) per
        iteration, and X X^T is not formed. Other affinities: X X^T with
        SpGEMM, then SpGEMM (V A) if kappa(0) = 0 (polynomial and sigmoid with
        coef0 = 0), else A is dense and SpMM is used.
    fp16, zscore, max_iter, tol, check_convergence, device, init, random_state
        As in KernelKMeans.

    Attributes (after fit)
    ----------------------
    labels_ : ndarray of int32
    ncut_ : float
        Normalized cut of labels_: sum_c links(c, V minus c) / deg(c).
    score_ : float
        Weighted kernel k-means objective of labels_:
        sum_a (sigma + A(a, a) / d_a) - sigma * k' - sum_c G_c / s_c
        (k': number of non-empty clusters).
    n_iter_, init_time_, run_time_
        run_time_ includes one pass for the degrees and one for the final
        objective.
    n_clusters_, run_labels_, run_scores_, run_ncuts_, run_n_iter_, best_run_
        As in KernelKMeans (stacked runs). With n_runs > 1 the run with the
        lowest score_ (weighted kernel k-means objective) is kept.

    """

    def __init__(self, n_clusters=8, *, affinity="gaussian", gamma=None, coef0=1.0, degree=2, sigma=0.0,
                 algorithm="popcorn", fp16=False, zscore=False, max_iter=300, tol=1e-4,
                 check_convergence=True, device=0, init="auto", random_state=None):
        self.n_clusters = n_clusters
        self.affinity = affinity
        self.init = init
        self.random_state = random_state
        self.gamma = gamma
        self.coef0 = coef0
        self.degree = degree
        self.sigma = sigma
        self.algorithm = algorithm
        self.fp16 = fp16
        self.zscore = zscore
        self.max_iter = max_iter
        self.tol = tol
        self.check_convergence = check_convergence
        self.device = device

    def fit(self, X, y=None, n_runs=1):
        """X: points (n_samples x n_features), or the affinity matrix for
        affinity="precomputed". n_runs > 1: stacked runs from different
        initial clusters; the best (lowest score) is kept. Returns self."""
        if self.affinity not in _KERNELS:
            raise ValueError(f"affinity must be one of {_KERNELS}, not {self.affinity!r}")
        if self.algorithm not in _ALGORITHMS:
            raise ValueError(f"algorithm must be one of {_ALGORITHMS}, not {self.algorithm!r}")
        if self.sigma < 0:
            raise ValueError("sigma must be >= 0")
        ks, is_list = _cluster_counts(self.n_clusters)
        init_labels, stacked = _stacked_setup(self.init, self.random_state, X.shape[0], ks, is_list, n_runs)
        k_arg = 0 if is_list else ks[0]
        common = dict(sigma=float(self.sigma), max_iter=int(self.max_iter), tol=float(self.tol),
                      check_convergence=bool(self.check_convergence), device=int(self.device),
                      init_labels=init_labels, stacked=stacked)

        if self.affinity == "precomputed":
            if self.algorithm != "popcorn" or self.fp16 or self.zscore:
                raise ValueError('affinity="precomputed" needs algorithm="popcorn", fp16=False, zscore=False')
            if _is_sparse(X):
                indptr, indices, data = _symmetric_csr(X, "affinity")
                result = _popcorn.fit_ncut_sparse(indptr, indices, data, k_arg, **common)
            else:
                A = np.ascontiguousarray(X, dtype=np.float32)
                if A.ndim != 2 or A.shape[0] != A.shape[1]:
                    raise ValueError("the affinity matrix must be square")
                if not np.allclose(A, A.T, rtol=1e-5, atol=1e-6 * max(float(np.abs(A).max()), 1e-30)):
                    raise ValueError("the affinity matrix must be symmetric")
                result = _popcorn.fit_ncut_dense(A, k_arg, **common)
        elif _is_sparse(X):
            _check_sparse_points(self.algorithm, self.zscore, self.fp16)
            gamma = -1.0 if self.gamma is None else float(self.gamma)
            if self.gamma is not None and gamma < 0:
                raise ValueError("gamma must be >= 0")
            indptr, indices, data, d = _sparse_points(X)
            result = _popcorn.fit_ncut_sparse_points(indptr, indices, data, d, k_arg,
                                                     affinity=self.affinity, gamma=gamma, coef0=float(self.coef0),
                                                     degree=int(self.degree), **common)
        else:
            gamma = -1.0 if self.gamma is None else float(self.gamma)
            if self.gamma is not None and gamma < 0:
                raise ValueError("gamma must be >= 0")
            X = np.ascontiguousarray(X, dtype=np.float32)
            result = _popcorn.fit_ncut(X, k_arg, algorithm=self.algorithm, affinity=self.affinity,
                                       gamma=gamma, coef0=float(self.coef0), degree=int(self.degree),
                                       zscore=bool(self.zscore), fp16=bool(self.fp16), **common)

        _set_run_attributes(self, result, ks, is_list, ncut=True)
        self.init_time_ = result["init_seconds"]
        self.run_time_ = result["run_seconds"]
        return self

    def fit_predict(self, X, y=None, n_runs=1):
        """Cluster X and return labels_."""
        return self.fit(X, n_runs=n_runs).labels_


class KMeans:
    """Standard (Lloyd) k-means on one GPU, for dense or scipy.sparse X.

    Each iteration assigns every point to the nearest centroid,
    argmin_c ||c_c||^2 - 2 (X C^T)(a, c), and sets C = V X / |c| (V: the 0/1
    cluster indicator). An empty cluster keeps its centroid. After the last
    iteration one more assignment makes labels_ and inertia_ consistent with
    cluster_centers_.

    Dense X: X C^T and V X with cuBLAS; V is sparse (cuSPARSE SpMM) or, for
    k <= 16 (k <= 32 with fp16), dense (GEMM). Sparse X: X C^T with SpMM
    (dense C; sparse C with SpGEMM only if c_format="sparse", since it was
    slower on the tested data), V X with SpMM with X^T for k <= 64 (dense V)
    or SpGEMM above.

    Parameters
    ----------
    n_clusters : int
    init : "random" or array-like of shape (n_clusters, n_features)
        "random": n_clusters distinct rows of X (random_state).
    max_iter, tol, check_convergence
        Stop when |I_prev - I| <= tol |I| for the inertia I of successive
        iterations, or after max_iter iterations.
    precision : {"tf32", "fp32", "fp16"}
        Dense X: tensor-core TF32 GEMMs (default), exact FP32, or FP16 inputs
        with FP32 accumulation (needs |x| <= 65504). Sparse X is always FP32.
    random_state : int or None
    device : int
    v_format, c_format : {"auto", "dense", "sparse"}
        Force the format of V (update) or of C (X C^T, sparse X only).

    Attributes (after fit)
    ----------------------
    labels_, cluster_centers_, inertia_, n_iter_, init_time_, run_time_,
    formats_ (the formats used for V and C).
    """

    def __init__(self, n_clusters=8, *, init="random", max_iter=300, tol=1e-4, check_convergence=True,
                 precision="tf32", random_state=None, device=0, v_format="auto", c_format="auto"):
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.check_convergence = check_convergence
        self.precision = precision
        self.random_state = random_state
        self.device = device
        self.v_format = v_format
        self.c_format = c_format

    def _initial_centers(self, X, n, d):
        k = int(self.n_clusters)
        if isinstance(self.init, str):
            if self.init != "random":
                raise ValueError(f'init must be "random" or an array of centers, not {self.init!r}')
            if k > n:
                raise ValueError("n_clusters must be at most n_samples")
            rows = np.sort(np.random.default_rng(self.random_state).choice(n, size=k, replace=False))
            C = X[rows].toarray() if _is_sparse(X) else X[rows]
        else:
            C = np.asarray(self.init)
            if C.ndim != 2 or C.shape != (k, d):
                raise ValueError(f"init must have shape ({k}, {d})")
        return np.ascontiguousarray(C, dtype=np.float32)

    def fit(self, X, y=None):
        """Cluster X (array-like or scipy.sparse, n_samples x n_features). Returns self."""
        if self.precision not in ("tf32", "fp32", "fp16"):
            raise ValueError(f'precision must be "tf32", "fp32" or "fp16", not {self.precision!r}')
        common = dict(max_iter=int(self.max_iter), tol=float(self.tol), check_convergence=bool(self.check_convergence),
                      device=int(self.device), precision=self.precision, v_format=self.v_format,
                      c_format=self.c_format)
        if _is_sparse(X):
            if self.precision == "fp16":
                raise ValueError('precision="fp16" needs dense X')
            indptr, indices, data, d = _sparse_points(X)
            C0 = self._initial_centers(X.tocsr(), X.shape[0], d)
            result = _popcorn.fit_kmeans_sparse(indptr, indices, data, d, C0, **common)
        else:
            X = np.ascontiguousarray(X, dtype=np.float32)
            if X.ndim != 2:
                raise ValueError("X must be a 2-D array (n_samples, n_features)")
            C0 = self._initial_centers(X, X.shape[0], X.shape[1])
            result = _popcorn.fit_kmeans(X, C0, **common)
        self.labels_ = result["labels"]
        self.cluster_centers_ = result["centers"]
        self.inertia_ = result["inertia"]
        self.n_iter_ = result["n_iter"]
        self.init_time_ = result["init_seconds"]
        self.run_time_ = result["run_seconds"]
        self.formats_ = dict(v="dense" if result["dense_v"] else "sparse",
                             c=("sparse" if result["sparse_c"] else "dense") if _is_sparse(X) else "dense")
        return self

    def fit_predict(self, X, y=None):
        """Cluster X and return labels_."""
        return self.fit(X).labels_

