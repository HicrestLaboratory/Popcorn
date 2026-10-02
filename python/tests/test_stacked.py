"""Stacked runs: fit(X, n_runs=s) and n_clusters=[k1, k2, ...] against the
float64 references, for every fit path. The library renumbers the clusters of
the runs (matching to a reference run), so the labels are compared after the
best one-to-one renumbering."""

import numpy as np
import pytest

sp = pytest.importorskip("scipy.sparse")
from scipy.optimize import linear_sum_assignment

import popcorn
from conftest import (POPCORN_DENSE_MAX_FRAC, kernel_matrix, n_differ, ncut_objective, ncut_value, ref_kkm,
                      ref_ncut)

N = 1797
MAX_DIFFER = int(POPCORN_DENSE_MAX_FRAC * N)


def n_differ_matched(a, b):
    """Labels that differ after the best one-to-one renumbering of a"""
    a = np.asarray(a)
    b = np.asarray(b)
    k = max(a.max(), b.max()) + 1
    O = np.zeros((k, k), dtype=np.int64)
    np.add.at(O, (a, b), 1)
    r, c = linear_sum_assignment(-O)
    return int(len(a) - O[r, c].sum())


def starts(ks, seed=3):
    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(0, k, size=N) for k in ks]).astype(np.int32)


def seed_points(ks, random_state):
    """The seed points of init="seeds" (same draws as popcorn._stacked_setup)"""
    rng = np.random.default_rng(random_state)
    return [rng.choice(N, size=k, replace=False) for k in ks]


def nearest_seed_kkm(K, seeds):
    """Each point to the nearest seed: argmin_j K(s_j, s_j) - 2 K(a, s_j)"""
    return np.argmin(np.diag(K)[seeds][None, :] - 2.0 * K[:, seeds], axis=1)


def nearest_seed_ncut(A, seeds, sigma):
    """Weighted distance to the one-point cluster {s}: -2 A(a, s) / (d_a d_s)
    + A(s, s) / d_s^2 + sigma / d_s - 2 sigma [a = s] / d_s"""
    deg = A.sum(1)
    ds = deg[seeds]
    D = -2.0 * A[:, seeds] / (deg[:, None] * ds[None, :]) + np.diag(A)[seeds] / ds ** 2 + sigma / ds
    D[seeds, np.arange(len(seeds))] -= 2.0 * sigma / ds
    return np.argmin(D, axis=1)


def kkm(X, k, iters, init, n_runs=1, **kw):
    return popcorn.KernelKMeans(k, max_iter=iters, check_convergence=False, init=init, **kw).fit(X, n_runs=n_runs)


@pytest.mark.parametrize("algorithm,max_frac", [("popcorn", POPCORN_DENSE_MAX_FRAC), ("flash", 0.03)])
def test_n_runs_dense_points(digits, digits_z, algorithm, max_frac):
    """Starts from the nearest of k random points: with random labels every
    centroid starts near the mean, and TF32 rounding then changes many labels
    (also in single FlashKKM runs)"""
    K = kernel_matrix(digits_z, digits_z, "gaussian")
    init = np.stack([nearest_seed_kkm(K, s) for s in seed_points([10] * 3, 11)]).astype(np.int32)
    est = kkm(digits, 10, 5, init, n_runs=3, kernel="gaussian", zscore=True, algorithm=algorithm)
    assert est.run_labels_.shape == (3, N)
    for t in range(3):
        ref, score = ref_kkm(K, 10, 5, init=init[t])
        assert n_differ_matched(est.run_labels_[t], ref) <= max_frac * N
        assert est.run_scores_[t] == pytest.approx(score, rel=1e-3 if algorithm == "popcorn" else 1e-2)
        assert est.run_n_iter_[t] == 5
    b = int(np.argmin(est.run_scores_))
    assert est.best_run_ == b
    assert np.array_equal(est.labels_, est.run_labels_[b])
    assert est.score_ == est.run_scores_[b]
    assert est.n_clusters_ == 10


# Seed tests use the polynomial kernel: with the gaussian kernel, a point far
# from all seeds has exp(-gamma ||a - s||^2) = 0 in FP32 for every seed (but
# not in float64), so it goes to cluster 0, and the runs then differ.
POLY = dict(kernel="polynomial", gamma=0.1, coef0=1.0, degree=2)


@pytest.mark.parametrize("algorithm,max_frac", [("popcorn", POPCORN_DENSE_MAX_FRAC), ("flash", 0.03)])
def test_seeds(digits, digits_z, algorithm, max_frac):
    K = kernel_matrix(digits_z, digits_z, "polynomial", gamma=0.1, coef0=1.0, degree=2)
    est = kkm(digits, 10, 5, "seeds", n_runs=4, zscore=True, algorithm=algorithm, random_state=7, **POLY)
    for t, seeds in enumerate(seed_points([10] * 4, 7)):
        ref, _ = ref_kkm(K, 10, 5, init=nearest_seed_kkm(K, seeds))
        assert n_differ_matched(est.run_labels_[t], ref) <= max_frac * N


@pytest.mark.parametrize("algorithm,max_frac", [("popcorn", POPCORN_DENSE_MAX_FRAC), ("flash", 0.03)])
def test_k_list(digits, digits_z, algorithm, max_frac):
    K = kernel_matrix(digits_z, digits_z, "polynomial", gamma=0.1, coef0=1.0, degree=2)
    ks = [5, 10, 20]
    est = kkm(digits, ks, 5, "seeds", zscore=True, algorithm=algorithm, random_state=1, **POLY)
    assert est.labels_.shape == (3, N)
    assert list(est.n_clusters_) == ks
    for t, seeds in enumerate(seed_points(ks, 1)):
        ref, score = ref_kkm(K, ks[t], 5, init=nearest_seed_kkm(K, seeds))
        assert n_differ_matched(est.labels_[t], ref) <= max_frac * N
        assert est.score_[t] == pytest.approx(score, rel=1e-3 if algorithm == "popcorn" else 1e-2)
        assert est.labels_[t].max() < ks[t]
    # predict needs the k of the clustering
    with pytest.raises(ValueError):
        est.predict(digits[:10])
    assert est.predict(digits[:10], n_clusters=20).max() < 20


def test_linear_and_precomputed(digits, digits_z, knn_graph):
    init = starts([10] * 2)
    X64 = digits.astype(np.float64)
    K = X64 @ X64.T
    est = kkm(digits, 10, 5, init, n_runs=2, kernel="linear")
    est_sparse_points = kkm(sp.csr_matrix(digits), 10, 5, init, n_runs=2, kernel="linear")
    Kg = kernel_matrix(digits_z, digits_z, "gaussian")
    est_pre = kkm(Kg.astype(np.float32), 10, 5, init, n_runs=2, kernel="precomputed")
    est_pre_sparse = kkm(knn_graph, 10, 5, init, n_runs=2, kernel="precomputed")
    Kknn = knn_graph.toarray().astype(np.float64)
    for t in range(2):
        ref, _ = ref_kkm(K, 10, 5, init=init[t])
        assert n_differ_matched(est.run_labels_[t], ref) <= MAX_DIFFER
        assert n_differ_matched(est_sparse_points.run_labels_[t], ref) == 0
        ref, _ = ref_kkm(Kg, 10, 5, init=init[t])
        assert n_differ_matched(est_pre.run_labels_[t], ref) <= MAX_DIFFER
        ref, score = ref_kkm(Kknn, 10, 5, init=init[t])
        assert n_differ_matched(est_pre_sparse.run_labels_[t], ref) == 0
        assert est_pre_sparse.run_scores_[t] == pytest.approx(score, rel=1e-4)


def test_convergence_matches_single_runs(knn_graph_self):
    """Each stacked run stops when it converges, after as many iterations as the single run
    (sparse precomputed kernel: the single run uses the same products)"""
    init = starts([10] * 3, seed=5)
    stacked = popcorn.KernelKMeans(10, kernel="precomputed", init=init, tol=1e-4).fit(knn_graph_self, n_runs=3)
    for t in range(3):
        single = popcorn.KernelKMeans(10, kernel="precomputed", init=init[t], tol=1e-4).fit(knn_graph_self)
        assert stacked.run_n_iter_[t] == single.n_iter_
        assert n_differ_matched(stacked.run_labels_[t], single.labels_) == 0
        assert stacked.run_scores_[t] == pytest.approx(single.score_, rel=1e-5)
    assert len(set(stacked.run_n_iter_)) > 1, "the test needs runs that stop at different iterations"


def ncut_fit(X, k, iters, init, n_runs=1, **kw):
    return popcorn.KernelKMeansNormCut(k, max_iter=iters, check_convergence=False, init=init,
                                       **kw).fit(X, n_runs=n_runs)


@pytest.mark.parametrize("algorithm,max_frac", [("popcorn", 0.0), ("flash", 0.03)])
def test_ncut_points(digits, digits_z, algorithm, max_frac):
    A = kernel_matrix(digits_z, digits_z, "gaussian")
    init = starts([10] * 3)
    est = ncut_fit(digits, 10, 5, init, n_runs=3, affinity="gaussian", zscore=True, algorithm=algorithm)
    for t in range(3):
        ref = ref_ncut(A, 10, 0.0, 5, init=init[t])
        assert n_differ_matched(est.run_labels_[t], ref) <= max_frac * N
        lab = np.asarray(est.run_labels_[t])
        assert est.run_ncuts_[t] == pytest.approx(ncut_value(A, lab), rel=1e-3)
        assert est.run_scores_[t] == pytest.approx(ncut_objective(A, lab, 0.0), rel=1e-3)
    assert est.best_run_ == int(np.argmin(est.run_scores_))
    assert est.ncut_ == est.run_ncuts_[est.best_run_]


def test_ncut_other_paths(digits, knn_graph):
    init = starts([10] * 2)
    X64 = digits.astype(np.float64)
    A = X64 @ X64.T
    Aknn = knn_graph.toarray().astype(np.float64)
    for sigma in (0.0, 0.5):
        est_lin = ncut_fit(digits, 10, 5, init, n_runs=2, affinity="linear", sigma=sigma)
        est_sparse_points = ncut_fit(sp.csr_matrix(digits), 10, 5, init, n_runs=2, affinity="linear", sigma=sigma)
        est_dense = ncut_fit(A.astype(np.float32), 10, 5, init, n_runs=2, affinity="precomputed", sigma=sigma)
        est_sparse = ncut_fit(knn_graph, 10, 5, init, n_runs=2, affinity="precomputed", sigma=sigma)
        for t in range(2):
            ref = ref_ncut(A, 10, sigma, 5, init=init[t])
            assert n_differ_matched(est_lin.run_labels_[t], ref) == 0
            assert n_differ_matched(est_sparse_points.run_labels_[t], ref) == 0
            assert n_differ_matched(est_dense.run_labels_[t], ref) == 0
            ref = ref_ncut(Aknn, 10, sigma, 5, init=init[t])
            assert n_differ_matched(est_sparse.run_labels_[t], ref) == 0
            lab = np.asarray(est_sparse.run_labels_[t])
            assert est_sparse.run_scores_[t] == pytest.approx(ncut_objective(Aknn, lab, sigma), rel=1e-4)


def test_ncut_seeds_and_k_list(knn_graph):
    Aknn = knn_graph.toarray().astype(np.float64)
    ks = [4, 10, 16]
    for sigma in (0.0, 0.5):
        est = ncut_fit(knn_graph, ks, 5, "seeds", affinity="precomputed", sigma=sigma, random_state=2)
        for t, seeds in enumerate(seed_points(ks, 2)):
            ref = ref_ncut(Aknn, ks[t], sigma, 5, init=nearest_seed_ncut(Aknn, seeds, sigma))
            assert n_differ_matched(est.labels_[t], ref) == 0
            assert est.ncut_[t] == pytest.approx(ncut_value(Aknn, np.asarray(est.labels_[t])), rel=1e-4)


def test_single_run_unchanged(digits):
    """n_runs = 1 with an int n_clusters keeps the single-run attributes"""
    est = popcorn.KernelKMeans(10, max_iter=3, check_convergence=False).fit(digits)
    assert not hasattr(est, "run_labels_")
    assert est.n_clusters_ == 10
    ref = popcorn.KernelKMeans(10, max_iter=3, check_convergence=False, init="mod").fit(digits)
    assert np.array_equal(est.labels_, ref.labels_)


def test_errors(digits):
    with pytest.raises(ValueError, match="n_runs must be 1"):
        popcorn.KernelKMeans([5, 10]).fit(digits, n_runs=2)
    with pytest.raises(ValueError, match="same start"):
        popcorn.KernelKMeans(10, init="mod").fit(digits, n_runs=2)
    with pytest.raises(ValueError, match="shape"):
        popcorn.KernelKMeans(10, init=starts([10])[0]).fit(digits, n_runs=2)
    with pytest.raises(ValueError):
        popcorn.KernelKMeans(10).fit(digits, n_runs=0)


@pytest.mark.parametrize("fp16", [False, True], ids=["tf32", "fp16"])
def test_flash_shared_equals_separate(digits, digits_z, monkeypatch, fp16):
    """FlashKKM: one shared pass for all runs (each K tile used for all of them)
    gives the same sums as one pass per run"""
    K = kernel_matrix(digits_z, digits_z, "gaussian")
    init = np.stack([nearest_seed_kkm(K, s) for s in seed_points([10, 10, 10], 4)]).astype(np.int32)
    out = {}
    for mode in ("shared", "separate"):
        monkeypatch.setenv("POPCORN_FLASH_STACKED", mode)
        out[mode] = kkm(digits, 10, 3, init, n_runs=3, kernel="gaussian", zscore=True, algorithm="flash", fp16=fp16)
    for t in range(3):
        assert n_differ_matched(out["shared"].run_labels_[t], out["separate"].run_labels_[t]) <= 2
        assert out["shared"].run_scores_[t] == pytest.approx(out["separate"].run_scores_[t], rel=1e-5)


def test_popcorn_fp16_stacked(digits, digits_z):
    """Stacked Popcorn runs with fp16 (Gram matrix with FP16 inputs) against the
    reference with the FP16-rounded points"""
    Xh = digits_z.astype(np.float16).astype(np.float64)
    K = kernel_matrix(Xh, Xh, "gaussian")
    init = np.stack([nearest_seed_kkm(K, s) for s in seed_points([10] * 3, 5)]).astype(np.int32)
    est = kkm(digits, 10, 5, init, n_runs=3, kernel="gaussian", zscore=True, fp16=True)
    for t in range(3):
        ref, score = ref_kkm(K, 10, 5, init=init[t])
        assert n_differ_matched(est.run_labels_[t], ref) <= MAX_DIFFER
        assert est.run_scores_[t] == pytest.approx(score, rel=1e-3)


def test_tree_encoding_matches_plain(digits, digits_z, knn_graph):
    """stacked_encoding="tree" (rows of V as differences to parent rows) gives the
    same runs as the plain stacked V, for each input that uses V (not FlashKKM)"""
    from popcorn import _popcorn
    K = kernel_matrix(digits_z, digits_z, "gaussian")
    init = np.stack([nearest_seed_kkm(K, s) for s in seed_points([10] * 4, 9)]).astype(np.int32)
    base = dict(max_iter=8, tol=1e-4, check_convergence=False, device=0, init_labels=init)
    X64 = digits.astype(np.float64)
    cases = [
        ("dense points", lambda st: _popcorn.fit(digits, 10, algorithm="popcorn", kernel="gaussian", gamma=-1.0,
                                                  coef0=1.0, degree=2, zscore=True, fp16=False, stacked=st, **base)),
        ("precomputed", lambda st: _popcorn.fit_precomputed(K.astype(np.float32), 10, stacked=st, **base)),
        ("sparse kernel", lambda st: _popcorn.fit_precomputed_sparse(
            knn_graph.indptr.astype(np.int64), knn_graph.indices, knn_graph.data, 10, stacked=st, **base)),
        ("ncut linear", lambda st: _popcorn.fit_ncut(digits, 10, algorithm="popcorn", affinity="linear", gamma=-1.0,
                                                     coef0=1.0, degree=2, sigma=0.0, zscore=False, fp16=False,
                                                     stacked=st, **base)),
    ]
    for name, f in cases:
        plain = f(dict(n_runs=4))
        tree = f(dict(n_runs=4, encoding="tree"))
        for t in range(4):
            assert n_differ_matched(tree["run_labels"][t], plain["run_labels"][t]) <= 2, name
            assert tree["run_score"][t] == pytest.approx(plain["run_score"][t], rel=1e-5), name
