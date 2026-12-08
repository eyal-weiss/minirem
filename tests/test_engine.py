"""Correctness checks on small problems cut from SIFT1M (see sift() for where the data is looked up).

1. exact_em against sklearn.mixture.GaussianMixture (diag) from identical initial parameters.
2. stream_em(hard=True) against faiss.contrib.e_means.NumpyEmeans (the method must reduce to e-means
   with hard assignments and equal spherical covariances).
3. Thread-count invariance of the E-step.
"""
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research"))
import numpy as np

import gmm

def sift(n, start=0):
    """First rows of SIFT1M as float64: $GMM_DATA/sift1m/train.npy (docs/DATA.md), or the raw BIGANN base file
    named by $GMM_TEST_SIFT_U8BIN (8-byte header, uint8 rows of 128)."""
    root = os.environ.get("GMM_DATA", "")
    npy = os.path.join(root, "sift1m", "train.npy")
    raw = os.environ.get("GMM_TEST_SIFT_U8BIN", "")
    if root and os.path.exists(npy):
        return np.asarray(np.load(npy, mmap_mode="r")[start:start + n], dtype=np.float64)
    if raw and os.path.exists(raw):
        mm = np.memmap(raw, dtype=np.uint8, mode="r", offset=8, shape=(1_010_000, 128))
        return np.asarray(mm[start:start + n], dtype=np.float64)
    raise SystemExit("This test needs SIFT1M: set GMM_DATA (with sift1m/train.npy) or GMM_TEST_SIFT_U8BIN. "
                     "tests/test_minirem.py runs without any dataset.")


def prep(x):
    mu = x.mean(0)
    s = np.sqrt(x.var(0).mean())
    return ((x - mu) / s).astype(np.float32)


def test_sklearn():
    from sklearn.mixture import GaussianMixture
    rs = np.random.RandomState(0)
    for (n, d, K, tol) in [(20000, 128, 16, 1e-3), (30000, 128, 64, 1e-5), (20000, 12, 8, 1e-6)]:
        X = prep(sift(n)[:, :d])
        reg = 1e-6
        rows = np.sort(rs.permutation(n)[:K])
        eng = gmm.Engine(threads=3)
        p0 = gmm.init_from_rows(X, rows, X.astype(np.float64).var(0), reg)
        # start both from one Lloyd-derived state so that the problem is not degenerate
        p0, _ = gmm.lloyd(eng, X, p0, 3, reg)
        lls = []
        p, it, conv = gmm.exact_em(eng, X, p0, reg, 100, tol, on_iter=lambda i, ll, pp, st: lls.append(ll))
        sk = GaussianMixture(K, covariance_type="diag", tol=tol, max_iter=100, reg_covar=reg,
                             weights_init=p0.w, means_init=p0.mu, precisions_init=1.0 / p0.var)
        sk.fit(X.astype(np.float64))
        ev, _ = gmm.evaluate(eng, X, p)
        print("n=%d d=%d K=%d tol=%g | iters ours %d sklearn %d | lower bound ours %.12f sklearn %.12f | "
              "score ours %.12f sklearn %.12f" % (n, d, K, tol, it, sk.n_iter_, lls[-1], sk.lower_bound_,
                                                  ev["ll"], sk.score(X.astype(np.float64))))
        print("   max abs diff: weights %.2e means %.2e variances %.2e (rel %.2e)" % (
            np.abs(p.w - sk.weights_).max(), np.abs(p.mu - sk.means_).max(),
            np.abs(p.var - sk.covariances_).max(), (np.abs(p.var - sk.covariances_) / sk.covariances_).max()))
        assert it == sk.n_iter_
        assert abs(lls[-1] - sk.lower_bound_) < 1e-7
        assert np.abs(p.mu - sk.means_).max() < 1e-5
        assert (np.abs(p.var - sk.covariances_) / sk.covariances_).max() < 1e-4
        # five iterations only: rounding has had no time to be amplified, so agreement must be tight
        l5 = []
        p5, it5, _ = gmm.exact_em(eng, X, p0, reg, 5, 0.0, on_iter=lambda i, ll, pp, st: l5.append(ll))
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sk5 = GaussianMixture(K, covariance_type="diag", tol=0.0, max_iter=5, reg_covar=reg,
                                  weights_init=p0.w, means_init=p0.mu, precisions_init=1.0 / p0.var)
            sk5.fit(X.astype(np.float64))
        print("   5 iterations: |lower bound diff| %.2e, max rel variance diff %.2e" % (
            abs(l5[-1] - sk5.lower_bound_), (np.abs(p5.var - sk5.covariances_) / sk5.covariances_).max()))
        assert abs(l5[-1] - sk5.lower_bound_) < 1e-10
        assert (np.abs(p5.var - sk5.covariances_) / sk5.covariances_).max() < 1e-9


def _emeans_pair(X, rows, K, T, tau, seed, split_eps=None):
    """Run the library and stream_em(hard=True) from the same start; return both results."""
    from faiss.contrib.e_means import NumpyEmeans
    from faiss.contrib.e_means import e_means as lib
    from faiss.contrib.e_means.base import _epoch_rows, _resolve_recipe, _scheduled_alpha
    n = len(X)
    old = lib._SPLIT_EPSILON
    if split_eps is not None:
        lib._SPLIT_EPSILON = split_eps
    try:
        em = NumpyEmeans(128, K, nepochs=T, seed=seed, unused_threshold=tau)
        cent, _ = em.train(X, init_centroids=X[rows])
    finally:
        lib._SPLIT_EPSILON = old
    B, a0 = _resolve_recipe(n, K, T, "throughput", None, None)
    er = _epoch_rows(n, T)
    total = sum((r + B - 1) // B for r in er)
    assert B == em.recipe["batch_size"] and abs(a0 - em.recipe["alpha0"]) < 1e-12
    eng = gmm.Engine(threads=2)
    p0 = gmm.init_from_rows(X, rows, np.ones(128), 1e-6)
    pf, pe, info = gmm.stream_em(eng, X, p0, 1e-6, epoch_rows=er, batch=B,
                                 alpha_fn=lambda t: _scheduled_alpha(a0, t, total), tau=tau,
                                 seed=seed, hard=True, use_faiss=True, late="keep",      # the library keeps the closing sums of a revived center
                                 split_eps=1e-4 if split_eps is None else split_eps)
    assert info["steps"] == em.recipe["total_steps"]
    return em, cent, pf, info, B, a0


def _mse(X, c):
    import faiss
    D, _ = faiss.knn(X, np.ascontiguousarray(c, dtype=np.float32), 1)
    return float(D.mean(dtype=np.float64))


def test_emeans_reduction():
    """With hard assignments the method arm must be e-means.

    (a) few or no revivals: centroids agree to float32 rounding;
    (b) hundreds of revivals with the split perturbation widened to 0.05 in both codes, so that
        the twin centroids are not separated at rounding level: centroids agree to rounding, which
        checks donor choice, mass halving and the random stream;
    (c) the library's own perturbation (1e-4): twins are separated at float32 rounding level, the
        runs drift apart after the first revival, and only statistical agreement can hold.
    """
    import faiss
    faiss.omp_set_num_threads(2)
    for (n, K, T, tau, eps) in [(100_000, 256, 2, 0.1, None), (100_000, 256, 3, 0.0, None),
                                (200_000, 2048, 2, 0.1, 0.05)]:
        X = prep(sift(n))
        rows = np.sort(np.random.RandomState(5).permutation(n)[:K])
        em, cent, pf, info, B, a0 = _emeans_pair(X, rows, K, T, tau, 7, eps)
        diff = np.abs(pf.mu - cent).max()
        m1, m2 = _mse(X, cent), _mse(X, pf.mu)
        print("n=%d K=%d T=%d tau=%g split_eps=%s | B=%d a0=%.4f steps=%d | splits lib %d ours %d | "
              "max|dc| %.2e | train MSE lib %.8f ours %.8f" % (
                  n, K, T, tau, eps, B, a0, info["steps"], em.n_splits, info["n_splits"], diff, m1, m2))
        assert em.n_splits == info["n_splits"]
        assert diff < 1e-4 and abs(m1 - m2) / m1 < 1e-6
    n, K, T = 200_000, 2048, 2
    X = prep(sift(n))
    rel = []
    for seed in range(6):
        rows = np.sort(np.random.RandomState(100 + seed).permutation(n)[:K])
        em, cent, pf, info, B, a0 = _emeans_pair(X, rows, K, T, 0.1, seed)
        m1, m2 = _mse(X, cent), _mse(X, pf.mu)
        rel.append((m2 - m1) / m1)
        print("   default split_eps, seed %d: splits lib %d ours %d, train MSE lib %.6f ours %.6f (rel %+.2e)"
              % (seed, em.n_splits, info["n_splits"], m1, m2, rel[-1]))
    rel = np.array(rel)
    print("   mean relative MSE difference %+.2e +- %.2e (s.e., 6 seeds)" % (rel.mean(), rel.std(ddof=1) / np.sqrt(len(rel))))
    assert abs(rel.mean()) < 3 * rel.std(ddof=1) / np.sqrt(len(rel)) + 1e-4


def test_threads():
    X = prep(sift(30000))
    p0 = gmm.init_from_rows(X, np.arange(0, 30000, 300), X.astype(np.float64).var(0), 1e-6)
    out = []
    for t in (1, 3):
        eng = gmm.Engine(threads=t)
        st = eng.estep(X, p0)
        out.append((st.ll, st.n.copy(), st.s.copy(), st.q.copy()))
    assert out[0][0] == out[1][0] and all(np.array_equal(a, b) for a, b in zip(out[0][1:], out[1][1:]))
    print("thread invariance: identical for 1 and 3 threads")


if __name__ == "__main__":
    test_threads()
    test_sklearn()
    test_emeans_reduction()
    print("ALL OK")
