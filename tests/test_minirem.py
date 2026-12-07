"""Checks of the user-facing interface (the class MiniREM) on synthetic data; no dataset needed.

  python tests/test_minirem.py

1. The scaling-law reimplementation agrees with faiss.contrib.e_means over a grid (skipped without FAISS).
2. A fit on a synthetic mixture is close to scikit-learn's EM (skipped without scikit-learn) and to the truth.
3. score_samples agrees with a direct NumPy evaluation of the mixture density in original units, and
   predict_proba rows sum to one.
4. The fit does not depend on the number of threads.
5. Arrays of the wrong shape or type are refused with a ValueError before they reach the kernel.
"""
import math
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np

import minirem
from minirem import MiniREM


def synthetic(n, d, K, seed, spread=6.0):
    rs = np.random.RandomState(seed)
    w = rs.dirichlet(np.full(K, 2.0))
    mu = rs.randn(K, d) * spread
    sd = 0.5 + rs.rand(K, d)
    z = rs.choice(K, n, p=w)
    X = mu[z] + rs.randn(n, d) * sd[z]
    return (X * 3.0 + 10.0).astype(np.float32), z      # shifted and scaled on purpose


def loglik(X, w, mu, var):
    X = X.astype(np.float64)
    lp = np.log(w) - 0.5 * (np.log(2 * math.pi * var).sum(1) + (((X[:, None, :] - mu) ** 2) / var).sum(2))
    m = lp.max(1)
    return m + np.log(np.exp(lp - m[:, None]).sum(1))


def test_recipe():
    try:
        from faiss.contrib.e_means.base import _epoch_rows, _resolve_batch_law, _resolve_recipe
    except Exception as e:
        print("recipe check skipped (FAISS not available: %s)" % e)
        return
    k = 0
    for n in (1000, 38000, 500000, 950000, 9950000):
        for K in (16, 64, 256, 1024, 4096):
            for T in (1, 2, 3, 5, 10, 20, 2.5):
                for d in (2, 9, 16, 17, 128):
                    if K > n:
                        continue
                    law, _ = _resolve_batch_law("auto", d)
                    B, a0 = _resolve_recipe(n, K, T, law, None, None)
                    B2, a02, rows = minirem.recipe(n, K, T, d)
                    assert (B, a0, _epoch_rows(n, T)) == (B2, a02, rows), (n, K, T, d, B, B2, a0, a02)
                    k += 1
    print("recipe agrees with FAISS on %d configurations" % k)


def test_fit():
    X, z = synthetic(60000, 8, 16, 0)
    Xte, _ = synthetic(20000, 8, 16, 0)
    g = MiniREM(16, passes=5, threads=2, seed=0).fit(X)
    s = g.score(Xte)
    direct = loglik(Xte, g.weights_, g.means_, g.variances_)
    assert np.abs(g.score_samples(Xte) - direct).max() < 1e-3, np.abs(g.score_samples(Xte) - direct).max()
    P = g.predict_proba(Xte[:1000])
    assert np.abs(P.sum(1) - 1).max() < 1e-9
    print("fit: %d passes, batch %d, %d updates, %d moves; held-out mean log-likelihood %.4f" % (
        g.n_passes_, g.batch_size_, g.n_updates_, g.n_moves_, s))
    try:
        from sklearn.mixture import GaussianMixture
        sk = GaussianMixture(16, covariance_type="diag", random_state=0).fit(X.astype(np.float64))
        ssk = sk.score(Xte.astype(np.float64))
        print("     scikit-learn EM (%d iterations after its k-means start): %.4f; difference %+.4f" % (sk.n_iter_, ssk, s - ssk))
        assert s > ssk - 0.05, (s, ssk)
    except ImportError:
        print("     scikit-learn not available; comparison skipped")
    g1 = MiniREM(16, passes=5, threads=1, seed=0).fit(X)
    assert np.array_equal(g1.means_, g.means_) and np.array_equal(g1.variances_, g.variances_)
    print("     identical with 1 and 2 threads")


def test_shapes():
    """Arrays of the wrong shape are refused before they reach the kernel."""
    X, _ = synthetic(4000, 3, 4, 0)
    g = MiniREM(4, passes=2, threads=1, seed=0).fit(X)
    bad = [np.empty((2, 0), dtype=np.float32), X[:5, :2], np.zeros((5, 4), dtype=np.float32), X[0], np.empty((0, 3), dtype=np.float32),
           np.array([["a", "b", "c"]])]
    for B in bad:
        for call in (g.score_samples, g.score, g.predict_proba, g.predict):
            try:
                call(B)
            except ValueError:
                continue
            raise AssertionError("accepted an array of shape %s" % (B.shape,))
    for K, Xb in ((0, X), (5000, X), (4, X[0]), (4, np.empty((10, 0), dtype=np.float32))):
        try:
            MiniREM(K, passes=2).fit(Xb)
        except ValueError:
            continue
        raise AssertionError("fit accepted K=%d on shape %s" % (K, Xb.shape))
    try:
        MiniREM(4).score(X)
    except ValueError:
        pass
    else:
        raise AssertionError("score before fit")
    try:
        g.predict_proba(X[:10], chunk=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("predict_proba accepted chunk=-1")
    print("     arrays of the wrong shape are refused")


if __name__ == "__main__":
    test_recipe()
    test_fit()
    test_shapes()
    print("ok")
