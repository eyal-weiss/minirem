"""miniREM (mini-batch revival EM) for diagonal Gaussian mixtures: the user-facing interface.

    from minirem import MiniREM
    g = MiniREM(n_components=1024, passes=5).fit(X)      # X: (n, d) array
    g.score(X_test)                                         # mean log-likelihood per row
    g.weights_, g.means_, g.variances_

The only tuning input is the number of passes. The batch size and the step come from the e-means scaling laws
(Bessa et al. 2026, arXiv:2611.09501; constants as shipped in FAISS 1.16.0, faiss/contrib/e_means/base.py, MIT
license), reimplemented here so that FAISS is not required; tests/test_minirem.py checks them against FAISS when
it is installed. The experiments of the paper go through research/run.py (arm "eem"), which calls the same stream_em with
the same arguments.
"""
import math

import numpy as np

from . import gmm

_BATCH_LAW = (0.035134, 0.134749, 0.876473, 0.813344)      # C_B, exponents of K, n, T (throughput law)
_ALPHA_LAW = (0.8244, -0.4617, 0.9003, -0.4498, -0.1057)   # C_alpha, exponents of K, B, n, T
_QUALITY_MAX_D = 16                                        # at or below this dimension the batch is 8 times smaller
_ALPHA_MIN_FACTOR = 0.1                                    # the cosine ends at this fraction of the peak step


def _pow2(value):
    if value <= 1:
        return 1
    low = 2 ** int(math.floor(math.log2(value)))
    high = 2 * low
    return low if value / low < high / value else high


def recipe(n, K, passes, d):
    """Batch size, peak step and rows visited in each pass, from (n, K, passes, d) alone."""
    c, bk, bn, bt = _BATCH_LAW
    quality = d <= _QUALITY_MAX_D
    raw = (0.00439175 if quality else c) * K ** bk * n ** bn * passes ** bt
    B = _pow2(raw)
    B = min(B, n // 2) if quality else min(B, _pow2(n / 2))
    B = max(1, min(B, n))
    ca, ak, ab, an, at = _ALPHA_LAW
    alpha0 = min(max(ca * K ** ak * B ** ab * n ** an * passes ** at, 1e-4), 1.0)
    whole = math.floor(passes)
    rem = int(round((passes - whole) * n))
    rows = [rem] if whole == 0 else [n] * (whole - 1) + ([rem] if rem else []) + [n]
    return B, float(alpha0), rows


def cosine_step(alpha0, step, total):
    frac = min(step, total) / max(1, total)
    return alpha0 * (_ALPHA_MIN_FACTOR + (1.0 - _ALPHA_MIN_FACTOR) * 0.5 * (1.0 + math.cos(math.pi * frac)))


class MiniREM:
    """Diagonal Gaussian mixture fitted in a fixed number of passes over the data.

    n_components   number of components K
    passes         number of passes over the data (the only tuning input; 2 to 10 is the useful range)
    reg_covar      variance floor, added to every variance, on data scaled to unit average variance
    revival        "netgain" (default): a component is freed and reused to split another when the estimated
                   likelihood gain of the split exceeds the estimated cost of the removal; "mass": e-means' size
                   rule; None: no revival
    threads        threads of the E-step (results do not depend on it)
    seed           fixes the initial rows and the order of the data

    The data are centered and divided by one global scalar internally (so that reg_covar means the same on any
    dataset); parameters and log-likelihoods are reported in the original units.
    """

    def __init__(self, n_components, passes=5, reg_covar=1e-6, revival="netgain", threads=8, seed=0):
        self.n_components = int(n_components)
        self.passes = passes
        self.reg_covar = float(reg_covar)
        self.revival = revival
        self.threads = int(threads)
        self.seed = int(seed)

    @staticmethod
    def _check(X, d=None):
        """The one place where arrays are validated before they reach the kernel: shape, type and column count."""
        if not hasattr(X, "shape") or not hasattr(X, "dtype"):
            X = np.asarray(X)
        if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 1:
            raise ValueError("X must be an array of shape (rows, dimensions) with at least one row and one column")
        if not (np.issubdtype(X.dtype, np.floating) or np.issubdtype(X.dtype, np.integer)):
            raise ValueError("X must hold real numbers, not %s" % X.dtype)
        if d is not None and X.shape[1] != d:
            raise ValueError("X has %d columns; the mixture was fitted on %d" % (X.shape[1], d))
        return X

    def _fitted(self, X):
        if not hasattr(self, "_p"):
            raise ValueError("call fit first")
        return self._check(X, len(self.mean_))

    def _scale(self, X):
        out = np.empty(X.shape, dtype=np.float32)
        for a in range(0, len(X), 65536):
            out[a:a + 65536] = (np.asarray(X[a:a + 65536], dtype=np.float64) - self.mean_) / self.scale_
        return out

    def fit(self, X):
        X = self._check(X)
        n, d = X.shape
        K = self.n_components
        if K < 1 or K > n:
            raise ValueError("n_components must be between 1 and the number of rows")
        if not self.passes > 0:
            raise ValueError("passes must be positive")
        if max(2 * d + 1, 2 * K + 1) >= 2 ** 31:           # the kernel indexes 2d and 2K + 1 with 32-bit integers
            raise ValueError("too many dimensions or components for the kernel")
        acc, acc2 = np.zeros(d), np.zeros(d)
        for a in range(0, n, 65536):
            acc += np.asarray(X[a:a + 65536], dtype=np.float64).sum(0)
        self.mean_ = acc / n
        for a in range(0, n, 65536):          # second moment about the mean: E[x^2] - E[x]^2 loses a small variance at a large offset
            xb = np.asarray(X[a:a + 65536], dtype=np.float64) - self.mean_
            acc2 += (xb * xb).sum(0)
        var = acc2 / n
        self.scale_ = float(np.sqrt(var.mean())) or 1.0
        Xs = self._scale(X)
        gvar = var / self.scale_ ** 2
        B, alpha0, rows = recipe(n, K, self.passes, d)
        total = sum((r + B - 1) // B for r in rows)
        eng = gmm.Engine(threads=self.threads)
        init = np.sort(np.random.RandomState(self.seed).permutation(n)[:K])
        p0 = gmm.init_from_rows(Xs, init, gvar, self.reg_covar)
        ng = gmm.NetGain(K, d, self.seed, min_age=5, min_half=8, shrink=16, debias=True,
                         freed="discard") if self.revival == "netgain" else None
        tau = (0.0 if d <= 2 else 0.1) if self.revival == "mass" else 0.0
        p, p_running, info = gmm.stream_em(
            eng, Xs, p0, self.reg_covar, epoch_rows=rows, batch=B,
            alpha_fn=lambda t: cosine_step(alpha0, t, total), tau=tau, seed=self.seed, closing=True,
            split_eps=1e-4, split="eps", netgain=ng, late="share", check_every=5)
        self._eng, self._p = eng, p
        self.weights_ = p.w.copy()
        self.means_ = p.mu * self.scale_ + self.mean_
        self.variances_ = p.var * self.scale_ ** 2
        self.n_passes_ = eng.rows_counted / n
        self.batch_size_, self.peak_step_, self.n_updates_ = int(B), float(alpha0), int(info["steps"])
        self.n_moves_ = int(info["n_splits"])
        return self

    def score_samples(self, X):
        """Log-likelihood of each row, in the original units of X."""
        X = self._fitted(X)
        ev, rows = gmm.evaluate(self._eng, self._scale(X), self._p, want_rows=True)
        return np.asarray(rows, dtype=np.float64) - X.shape[1] * math.log(self.scale_)

    def score(self, X):
        """Mean log-likelihood per row."""
        return float(self.score_samples(X).mean())

    def predict_proba(self, X, chunk=4096):
        """Responsibilities, shape (rows, n_components)."""
        X = self._fitted(X)
        chunk = int(chunk)
        if chunk < 1:
            raise ValueError("chunk must be a positive number of rows")
        p = self._p
        Xs = self._scale(X)
        const = np.log(p.w) - 0.5 * (np.log(2 * math.pi * p.var).sum(1) + (p.mu ** 2 / p.var).sum(1))
        out = np.empty((len(Xs), len(p.w)))
        for a in range(0, len(Xs), chunk):
            x = Xs[a:a + chunk].astype(np.float64)
            lp = const + x @ (p.mu / p.var).T - 0.5 * (x * x) @ (1.0 / p.var).T
            lp -= lp.max(1, keepdims=True)
            np.exp(lp, out=lp)
            out[a:a + chunk] = lp / lp.sum(1, keepdims=True)
        return out

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
