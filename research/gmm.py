"""Diagonal-covariance Gaussian mixtures: one E-step kernel, every arm built on top of it.

All statistics and likelihoods are float64. Data are stored float32 (centred, globally scaled)
and promoted to float64 chunk by chunk. Every evaluation of training rows against all K
components goes through Engine.estep, which counts the rows it processed, so pass accounting
is done by the engine and not by the arms.

Arms (see protocol.md):
  exact_em        full-batch EM (scikit-learn semantics; checked against GaussianMixture)
  lloyd           k-means iterations (hard nearest-centroid E-step), used as the conventional init
  stream_em       EMA of sufficient statistics over mini-batches: the method arm (e-means recipe
                  transplanted) and plain online EM (Cappe-Moulines / Nguyen et al.) are two
                  configurations of this one function
  incremental_em  Neal-Hinton incremental EM with per-batch memory (memoized EM, fixed K)
  semvr           variance-reduced stochastic EM (Chen et al. 2018)
"""
import ctypes
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

LOG2PI = math.log(2.0 * math.pi)
EPS10 = 10.0 * np.finfo(np.float64).eps      # scikit-learn adds this to the component masses

_KERNEL_LIB = None


def load_kernel():
    """The C++ soft E-step (gmmk.cpp, built by build.sh), or None if it is missing or GMM_KERNEL=numpy.

    It takes dgemm from the BLAS that SciPy links, so the library itself has no BLAS dependency.
    """
    global _KERNEL_LIB
    if _KERNEL_LIB is None:
        _KERNEL_LIB = False
        if os.environ.get("GMM_KERNEL", "cpp") != "numpy":
            try:
                lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libgmmk.so"))
                import scipy.linalg.cython_blas as cb
                api = ctypes.pythonapi
                api.PyCapsule_GetName.restype = ctypes.c_char_p
                api.PyCapsule_GetName.argtypes = [ctypes.py_object]
                api.PyCapsule_GetPointer.restype = ctypes.c_void_p
                api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
                cap = cb.__pyx_capi__["dgemm"]
                lib.gmmk_set_dgemm.argtypes = [ctypes.c_void_p]
                lib.gmmk_set_dgemm(api.PyCapsule_GetPointer(cap, api.PyCapsule_GetName(cap)))
                vp = ctypes.c_void_p
                lib.gmmk_estep.restype = ctypes.c_int
                lib.gmmk_estep.argtypes = ([vp, vp, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, vp, vp,
                                            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int]
                                           + [vp] * 13)
                _KERNEL_LIB = lib
            except (OSError, ImportError, KeyError, AttributeError):
                _KERNEL_LIB = False
    return _KERNEL_LIB or None


class Params:
    __slots__ = ("w", "mu", "var")

    def __init__(self, w, mu, var):
        self.w = np.ascontiguousarray(w, dtype=np.float64)
        self.mu = np.ascontiguousarray(mu, dtype=np.float64)
        self.var = np.ascontiguousarray(var, dtype=np.float64)     # includes the floor reg

    def copy(self):
        return Params(self.w.copy(), self.mu.copy(), self.var.copy())


def mstep(N, S, Q, reg, fallback=None, dead_below=1e-10):
    """Closed-form M-step from masses N (K,), sums S (K,d), sums of squares Q (K,d).

    scikit-learn's formulas for diagonal covariance: var = Q/N - mu^2 + reg (reg is added, not a
    clamp). Tiny negative raw variances from rounding are clipped at 0 before reg is added.
    Components whose mass is <= dead_below keep the mean and variance of fallback.
    """
    Nn = N + EPS10
    mu = S / Nn[:, None]
    var = Q / Nn[:, None] - mu * mu
    np.maximum(var, 0.0, out=var)
    var += reg
    if fallback is not None:
        dead = N <= dead_below
        if dead.any():
            mu[dead] = fallback.mu[dead]
            var[dead] = fallback.var[dead]
    return Params(Nn / Nn.sum(), mu, var)


class _Kernel:
    """log N(x | mu_k, diag var_k) + log w_k = [x^2, x] @ W + c."""

    def __init__(self, p):
        A = 1.0 / p.var
        self.W = np.ascontiguousarray(np.concatenate([-0.5 * A, p.mu * A], axis=1).T)   # (2d, K)
        d = p.mu.shape[1]
        self.c = -0.5 * ((p.mu * p.mu * A).sum(1) + np.log(p.var).sum(1) + d * LOG2PI) + np.log(p.w)


def _soft_group(X, idx, lo, hi, kern, chunk, want_stats, want_rows, want_diag, ng=None):
    K = kern.c.shape[0]
    d2 = kern.W.shape[0]
    d = d2 // 2
    ll = 0.0
    n = np.zeros(K)
    SQ = np.zeros((K, d2)) if want_stats else None
    c99 = 0
    smax = 0.0
    ent = np.zeros(4)         # entropy, and responsibility mass of the top 2 / 4 / 16 components
    rows = np.empty(hi - lo) if want_rows else None
    if ng is not None:        # statistics of the net-gain revival rule, from each row's top component
        wdir, cw, mu_, isd = ng
        ngacc = [np.zeros(K), np.zeros(K), np.zeros(2 * K), np.zeros((2 * K, d2)), np.zeros((K, d))]
    else:
        ngacc = None
    Z = np.empty((min(chunk, hi - lo), d2))
    for a in range(lo, hi, chunk):
        b = min(a + chunk, hi)
        z = Z[:b - a]
        z[:, d:] = X[a:b] if idx is None else X[idx[a:b]]
        np.multiply(z[:, d:], z[:, d:], out=z[:, :d])
        L = z @ kern.W
        L += kern.c
        mx = L.max(axis=1)
        L -= mx[:, None]
        if L.min() < -600.0:
            # exp() of such values underflows: slow in itself, and the subnormal results then slow
            # every product they enter (several times for L.T @ z). Responsibilities below 1e-250
            # of the row's largest are set to exactly zero instead.
            np.maximum(L, -600.0, out=L)
            np.exp(L, out=L)
            L[L < 1e-250] = 0.0
        else:
            np.exp(L, out=L)
        ssum = L.sum(axis=1)
        lse = mx + np.log(ssum)
        ll += float(lse.sum())
        if want_rows:
            rows[a - lo:b - lo] = lse
        inv = 1.0 / ssum                      # = largest responsibility of the row
        c99 += int((inv > 0.99).sum())
        smax += float(inv.sum())
        if want_stats or want_diag:
            L *= inv[:, None]                 # responsibilities
            if want_diag:
                ent[0] -= float((L * np.log(np.maximum(L, 1e-300))).sum())
                if K >= 16:
                    top = np.partition(L, K - 16, axis=1)[:, K - 16:]
                    top.sort(axis=1)
                    ent[1] += float(top[:, -2:].sum())
                    ent[2] += float(top[:, -4:].sum())
                    ent[3] += float(top.sum())
            if want_stats:
                n += L.sum(axis=0)
                SQ += L.T @ z
            if ng is not None:
                a_top = L.argmax(axis=1)
                # removal cost: sum_i [-log(1 - r_ik) - r_ik] over ALL rows (exact up to the weight
                # renormalisation); the row's top component uses the stable form
                # 1 - r_top = rest / ssum, rest the row sum without its top entry (ssum - 1 would lose
                # it to rounding whenever rest < 1e-16)
                Lr = L.copy()
                Lr[np.arange(len(a_top)), a_top] = 0.0
                rest = Lr.sum(axis=1) * ssum
                cost = np.log(ssum) - np.log(np.maximum(rest, 1e-240))
                tiny = np.flatnonzero(rest < 1e-240)
                if len(tiny) and K >= 2:
                    # the other components are too far for exp(): -log(1 - r_top) is the row's largest
                    # log-density minus the log-sum-exp of the others (no cap)
                    Lt = z[tiny] @ kern.W + kern.c
                    Lt[np.arange(len(tiny)), a_top[tiny]] = -np.inf
                    m2 = Lt.max(axis=1)
                    with np.errstate(under="ignore"):
                        s2 = np.exp(Lt - m2[:, None]).sum(axis=1)      # the masked top entry adds exp(-inf) = 0
                    cost[tiny] = mx[tiny] - m2 - np.log(s2)
                elif len(tiny):
                    cost[tiny] = 0.0
                # -log(1 - r) - r is r^2/2 to leading order: below r = 1e-6 it is under 5e-13 and is
                # dropped, so the log1p runs over a few entries per row instead of all K
                ii, jj = np.nonzero(L > 1e-6)
                v = L[ii, jj]
                ngacc[0] += np.bincount(jj, weights=-np.log1p(-np.minimum(v, 0.999999)) - v, minlength=K)
                ngacc[0] += np.bincount(a_top, weights=cost + np.log1p(-np.minimum(inv, 0.999999)), minlength=K)
                ngacc[1] += np.bincount(a_top, weights=inv, minlength=K)
                xb = z[:, d:]
                proj = np.einsum("ij,ij->i", xb, wdir[a_top]) - cw[a_top]
                key = 2 * a_top + (proj > 0)
                order = np.argsort(key, kind="stable")
                ks = key[order]
                starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
                wo = inv[order]
                ngacc[3][ks[starts]] += np.add.reduceat(z[order] * wo[:, None], starts, axis=0)
                ngacc[2][ks[starts]] += np.add.reduceat(wo, starts)
                ao = a_top[order]
                st2 = np.flatnonzero(np.r_[True, ao[1:] != ao[:-1]])
                zres = (xb[order] - mu_[ao]) * isd[ao]
                ngacc[4][ao[st2]] += np.add.reduceat(zres * (wo * proj[order])[:, None], st2, axis=0)
    return ll, n, SQ, c99, smax, ent, rows, None, ngacc


def _hard_group(X, idx, lo, hi, C32, cn, chunk, want_labels, use_faiss):
    K, d = C32.shape
    obj = 0.0
    n = np.zeros(K)
    SQ = np.zeros((K, 2 * d))
    labels_out = np.empty(hi - lo, dtype=np.int64) if want_labels else None
    for a in range(lo, hi, chunk):
        b = min(a + chunk, hi)
        xb = np.ascontiguousarray(X[a:b] if idx is None else X[idx[a:b]], dtype=np.float32)
        if use_faiss:
            import faiss
            dist, lab = faiss.knn(xb, C32, 1)
            lab = lab.ravel()
            obj += float(dist.sum(dtype=np.float64))
        else:
            D = xb @ C32.T
            D *= -2.0
            D += cn
            lab = D.argmin(axis=1)
            obj += float(D[np.arange(len(lab)), lab].sum(dtype=np.float64)
                         + (xb.astype(np.float64) ** 2).sum())
        if want_labels:
            labels_out[a - lo:b - lo] = lab
        z = np.empty((b - a, 2 * d))
        z[:, d:] = xb
        np.multiply(z[:, d:], z[:, d:], out=z[:, :d])
        order = np.argsort(lab, kind="stable")
        ls = lab[order]
        starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]])
        uniq = ls[starts]
        SQ[uniq] += np.add.reduceat(z[order], starts, axis=0)
        n[uniq] += np.diff(np.r_[starts, b - a])
    return obj, n, SQ, 0, 0.0, 0.0, None, labels_out, None


def stats_from_labels(X, labels, K, chunk=65536):
    """(N, S, Q) of a hard assignment. A light O(n d) sweep: no point-component evaluations."""
    d = X.shape[1]
    n = np.zeros(K)
    SQ = np.zeros((K, 2 * d))
    for a in range(0, len(X), chunk):
        b = min(a + chunk, len(X))
        lab = labels[a:b]
        z = np.empty((b - a, 2 * d))
        z[:, d:] = X[a:b]
        np.multiply(z[:, d:], z[:, d:], out=z[:, :d])
        order = np.argsort(lab, kind="stable")
        ls = lab[order]
        starts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]])
        uniq = ls[starts]
        SQ[uniq] += np.add.reduceat(z[order], starts, axis=0)
        n[uniq] += np.diff(np.r_[starts, b - a])
    return n, SQ[:, d:].copy(), SQ[:, :d].copy()


class Stats:
    __slots__ = ("ll", "obj", "n", "s", "q", "m", "c99", "smax", "ent", "rows", "labels", "ng")


class Engine:
    """Runs E-steps over row groups in a thread pool (BLAS itself must be single-threaded).

    The partition into groups depends only on the number of rows, never on the thread count, and
    group results are summed in order, so results are identical for any number of threads.
    """

    def __init__(self, threads=4, chunk=512, groups=64, kernel=None, slots=16, cut=50.0):
        self.threads = int(threads)
        self.chunk = int(chunk)
        self.groups = int(groups)
        self.pool = ThreadPoolExecutor(self.threads)
        # Soft E-steps run in the C++ kernel when it is built (kernel="numpy" forces the NumPy one).
        # slots: rows are accumulated in at most this many sequential slots, so the result does not
        # depend on the thread count (and at most `slots` threads are used). cut: responsibilities
        # below exp(-cut) of the row's largest count as zero.
        self.lib = None if kernel == "numpy" else load_kernel()
        self.kernel = "cpp" if self.lib is not None else "numpy"
        self.slots = int(slots)
        self.cut = float(cut)
        self.numpy_soft_calls = 0
        self.rows_counted = 0          # training rows evaluated against all K components
        self.secs_counted = 0.0
        self.light_rows = 0            # rows touched by O(n d) sweeps (labels -> statistics)

    def reset(self):
        self.rows_counted = 0
        self.secs_counted = 0.0
        self.light_rows = 0

    def estep(self, X, p, idx=None, lo=0, hi=None, stats=True, want_rows=False, diag=False,
              count=True, hard=False, use_faiss=False, want_labels=False, ng=None):
        """One E-step of rows [lo, hi) of X (or X[idx]) under parameters p.

        hard=True: nearest-centroid assignment in float32 against p.mu (the k-means E-step);
        p.var and p.w are ignored. Otherwise soft responsibilities of the diagonal mixture.
        """
        t0 = time.perf_counter()
        if idx is not None:
            lo, hi = 0, len(idx)
        elif hi is None:
            hi = len(X)
        m = hi - lo
        if (not hard and not diag and self.lib is not None and isinstance(X, np.ndarray)
                and X.dtype == np.float32 and X.ndim == 2 and X.flags.c_contiguous):
            return self._estep_cpp(X, p, idx, lo, hi, stats, want_rows, count, ng, t0)
        if not hard and not diag and count:
            self.numpy_soft_calls += 1         # counted soft E-steps that did not go through the C++ kernel
        ng_in = ng
        ngr = max(1, min(self.groups, -(-m // self.chunk)))
        bounds = lo + (np.arange(ngr + 1) * m) // ngr
        if hard:
            C32 = np.ascontiguousarray(p.mu, dtype=np.float32)
            cn = (C32.astype(np.float64) ** 2).sum(1).astype(np.float32)
            chunk = 65536 if use_faiss else self.chunk * 4
            if use_faiss:                      # one group: reproduce the library's chunking
                bounds = np.array([lo, hi])
                ngr = 1
            futs = [self.pool.submit(_hard_group, X, idx, int(bounds[g]), int(bounds[g + 1]), C32, cn,
                                     chunk, want_labels, use_faiss) for g in range(ngr)]
        else:
            kern = _Kernel(p)
            futs = [self.pool.submit(_soft_group, X, idx, int(bounds[g]), int(bounds[g + 1]), kern,
                                     self.chunk, stats, want_rows, diag, ng_in) for g in range(ngr)]
        out = Stats()
        K, d = p.mu.shape
        tot = 0.0
        n = np.zeros(K)
        SQ = np.zeros((K, 2 * d)) if (stats or hard) else None
        c99 = 0
        smax = 0.0
        ent = np.zeros(4)
        rows, labels = [], []
        ngsum = None
        for f in futs:
            a, gn, gSQ, gc, gs, ge, grows, glab, gng = f.result()
            if gng is not None:
                if ngsum is None:
                    ngsum = gng
                else:
                    for u, v in zip(ngsum, gng):
                        u += v
            tot += a
            n += gn
            if SQ is not None and gSQ is not None:
                SQ += gSQ
            c99 += gc
            smax += gs
            ent += ge
            if grows is not None:
                rows.append(grows)
            if glab is not None:
                labels.append(glab)
        out.ll = None if hard else tot
        out.obj = tot if hard else None
        out.n = n
        out.q = SQ[:, :d] if SQ is not None else None
        out.s = SQ[:, d:] if SQ is not None else None
        out.m = m
        out.c99, out.smax, out.ent = c99, smax, ent
        out.rows = np.concatenate(rows) if rows else None
        out.labels = np.concatenate(labels) if labels else None
        out.ng = ngsum
        if count:
            self.rows_counted += m
            self.secs_counted += time.perf_counter() - t0
        return out

    def _estep_cpp(self, X, p, idx, lo, hi, stats, want_rows, count, ng, t0):
        K, d = p.mu.shape
        m = hi - lo
        kern = _Kernel(p)
        n = np.zeros(K)
        SQ = np.zeros((K, 2 * d)) if stats else None
        scal = np.zeros(4)
        rows = np.empty(m) if want_rows else None
        idx64 = None if idx is None else np.ascontiguousarray(idx, dtype=np.int64)
        if ng is not None:
            ngin = [np.ascontiguousarray(a, dtype=np.float64) for a in ng]
            ngout = [np.zeros(K), np.zeros(K), np.zeros(2 * K), np.zeros((2 * K, 2 * d)), np.zeros((K, d))]
        else:
            ngin, ngout = [None] * 4, [None] * 5

        def ptr(a):
            return None if a is None else a.ctypes.data_as(ctypes.c_void_p)

        cc = np.ascontiguousarray(kern.c, dtype=np.float64)
        rc = self.lib.gmmk_estep(ptr(X), ptr(idx64), lo, hi, d, K, ptr(kern.W), ptr(cc), self.chunk, self.slots,
                                 self.threads, self.cut, int(bool(stats)), ptr(n), ptr(SQ), ptr(scal), ptr(rows),
                                 *[ptr(a) for a in ngin], *[ptr(a) for a in ngout])
        if rc != 0:
            raise RuntimeError("gmmk_estep failed (%d)" % rc)
        out = Stats()
        out.ll = float(scal[0])
        out.obj = None
        out.n = n
        out.q = SQ[:, :d] if SQ is not None else None
        out.s = SQ[:, d:] if SQ is not None else None
        out.m = m
        out.c99, out.smax, out.ent = int(scal[1]), float(scal[2]), np.zeros(4)
        out.rows = rows
        out.labels = None
        out.ng = ngout if ng is not None else None
        if count:
            self.rows_counted += m
            self.secs_counted += time.perf_counter() - t0
        return out


# ------------------------------------------------------------------------------- initial states
def init_from_rows(X, rows, gvar, reg):
    """Means = the given training rows, variances = global per-dimension variance, equal weights."""
    K = len(rows)
    mu = np.asarray(X[np.sort(rows)], dtype=np.float64)
    return Params(np.full(K, 1.0 / K), mu, np.tile(gvar + reg, (K, 1)))


def split_empty(C, n, rng_unused=None, eps=1.0 / 1024):
    """FAISS-style repair of empty clusters after a Lloyd update: an empty cluster takes a perturbed
    copy of the currently largest cluster, whose count is halved. Returns the number of splits."""
    empty = np.flatnonzero(n == 0)
    n = n.copy()
    for j in empty:
        donor = int(np.argmax(n))
        sign = np.ones(C.shape[1])
        sign[1::2] = -1.0
        C[j] = C[donor] * (1.0 + eps * sign)
        C[donor] = C[donor] * (1.0 - eps * sign)
        n[j] = n[donor] / 2.0
        n[donor] = n[donor] / 2.0
    return len(empty)


def lloyd(eng, X, p0, iters, reg, idx=None, on_iter=None):
    """k-means: hard nearest-centroid E-step and mean update, iters passes.

    The mixture returned comes from the statistics of the last pass: its means are exactly the
    final centroids, and weights and variances come from the same assignment. No extra pass.
    Empty clusters are repaired FAISS-style between iterations; one that is empty in the last
    pass keeps its centroid with the fallback variance and (numerically) zero weight.
    """
    p = p0.copy()
    nsplit = 0
    for it in range(1, iters + 1):
        st = eng.estep(X, p, idx=idx, hard=True)
        new = mstep(st.n, st.s, st.q, reg, fallback=p)
        if it < iters:
            nsplit += split_empty(new.mu, st.n)
        p = new
        if on_iter is not None:
            on_iter(it, st.obj / st.m, p)
    return p, nsplit


# ------------------------------------------------------------------------------- exact EM
def exact_em(eng, X, p0, reg, max_iter, tol, on_iter=None, idx=None):
    """Full-batch EM with scikit-learn's stopping rule: stop after the iteration at which the mean
    log-likelihood of the E-step changed by less than tol. on_iter(it, ll_of_previous_params,
    new_params, stats) is called after every iteration. Returns (params, iterations, converged)."""
    p = p0
    prev = -np.inf
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        st = eng.estep(X, p, idx=idx)
        ll = st.ll / st.m
        p = mstep(st.n, st.s, st.q, reg, fallback=p)
        if on_iter is not None:
            on_iter(it, ll, p, st)
        if abs(ll - prev) < tol:
            converged = True
            break
        prev = ll
    return p, it, converged


# ------------------------------------------------------------------------------- streaming EM
def _donor_resp(X, idx, lse, p, donors):
    """Rows of the batch (float64) and their responsibilities for the donor components only."""
    Xb = np.asarray(X[idx], dtype=np.float64)
    mu, var, w = p.mu[donors], p.var[donors], p.w[donors]
    A = 1.0 / var
    L = (Xb * Xb) @ (-0.5 * A).T + Xb @ (mu * A).T
    L += -0.5 * ((mu * mu * A).sum(1) + np.log(var).sum(1) + Xb.shape[1] * LOG2PI) + np.log(w)
    L -= lse[:, None]
    np.exp(L, out=L)
    return Xb, L


C_HALF = math.sqrt(2.0 / math.pi)      # mean of |z| for a standard normal


def _split_children(split, mu, varraw, half, rng2, ctx, source, reg):
    """Children of the donors: (mu_donor', mu_child, var_donor', var_child, mass_donor', mass_child).

    eps     e-means: mu (1 -/+ 1e-4 s), s alternating signs; variances copied; masses halved
    sigma1  moment-matched split along the donor's widest dimension: +/- sqrt(2/pi) sigma there,
            that variance reduced so that the pair keeps the donor's mean and variance
    sigmaR  moment-matched split along a random sign direction, 2 sigma apart in whitened distance
    pc      split along the principal axis (whitened by the donor's sigma) of the donor's own points
            in the current batch, offset sqrt(2/pi) times their spread along it
    em2     pc, then 3 local EM steps for the two children on the donor's batch points (means and
            masses; variances from the moment match)
    """
    ns, d = mu.shape
    md, mc = half.copy(), half.copy()
    if split == "sigma1":
        m = varraw.argmax(1)
        ar = np.arange(ns)
        off = np.zeros_like(mu)
        off[ar, m] = C_HALF * np.sqrt(varraw[ar, m])
        vch = varraw.copy()
        vch[ar, m] *= 1.0 - C_HALF ** 2
        return mu - off, mu + off, vch, vch.copy(), md, mc
    if split == "sigmaR":
        c = 1.0 / math.sqrt(d)
        off = c * np.sqrt(varraw) * rng2.choice([-1.0, 1.0], size=mu.shape)
        vch = varraw * (1.0 - c * c)
        return mu - off, mu + off, vch, vch.copy(), md, mc
    if split in ("pc", "em2"):
        Xb, R = _donor_resp(ctx["X"], ctx["idx"], ctx["lse"], ctx["p"], source)
        mu_d, mu_c = mu.copy(), mu.copy()
        vd, vc = varraw.copy(), varraw.copy()
        for i in range(ns):
            rows = np.flatnonzero(R[:, i] > 0.01)
            sd = np.sqrt(varraw[i] + reg)
            if len(rows) < 4:                     # too few points: fall back to sigma1
                m = int(varraw[i].argmax())
                o = C_HALF * math.sqrt(varraw[i, m])
                mu_d[i, m] -= o
                mu_c[i, m] += o
                vd[i, m] *= 1.0 - C_HALF ** 2
                vc[i, m] = vd[i, m]
                continue
            w = R[rows, i]
            x = Xb[rows]
            z = (x - mu[i]) / sd
            v = np.linalg.svd(np.sqrt(w)[:, None] * z, full_matrices=False)[2][0]
            proj = z @ v
            s = C_HALF * math.sqrt(float((w * proj * proj).sum() / w.sum()))
            m1, m2 = mu[i] - s * sd * v, mu[i] + s * sd * v
            f1 = 0.5
            if split == "em2":
                iv = 1.0 / (varraw[i] + reg)
                for _ in range(3):
                    l1 = -0.5 * (((x - m1) ** 2) * iv).sum(1) + math.log(max(f1, 1e-3))
                    l2 = -0.5 * (((x - m2) ** 2) * iv).sum(1) + math.log(max(1.0 - f1, 1e-3))
                    q1 = 1.0 / (1.0 + np.exp(np.clip(l2 - l1, -50.0, 50.0)))
                    a1, a2 = (w * q1).sum(), (w * (1.0 - q1)).sum()
                    if a1 < 1e-6 or a2 < 1e-6:
                        break
                    m1 = (w * q1) @ x / a1
                    m2 = (w * (1.0 - q1)) @ x / a2
                    f1 = min(max(a1 / (a1 + a2), 0.1), 0.9)
            mu_d[i], mu_c[i] = m1, m2
            between = f1 * (1.0 - f1) * (m1 - m2) ** 2
            vd[i] = np.maximum(varraw[i] - between, 0.25 * varraw[i])
            vc[i] = vd[i]
            md[i], mc[i] = 2.0 * half[i] * f1, 2.0 * half[i] * (1.0 - f1)
        return mu_d, mu_c, vd, vc, md, mc
    raise KeyError(split)


def revive(N, S, Q, tau, rng, split_eps, split="eps", rng2=None, ctx=None, reg=0.0):
    """e-means' revival (faiss.contrib.e_means, _choose_splits/_apply_splits) on (N, S, Q).

    Components with N_k < tau * mean(N) are replaced by perturbed copies of donors sampled without
    replacement in proportion to their mass; donor and child each keep half the donor's mass. The
    child copies the donor's variance (the only addition needed for a mixture). split selects how
    the two children are placed (see _split_children); "worst" uses no donor: the revived component
    is placed on a badly modelled point of the current batch. Returns (number, donors, targets).
    """
    K, d = S.shape
    thr = tau * N.sum() / K
    unused = N < thr
    donors = (~unused) & (N > 0)
    nsplit = min(int(unused.sum()), int(donors.sum()))
    if nsplit == 0:
        return 0, None, None
    uniform = np.maximum(rng.random_sample(K), np.finfo("float64").tiny)
    keys = np.full(K, -np.inf)
    keys[donors] = np.log(N[donors]) - np.log(-np.log(uniform[donors]))
    source = np.argsort(keys)[-nsplit:][::-1]
    target = np.flatnonzero(unused)[:nsplit]
    if split == "worst":
        lse, idx, X = ctx["lse"], ctx["idx"], ctx["X"]
        pool = np.argsort(lse)[:max(4 * nsplit, len(lse) // 100)]
        pick = rng2.choice(pool, size=min(nsplit, len(pool)), replace=False)
        target = target[:len(pick)]
        rows = np.asarray(X[np.sort(idx[pick])], dtype=np.float64)
        live = N > thr
        vbar = ((Q[live] / N[live, None] - (S[live] / N[live, None]) ** 2) * N[live, None]).sum(0) / N[live].sum()
        vbar = np.maximum(vbar, 0.0)
        N[target] = thr
        S[target] = thr * rows
        Q[target] = thr * (vbar + rows * rows)
        return len(target), None, target
    mu = S[source] / N[source, None]
    varraw = np.maximum(Q[source] / N[source, None] - mu * mu, 0.0)
    half = N[source] / 2.0
    if split == "eps":
        sign = np.ones(d)
        sign[1::2] = -1.0
        off = split_eps * sign
        mu_d, mu_c, vd, vc, md, mc = mu * (1.0 - off), mu * (1.0 + off), varraw, varraw, half, half
    else:
        mu_d, mu_c, vd, vc, md, mc = _split_children(split, mu, varraw, half, rng2, ctx, source, reg)
    N[source] = md
    S[source] = md[:, None] * mu_d
    Q[source] = md[:, None] * (vd + mu_d * mu_d)
    N[target] = mc
    S[target] = mc[:, None] * mu_c
    Q[target] = mc[:, None] * (vc + mu_c * mu_c)
    return nsplit, source, target


class NetGain:
    """Likelihood net-gain revival (exploratory). A move frees component j and splits donor a.

    Removal cost C_j: the log-likelihood lost per batch if j is removed and the weights renormalised,
    sum_i [-log(1 - r_ij)] + n log(1 - pi_j), approximated by the sum over the rows whose top
    component is j of (-log(1 - r_ij) - r_ij). It is read off the responsibilities already computed.

    Split gain G_a: every component keeps statistics of its top rows (rows for which it has the
    largest responsibility) separately for the two sides of a hyperplane through its mean, normal to
    the running principal axis of its whitened residuals (Oja's rule). The gain is the likelihood
    ratio, per batch, of fitting those rows with the Gaussians of the two halves instead of one
    Gaussian fitted to the same rows (v_t: variance of all top rows, v_h: of half h):
        G_a = sum_h N_h [ 1/2 sum_m ( log v_tm - log v_hm ) + log(N_h / (N_+ + N_-)) ] - (2 d + 1) / memory,
    the last term an AIC penalty for the 2d + 1 added parameters, spread over the batches the
    statistics remember. (Version 1 compared the halves with the model's own variance, which also
    counts the soft tails the top rows exclude; that inflated every gain when components overlap.) A move is made while G_a > C_j, cheapest removals paired with largest gains.
    The children are the two halves (means, variances and masses), so the split is data-driven.
    A component is neither freed nor split within min_age updates of its birth.
    """

    def __init__(self, K, d, seed, min_age=5, min_half=8.0, shrink=0.0, debias=True, freed="discard"):
        self.K, self.d = K, d
        # freed: what happens to the statistics (N, S, Q) of the component a move frees.
        #   "discard": they are dropped; every other weight is scaled up by 1 / (1 - pi_j).
        #   "merge":   they are added to the component that explains j's points best, the one with the
        #              largest log pi_k - KL(N_j || N_k) (moment-matched merge, as in split-and-merge EM).
        #   "share":   j's Gaussian is handed to the other components in proportion to their
        #              responsibilities for points drawn from it (64 antithetic draws whose mean and
        #              per-dimension variance equal j's exactly): component k receives the mass, sum and
        #              sum of squares of the part of j it would take over.
        # Components that take part in a move of the same check receive nothing.
        self.freed = freed
        # closing_to_nearest: with freed="discard", the freed component's sums for the closing step (last
        # pass) still go to the component that explains its points best, so that no row of the last pass
        # is left out of every component's closing sums. The running statistics are not touched.
        self.closing_to_nearest = False
        self.last_gifts = []           # per move of the most recent check: (freed j, receivers, their mass shares)
        # debias: the running statistics of a component start from zero at a reset, so after m updates
        # with step a they hold only the fraction w1 = 1 - (1 - a)^m of their steady value. Without the
        # correction a component created by a move looks cheap to remove for many updates when the step
        # is small, and is recycled again and again (bursts of moves). w1 and w2 are the running sums of
        # the weights and of their squares since the reset: statistics are divided by w1, and w1^2 / w2
        # is the effective number of batches behind them (Kish), which replaces the global memory.
        self.debias = bool(debias)
        self.w1 = np.zeros(K)
        self.w2 = np.zeros(K)
        self.rng = np.random.RandomState(seed + 991)
        self.C = np.zeros(K)
        self.Nt = np.zeros(K)
        self.Hn = np.zeros(2 * K)
        self.H = np.zeros((2 * K, 2 * d))
        self.U = self.rng.choice([-1.0, 1.0], size=(K, d)) * 1e-12
        self.age = np.zeros(K, dtype=np.int64)
        self.min_age, self.min_half = min_age, min_half
        # shrink > 0 (version 3): each half's variance is shrunk toward the variance of all top rows
        # of the component with that many pseudo-points, v_h <- (n_h v_h + shrink v_t) / (n_h + shrink),
        # n_h the effective number of points behind the half. Without it a half with few points gets
        # a tiny variance, a huge apparent gain, and is split again and again (runaway).
        self.shrink = float(shrink)
        self.stop_step = None          # no moves from this update on (set by stream_em: start of the last pass)
        self.moves = 0
        self.last_moved = []           # components changed by the most recent check
        self.last_splits = []          # per move: (freed j, donor a, [(mass share, mean, variance) of the half kept in a, of the half given to j])
        self.log = []

    def _receivers(self, j, N, S, Q, p, used, kern, how=None):
        """Who receives the freed component j's statistics: (indices, mass shares summing to 1, sums and
        sums of squares to add). used marks the components taking part in a move of this check."""
        d = self.d
        if (how or self.freed) == "merge":
            vj = p.var[j]
            kl = 0.5 * ((np.log(p.var) - np.log(vj)).sum(1) + ((vj + (p.mu - p.mu[j]) ** 2) / p.var).sum(1) - d)
            score = np.log(np.maximum(N, 1e-300)) - kl
            score[used] = -np.inf
            k = int(np.argmax(score))
            if not np.isfinite(score[k]):
                return np.zeros(0, dtype=np.int64), None, None, None
            return np.array([k]), np.ones(1), S[j][None, :].copy(), Q[j][None, :].copy()
        m = 32
        z = self.rng.standard_normal((m, d))
        z /= np.sqrt((z * z).mean(0))                 # per-dimension second moment exactly 1
        z = np.concatenate([z, -z])                   # antithetic: mean exactly 0
        x = p.mu[j] + np.sqrt(p.var[j]) * z
        L = np.concatenate([x * x, x], axis=1) @ kern.W + kern.c
        L[:, used] = -np.inf
        mx = L.max(axis=1, keepdims=True)
        if not np.isfinite(mx).all():
            return np.zeros(0, dtype=np.int64), None, None, None
        R = np.exp(L - mx)
        R /= R.sum(axis=1, keepdims=True)             # responsibilities of the other components for j's points
        sh = R.mean(axis=0)
        idx = np.flatnonzero(sh > 1e-9)
        R = R[:, idx] / (2 * m)
        tot = R.sum()
        return idx, R.sum(axis=0) / tot, (N[j] / tot) * (R.T @ x), (N[j] / tot) * (R.T @ (x * x))

    def kernel_args(self, p):
        nrm = np.sqrt((self.U * self.U).sum(1, keepdims=True))
        u = self.U / np.maximum(nrm, 1e-300)
        isd = 1.0 / np.sqrt(p.var)
        wdir = u * isd
        return wdir, (p.mu * wdir).sum(1), p.mu, isd

    def update(self, ngst, a, scale=1.0):
        for cur, new in zip((self.C, self.Nt, self.Hn, self.H, self.U), ngst):
            if a >= 1.0:
                cur[...] = scale * new
            else:
                cur *= 1.0 - a
                cur += (a * scale) * new
        if a >= 1.0:
            self.w1[:] = 1.0
            self.w2[:] = 1.0
        else:
            self.w1 *= 1.0 - a
            self.w1 += a
            self.w2 *= (1.0 - a) ** 2
            self.w2 += a * a
        dead_dir = (self.U * self.U).sum(1) <= 0
        if dead_dir.any():
            self.U[dead_dir] = self.rng.choice([-1.0, 1.0], size=(int(dead_dir.sum()), self.d)) * 1e-12
        self.age += 1

    def check(self, N, S, Q, p, reg, memory, step):
        K, d = self.K, self.d
        Hn = self.Hn.reshape(K, 2)
        Hq = self.H[:, :d].reshape(K, 2, d)
        Hs = self.H[:, d:].reshape(K, 2, d)
        if self.debias:
            w = np.maximum(self.w1, 1e-300)
            Hn = Hn / w[:, None]                       # per-batch half statistics, corrected for the warm-up
            Hq = Hq / w[:, None, None]
            Hs = Hs / w[:, None, None]
            Cost = self.C / w
            memory = (self.w1 * self.w1 / np.maximum(self.w2, 1e-300))[:, None]     # (K, 1): batches behind each component
        else:
            Cost = self.C
            memory = np.full((K, 1), float(memory))
        Nt = Hn.sum(1)
        ok = ((Hn * memory).min(1) >= self.min_half) & (self.age >= self.min_age)
        G = np.full(K, -np.inf)
        if ok.any():
            nh = Hn[ok][:, :, None]
            mh = Hs[ok] / nh
            vh = np.maximum(Hq[ok] / nh - mh * mh, 0.0) + reg
            nt = Nt[ok][:, None]
            mt = Hs[ok].sum(1) / nt
            vt = np.maximum(Hq[ok].sum(1) / nt - mt * mt, 0.0) + reg
            if self.shrink > 0:
                ne = (Hn[ok] * memory[ok])[:, :, None]
                vh = (ne * vh + self.shrink * vt[:, None, :]) / (ne + self.shrink)
            per = 0.5 * (np.log(vt)[:, None, :] - np.log(vh)).sum(2)
            per += np.log(Hn[ok] / Nt[ok][:, None])
            G[ok] = (Hn[ok] * per).sum(1) - (2 * d + 1) / memory[ok, 0]
        cand = np.flatnonzero(self.age >= self.min_age)
        cand = cand[np.argsort(Cost[cand])]
        donors = np.flatnonzero(G > 0)
        donors = donors[np.argsort(-G[donors])]
        used = np.zeros(K, dtype=bool)
        made = []
        di = 0
        for j in cand:
            while di < len(donors) and used[donors[di]]:
                di += 1
            if di >= len(donors):
                break
            a = donors[di]
            if used[j]:
                continue
            if a == j:
                if di + 1 >= len(donors):
                    break
                a = donors[di + 1]
                if used[a]:
                    continue
            if G[a] <= Cost[j]:
                break
            used[j] = used[a] = True
            made.append((j, a))
            if a == donors[di]:
                di += 1
        self.log.append((int(step), len(made), int((G > 0).sum()), float(np.median(Cost)),
                         float(np.median(G[np.isfinite(G)])) if np.isfinite(G).any() else 0.0))
        self.last_splits = []
        self.last_gifts = []
        kern = _Kernel(p) if (made and self.freed == "share") else None
        for j, a in made:
            if self.freed != "discard" and N[j] > 0.0 and not used.all():
                idx, shares, dS, dQ = self._receivers(j, N, S, Q, p, used, kern)
                if len(idx):
                    N[idx] += shares * N[j]
                    S[idx] += dS
                    Q[idx] += dQ
                    self.last_gifts.append((int(j), idx, shares))
            elif self.closing_to_nearest and not used.all():
                idx, shares, _, _ = self._receivers(j, N, S, Q, p, used, None, how="merge")
                if len(idx):
                    self.last_gifts.append((int(j), idx, shares))
            halves = []
            tot = N[a]
            mt_a = Hs[a].sum(0) / Nt[a]
            vt_a = np.maximum(Hq[a].sum(0) / Nt[a] - mt_a * mt_a, 0.0)
            for h, k in ((0, a), (1, j)):
                f = Hn[a, h] / Nt[a]
                m = Hs[a, h] / Hn[a, h]
                v = np.maximum(Hq[a, h] / Hn[a, h] - m * m, 0.0)
                if self.shrink > 0:
                    ne = Hn[a, h] * memory[a, 0]
                    v = (ne * v + self.shrink * vt_a) / (ne + self.shrink)
                N[k] = tot * f
                S[k] = N[k] * m
                Q[k] = N[k] * (v + m * m)
                halves.append((float(f), m.copy(), v.copy()))
            self.last_splits.append((int(j), int(a), halves))
            for k in (j, a):
                self.C[k] = self.Nt[k] = 0.0
                self.w1[k] = self.w2[k] = 0.0
                self.Hn[2 * k:2 * k + 2] = 0.0
                self.H[2 * k:2 * k + 2] = 0.0
                self.U[k] = self.rng.choice([-1.0, 1.0], size=d) * 1e-12
                self.age[k] = 0
        self.moves += len(made)
        self.last_moved = [k for pair in made for k in pair]
        return len(made)


def _share_closing(passN, passS, passQ, a, j, halves, match):
    """Closing sums after a move in the last epoch: donor a's sums so far go to its two halves (the
    first stays in a, the second goes to the freed component j, whose own sums are dropped)."""
    Na, Sa, Qa = passN[a], passS[a].copy(), passQ[a].copy()
    if match:
        mbar = sum(f * m for f, m, v in halves)
        qbar = sum(f * (v + m * m) for f, m, v in halves)
        rS, rQ = Sa - Na * mbar, Qa - Na * qbar
    for (f, m, v), k in zip(halves, (a, j)):
        passN[k] = f * Na
        if match:
            passS[k] = f * Na * m + f * rS
            passQ[k] = f * Na * (v + m * m) + f * rQ
        else:
            passS[k] = f * Sa
            passQ[k] = f * Qa


def stream_em(eng, X, p0, reg, *, epoch_rows, batch, alpha_fn, tau=0.0, check_every=5, closing=True,
              init_mass=2.0 ** -16, seed=0, hard=False, use_faiss=False, equal_batches=False,
              split_eps=1e-4, on_epoch=None, order_fn=None, on_step=None, split="eps", netgain=None,
              late="share"):
    """EMA of sufficient statistics over mini-batches, parameters from the closed-form M-step.

        (N, S, Q) <- (1 - a_t) (N, S, Q) + a_t (n, s, q)_batch

    With alpha_fn = e-means' cosine schedule, batch and alpha0 from e-means' laws, tau = 0.1 and
    closing = True this is the method arm. With hard=True (nearest-centroid assignment; variances
    and weights unused) it is e-means itself, which is the correctness check. With a Robbins-Monro
    alpha_fn, tau = 0, closing = False and equal_batches = True it is mini-batch online EM
    (Cappe and Moulines 2009; Nguyen, Forbes and McLachlan 2020).

    epoch_rows: rows visited in each epoch (the library's _epoch_rows). closing: final parameters
    are the M-step of the statistics summed, unweighted, over the last epoch (free: those E-steps
    were computed anyway); components with no mass in that epoch keep their EMA parameters.
    late: what happens to the closing sums when revival replaces components during the last epoch.
    "keep": nothing (the sums of a replaced component then mix two locations). "reset": both restart
    from zero (rows the donor covered earlier in the epoch are then in nobody's sums). "share": the
    freed component's sums are dropped and the donor's are divided between its two halves in
    proportion to their masses. "match": as "share", with each half's part placed at the half's own
    mean and variance and the remainder of the donor's sums divided in proportion.
    equal_batches: scale a short last batch up to the nominal size (batch-mean statistics).
    Returns (final params, EMA params, info).
    """
    n_all = len(X)
    K, d = p0.mu.shape
    N = np.full(K, float(init_mass))
    S = N[:, None] * p0.mu
    Q = N[:, None] * (np.maximum(p0.var - reg, 0.0) + p0.mu * p0.mu)
    p = p0
    rng = np.random.RandomState(seed)
    rng2 = np.random.RandomState(seed + 77)
    data_split = split in ("pc", "em2", "worst")
    step = 0
    nsplit = 0
    late_moves = 0            # components replaced during the last epoch
    passN = passS = passQ = None
    alphas = []
    pairs = None
    twin = []                 # per check: (step, pairs made at the previous check, median whitened
    #                           RMS distance between those twins now, share of those children starved again)
    for epoch, rows in enumerate(epoch_rows):
        if order_fn is None:
            order = np.random.RandomState((seed * 1000003 + epoch) % 2 ** 32).permutation(n_all)
        else:
            order = order_fn(epoch)
        last = epoch == len(epoch_rows) - 1
        if last:
            passN = np.zeros(K)
            passS = np.zeros((K, d))
            passQ = np.zeros((K, d))
        for begin in range(0, rows, batch):
            idx = order[begin:min(begin + batch, rows)]
            check = tau > 0 and (step + 1) % check_every == 0
            st = eng.estep(X, p, idx=idx, hard=hard, use_faiss=use_faiss,
                           want_rows=check and data_split and not hard,
                           ng=None if netgain is None else netgain.kernel_args(p))
            if last:
                passN += st.n
                passS += st.s
                passQ += st.q
            a = float(alpha_fn(step))
            alphas.append(a)
            scale = (batch / len(idx)) if equal_batches else 1.0
            if a >= 1.0:                      # the library's replace_usage path
                touched = st.n > 0
                N[touched] = scale * st.n[touched]
                S[touched] = scale * st.s[touched]
                Q[touched] = scale * st.q[touched]
            else:
                N *= 1.0 - a
                S *= 1.0 - a
                Q *= 1.0 - a
                N += (a * scale) * st.n
                S += (a * scale) * st.s
                Q += (a * scale) * st.q
            if netgain is not None:
                netgain.update(st.ng, a, scale)
                if (step + 1) % check_every == 0 and (netgain.stop_step is None or step < netgain.stop_step):
                    mem = min((2.0 - a) / max(a, 1e-6), step + 1.0)
                    made = netgain.check(N, S, Q, mstep(N, S, Q, reg, fallback=p, dead_below=0.0), reg, mem, step)
                    nsplit += made
                    if made and last:
                        late_moves += made
                        if late == "reset":
                            mv = np.asarray(netgain.last_moved)
                            passN[mv] = 0.0
                            passS[mv] = 0.0
                            passQ[mv] = 0.0
                        elif late in ("share", "match"):
                            for j, idx_, sh_ in netgain.last_gifts:      # the freed component's closing sums follow its statistics
                                passN[idx_] += sh_ * passN[j]
                                passS[idx_] += sh_[:, None] * passS[j]
                                passQ[idx_] += sh_[:, None] * passQ[j]
                            for j, a_, halves in netgain.last_splits:
                                _share_closing(passN, passS, passQ, a_, j, halves, late == "match")
            if check:
                if pairs is not None and not hard:
                    src, tgt = pairs
                    ok = (N[src] > 0) & (N[tgt] > 0)
                    if ok.any():
                        ms, mt = S[src[ok]] / N[src[ok], None], S[tgt[ok]] / N[tgt[ok], None]
                        vs = np.maximum(Q[src[ok]] / N[src[ok], None] - ms * ms, 0.0) + reg
                        sep = np.sqrt((((ms - mt) ** 2) / vs).mean(1))
                        twin.append((step, int(ok.sum()), float(np.median(sep)),
                                     float((N[tgt] < tau * N.sum() / K).mean())))
                ctx = dict(X=X, idx=idx, lse=st.rows, p=p) if data_split and not hard else None
                ns, src, tgt = revive(N, S, Q, tau, rng, split_eps, split=split, rng2=rng2, ctx=ctx, reg=reg)
                nsplit += ns
                if ns and last:
                    late_moves += ns
                    if late == "reset" or (late != "keep" and src is None):
                        mv = np.asarray(tgt) if src is None else np.concatenate([src, tgt])
                        passN[mv] = 0.0
                        passS[mv] = 0.0
                        passQ[mv] = 0.0
                    elif late in ("share", "match"):         # the mass rule's two children are equal copies
                        for a_, j in zip(src, tgt):
                            _share_closing(passN, passS, passQ, a_, j, [(0.5, None, None), (0.5, None, None)], False)
                pairs = (src, tgt) if (ns and src is not None) else None
            p = mstep(N, S, Q, reg, fallback=p, dead_below=0.0)
            if on_step is not None:
                on_step(step, N, S, Q, st)
            step += 1
        if on_epoch is not None:
            on_epoch(epoch + 1, p)
    p_ema = p
    p_final = mstep(passN, passS, passQ, reg, fallback=p_ema, dead_below=0.0) if closing else p_ema
    info = dict(steps=step, n_splits=nsplit, alpha_first=alphas[0], alpha_last=alphas[-1],
                min_mass=float(N.min()), mean_mass=float(N.mean()), twin=twin, late_moves=int(late_moves),
                netgain_log=None if netgain is None else netgain.log)
    return p_final, p_ema, info


# ------------------------------------------------------------------------------- incremental EM
def incremental_em(eng, X, p0, reg, *, n_batches, laps, seed=0, on_lap=None):
    """Incremental EM (Neal and Hinton 1998) with a fixed partition into n_batches blocks and stored
    per-block statistics; memoized EM of Hughes and Sudderth (2013) at fixed K, maximum likelihood.
    Visiting a block replaces its stored statistics in the running total, then takes an M-step.
    During the first lap the total covers only the blocks visited so far. No step size."""
    n_all = len(X)
    K, d = p0.mu.shape
    perm = np.random.RandomState(seed).permutation(n_all)
    blocks = np.array_split(perm, n_batches)
    memN = np.zeros((n_batches, K))
    memS = np.zeros((n_batches, K, d))
    memQ = np.zeros((n_batches, K, d))
    N = np.zeros(K)
    S = np.zeros((K, d))
    Q = np.zeros((K, d))
    p = p0
    for lap in range(1, laps + 1):
        for b in range(n_batches):
            st = eng.estep(X, p, idx=blocks[b])
            N += st.n - memN[b]
            S += st.s - memS[b]
            Q += st.q - memQ[b]
            memN[b], memS[b], memQ[b] = st.n, st.s, st.q
            np.maximum(N, 0.0, out=N)
            p = mstep(N, S, Q, reg, fallback=p)
        if on_lap is not None:
            on_lap(lap, p)
    return p


# ------------------------------------------------------------------------------- sEM-vr
def semvr(eng, X, p0, reg, *, outer, batch, rho, seed=0, on_point=None):
    """Variance-reduced stochastic EM (Chen, Zhu, Teh and Zhang 2018), in per-point (mean) statistics:

        every outer epoch:  snapshot = current params;  g = full-data mean statistics at snapshot
        every mini-batch i: s <- (1 - rho) s + rho [ f_i(params) - f_i(snapshot) + g ]

    The snapshot's mini-batch term is recomputed here but not counted as a pass: an implementation
    can cache the snapshot's responsibilities from the full pass (n x K memory). So one outer epoch
    is charged 2 passes (1 full + 1 mini-batch epoch). Statistics leaving the valid set (a mass or
    raw variance that is not positive) are clipped; the number of clipped entries is returned.
    on_point(tag, params) is called after each full pass (with the exact EM step from the snapshot,
    which is free) and after each mini-batch epoch.
    """
    n_all = len(X)
    p = p0
    s = None
    clipped = 0
    for ep in range(outer):
        snap = p
        full = eng.estep(X, snap)
        g = (full.n / n_all, full.s / n_all, full.q / n_all)
        if on_point is not None:
            on_point("full%d" % (ep + 1), mstep(full.n, full.s, full.q, reg, fallback=snap))
        if s is None:
            s = [g[0].copy(), g[1].copy(), g[2].copy()]
        order = np.random.RandomState((seed * 1000003 + ep) % 2 ** 32).permutation(n_all)
        for begin in range(0, n_all, batch):
            idx = order[begin:begin + batch]
            m = len(idx)
            cur = eng.estep(X, p, idx=idx)
            old = eng.estep(X, snap, idx=idx, count=False)
            for j, (c, o) in enumerate(((cur.n, old.n), (cur.s, old.s), (cur.q, old.q))):
                s[j] *= 1.0 - rho
                s[j] += rho * ((c - o) / m + g[j])
            bad = s[0] <= 0
            if bad.any():
                clipped += int(bad.sum())
                s[0][bad] = 1e-12
            p = mstep(s[0] * n_all, s[1] * n_all, s[2] * n_all, reg, fallback=p)
        if on_point is not None:
            on_point("inner%d" % (ep + 1), p)
    return p, clipped


# ------------------------------------------------------------------------------- evaluation
def evaluate(eng, X, p, diag=False, want_rows=True):
    """Mean log-likelihood per point of X under p and responsibility-hardness measures.
    Not counted as a pass."""
    st = eng.estep(X, p, stats=False, want_rows=want_rows, diag=diag, count=False)
    out = dict(ll=st.ll / st.m, share99=st.c99 / st.m, mean_maxresp=st.smax / st.m)
    if diag:
        out["entropy"] = float(st.ent[0]) / st.m
        out["top2"], out["top4"], out["top16"] = (float(v) / st.m for v in st.ent[1:])
    return out, st.rows


def describe(p, reg, K=None):
    K = len(p.w)
    return dict(min_var=float(p.var.min()), n_var_at_floor=int((p.var <= 2.0 * reg).sum()),
                n_w_below_0p1=int((p.w < 0.1 / K).sum()), n_w_below_1em3=int((p.w < 1e-3 / K).sum()),
                max_w_times_K=float(p.w.max() * K))
