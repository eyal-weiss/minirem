"""Run arms of the comparison on one (dataset, K, seed); one JSON line per arm, append-only.

  python run.py --dataset sift1m --K 1024 --seed 0 --arms em_km,A,B,eem:T=2 --threads 8 --out results/x.jsonl

Arms
  em_km[:km=10,max=300]       k-means (km Lloyd passes from the seed's rows) then exact EM; the conventional
                              reference (stop at tol 1e-3, at most 100 EM iterations) and the converged
                              reference (tol 1e-5 or max iterations) are both read off this one run
  em_rand[:max=300]           exact EM from the seed's rows directly (global variance, equal weights)
  A[:ep=2,max=300]            cheap baseline A: e-means (library defaults) for ep passes, mixture from its final
                              assignment, then exact EM; step j of the curve is "A + j EM steps"
  B[:ppc=256,km=10]           cheap baseline B: k-means + EM (tol 1e-3, max 100) on a uniform subsample of
                              ppc points per component, then one full EM step
  eem:T=2[,rev=1,...]         the method arm: e-means recipe transplanted (batch and step laws with K,
                              cosine schedule, closing M-step); revival is the likelihood net-gain rule by
                              default (debias=0 switches the warm-up correction off, freeze=1 forbids moves in the last pass), rev=1 e-means'
                              mass rule, rev=0 off
  oem:T=2,bf=10,kappa=0.6     mini-batch online EM (Nguyen et al. 2020): batch n/bf, step g0*(r+r0)^-kappa
  iem:T=2,M=32                incremental (memoized) EM with M blocks
  semvr:T=4,bf=100,rho=0.1    variance-reduced stochastic EM
Passes are counted by the engine: training rows evaluated against all K components, divided by n.
"""
import argparse
import hashlib
import json
import math
import os
import socket
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import datasets
import gmm

REG = 1e-6


def code_hash():
    h = hashlib.sha256()
    for f in ("gmm.py", "run.py", "datasets.py", "gmmk.cpp"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


def parse_arm(spec):
    name, _, rest = spec.partition(":")
    opts = {}
    for kv in filter(None, rest.split(",")):
        k, v = kv.split("=")
        try:
            opts[k] = int(v)
        except ValueError:
            try:
                opts[k] = float(v)
            except ValueError:
                opts[k] = v
    return name, opts


class Ctx:
    def __init__(self, args, X, Xte, info, eng):
        self.args, self.X, self.Xte, self.info, self.eng = args, X, Xte, info, eng
        self.n, self.d = X.shape
        self.K = args.K
        self.seed = args.seed
        acc = np.zeros(self.d)
        acc2 = np.zeros(self.d)
        for a in range(0, self.n, 65536):
            xb = X[a:a + 65536].astype(np.float64)
            acc += xb.sum(0)
            acc2 += (xb * xb).sum(0)
        self.gvar = acc2 / self.n - (acc / self.n) ** 2
        sub = np.sort(np.random.RandomState(4321).choice(self.n, min(self.n, 100_000), replace=False))
        self.Xsub = np.ascontiguousarray(X[sub])
        self.rows = np.sort(np.random.RandomState(self.seed).permutation(self.n)[:self.K])
        self.reg = args.reg

    def begin(self, key):
        self.key = key
        self.eng.reset()
        self.extra_passes = 0.0
        self.curve = []
        self.rowlls = {}
        self.t0 = time.perf_counter()
        self.eval_secs = 0.0

    def passes(self):
        return self.eng.rows_counted / self.n + self.extra_passes

    def point(self, tag, p, full=False, diag=False, passes=None, **extra):
        t = time.perf_counter()
        ev, rows = gmm.evaluate(self.eng, self.Xte, p, want_rows=full)
        e = dict(tag=tag, passes=self.passes() if passes is None else passes, test_ll=ev["ll"],
                 test_share99=ev["share99"], secs_fit=t - self.t0 - self.eval_secs)   # fit time so far, evaluation excluded
        if full:
            self.rowlls[tag] = rows.astype(np.float32)
            evs, _ = gmm.evaluate(self.eng, self.Xsub, p, diag=diag, want_rows=False)
            e.update(trainsub_ll=evs["ll"], trainsub_share99=evs["share99"],
                     trainsub_mean_maxresp=evs["mean_maxresp"])
            if diag:
                e["trainsub_entropy"] = evs["entropy"]
                e.update(top2=evs["top2"], top4=evs["top4"], top16=evs["top16"])
            e.update(gmm.describe(p, self.reg))
        e.update(extra)
        self.curve.append(e)
        self.eval_secs += time.perf_counter() - t
        return e

    def init_rows_params(self, pp=0):
        """Start from the seed's random rows, or (pp=1) from scikit-learn's greedy k-means++ rows.
        k-means++ evaluates 2 + log K candidate centres against all rows for each of K centres:
        it is charged 2 + int(log K) passes."""
        if pp:
            if getattr(self, "_pp_rows", None) is None:
                from sklearn.cluster import kmeans_plusplus
                t = time.perf_counter()
                _, ind = kmeans_plusplus(self.X, self.K, random_state=self.seed)
                self._pp_rows, self._pp_secs = np.sort(ind), time.perf_counter() - t
            self.extra_passes += 2 + int(np.log(self.K))
            return gmm.init_from_rows(self.X, self._pp_rows, self.gvar, self.reg)
        return gmm.init_from_rows(self.X, self.rows, self.gvar, self.reg)


def run_exact(ctx, p0, max_iter, tol, idx=None, tag="em", fork_full=()):
    """Exact EM with a logged curve. Records where scikit-learn's default rule (tol 1e-3, at most
    100 iterations) would have stopped. fork_full: iterations after which one extra full-data EM
    step is evaluated as a side branch (baseline B); the branch is not part of the trajectory."""
    state = dict(prev=-np.inf, n3=None)

    def on_iter(it, ll, p, st):
        hit3 = state["n3"] is None and (abs(ll - state["prev"]) < 1e-3 or it == 100)
        if hit3:
            state["n3"] = it
        state["prev"] = ll
        full = it <= 10 or hit3 or it in (15, 20, 30, 50, 100, 150, 200)
        ctx.point("%s%d" % (tag, it), p, full=full, train_ll_prev=ll, train_share99_prev=st.c99 / st.m,
                  stop_1e3=bool(hit3))
        if idx is not None and (it in fork_full):
            fork(ctx, p, "%s%d+full" % (tag, it), count=False)

    p, it, conv = gmm.exact_em(ctx.eng, ctx.X, p0, ctx.reg, max_iter, tol, on_iter=on_iter, idx=idx)
    return p, it, conv, state["n3"]


def fork(ctx, p, tag, count):
    st = ctx.eng.estep(ctx.X, p, count=count)
    pf = gmm.mstep(st.n, st.s, st.q, ctx.reg, fallback=p)
    ctx.point(tag, pf, full=True, passes=ctx.passes() + (0.0 if count else 1.0), train_ll_prev=st.ll / st.m)
    return pf


def arm_em_km(ctx, o):
    km = o.get("km", 10)
    p0 = ctx.init_rows_params(o.get("pp", 0))
    ctx.point("init", p0, full=True)
    p, nsplit = gmm.lloyd(ctx.eng, ctx.X, p0, km, ctx.reg,
                          on_iter=lambda it, obj, pp: ctx.point("km%d" % it, pp, kmeans_mse=obj))
    ctx.point("em0", p, full=True, diag=True)
    p, it, conv, n3 = run_exact(ctx, p, o.get("max", 300), o.get("tol", 1e-5))
    ctx.point("final", p, full=True, diag=True)
    return dict(km_passes=km, km_splits=nsplit, em_iters=it, converged_tol=bool(conv), em_iters_1e3=n3)


def arm_em_rand(ctx, o):
    p0 = ctx.init_rows_params()
    ctx.point("em0", p0, full=True, diag=True)
    p, it, conv, n3 = run_exact(ctx, p0, o.get("max", 300), o.get("tol", 1e-5))
    ctx.point("final", p, full=True, diag=True)
    return dict(em_iters=it, converged_tol=bool(conv), em_iters_1e3=n3)


def arm_A(ctx, o):
    from faiss.contrib.e_means import NumpyEmeans
    import faiss
    faiss.omp_set_num_threads(ctx.args.threads)
    ep = o.get("ep", 2)
    em = NumpyEmeans(ctx.d, ctx.K, nepochs=ep, seed=ctx.seed)
    t = time.perf_counter()
    cent, labels = em.train(ctx.X, init_centroids=ctx.X[ctx.rows])
    secs = time.perf_counter() - t
    ctx.extra_passes += sum(em.recipe["epoch_rows"]) / ctx.n
    N, S, Q = gmm.stats_from_labels(ctx.X, labels, ctx.K)
    ctx.eng.light_rows += ctx.n
    fb = gmm.Params(np.full(ctx.K, 1.0 / ctx.K), cent, np.tile(ctx.gvar + ctx.reg, (ctx.K, 1)))
    p0 = gmm.mstep(N, S, Q, ctx.reg, fallback=fb)
    ctx.point("em0", p0, full=True, diag=True)
    p, it, conv, n3 = run_exact(ctx, p0, o.get("max", 300), o.get("tol", 1e-5))
    ctx.point("final", p, full=True, diag=True)
    return dict(emeans_passes=ep, emeans_secs=secs, emeans_batch=int(em.recipe["batch_size"]),
                emeans_alpha0=float(em.recipe["alpha0"]), emeans_splits=int(em.n_splits),
                emeans_empty=int((N == 0).sum()), em_iters=it, converged_tol=bool(conv), em_iters_1e3=n3,
                closing_mean_check=float(np.abs(p0.mu[N > 0] - cent[N > 0]).max()))


def arm_B(ctx, o):
    ppc = o.get("ppc", 256)
    m = ppc * ctx.K
    if m >= ctx.n:
        return dict(skipped="subsample of %d points per component is the whole training set" % ppc)
    sub = np.sort(np.random.RandomState(ctx.seed + 7919).choice(ctx.n, m, replace=False))
    p0 = ctx.init_rows_params()
    km = o.get("km", 10)
    p, nsplit = gmm.lloyd(ctx.eng, ctx.X, p0, km, ctx.reg, idx=sub)
    ctx.point("sub0", p, full=True)
    fork(ctx, p, "sub0+full", count=False)
    p, it, conv, n3 = run_exact(ctx, p, 100, 1e-3, idx=sub, tag="sub", fork_full=(1, 2, 3, 5, 10, 20, 50))
    fork(ctx, p, "final", count=True)
    return dict(subsample=m, km_passes_sub=km, em_iters_sub=it, converged_tol=bool(conv))


def arm_eem(ctx, o):
    from faiss.contrib.e_means.base import (_epoch_rows, _resolve_batch_law, _resolve_recipe,
                                            _resolve_unused_threshold, _scheduled_alpha)
    T = o["T"]
    law, _ = _resolve_batch_law({0: "auto", 1: "throughput", 2: "quality"}[o.get("law", 0)], ctx.d)
    B, a0 = _resolve_recipe(ctx.n, ctx.K, T, law, o.get("batch"), o.get("alpha0"))
    er = _epoch_rows(ctx.n, T)
    total = sum((r + B - 1) // B for r in er)
    rev = o.get("rev", "ng")         # revival: "ng" likelihood net-gain (default), 1 e-means' mass rule, 0 off
    tau = _resolve_unused_threshold(None, ctx.d) if rev == 1 else 0.0
    tau = o.get("tau", tau)
    ngr = gmm.NetGain(ctx.K, ctx.d, ctx.seed, min_age=o.get("minage", 5), min_half=o.get("minhalf", 8),
                      shrink=o.get("shrink", 16), debias=bool(o.get("debias", 1)),
                      freed=o.get("freed", "discard")) if rev == "ng" else None
    if ngr is not None:
        ngr.closing_to_nearest = bool(o.get("cmerge", 0))
    # freeze=1: no moves during the last pass. Not the default since the warm-up correction (debias):
    # moves in the last pass are then safe, with the donor's closing sums shared between its halves
    if ngr is not None and o.get("freeze", 0) and len(er) > 1:
        ngr.stop_step = total - (er[-1] + B - 1) // B
    p0 = ctx.init_rows_params(o.get("pp", 0))
    pf, pe, info = gmm.stream_em(
        ctx.eng, ctx.X, p0, ctx.reg, epoch_rows=er, batch=B,
        alpha_fn=lambda t: _scheduled_alpha(a0, t, total), tau=tau, seed=ctx.seed,
        closing=bool(o.get("closing", 1)), split_eps=o.get("split_eps", 1e-4), split=o.get("split", "eps"), netgain=ngr,
        late=o.get("late", "share"), check_every=o.get("check", 5),
        on_epoch=lambda e, p: ctx.point("epoch%d" % e, p))
    ctx.point("ema", pe, full=True)
    ctx.point("final", pf, full=True, diag=True)
    info.update(batch=int(B), alpha0=float(a0), law=law, tau=float(tau), total_steps=int(total),
                revival={0: "off", 1: "mass", "ng": "netgain"}.get(rev, str(rev)))
    return info


def arm_oem(ctx, o):
    T = o["T"]
    B = max(1, int(round(ctx.n / o.get("bf", 10))))
    kappa, g0, r0 = o.get("kappa", 0.6), o.get("g0", 1.0), o.get("r0", 0)
    p0 = ctx.init_rows_params()
    pf, pe, info = gmm.stream_em(
        ctx.eng, ctx.X, p0, ctx.reg, epoch_rows=[ctx.n] * T, batch=B,
        alpha_fn=lambda t: min(1.0, g0 * (t + 1 + r0) ** (-kappa)) * (1.0 - 1e-10), tau=o.get("tau", 0.0),
        seed=ctx.seed, closing=bool(o.get("closing", 0)), init_mass=B / ctx.K, equal_batches=True,
        split=o.get("split", "eps"),
        on_epoch=lambda e, p: ctx.point("epoch%d" % e, p))
    ctx.point("final", pf, full=True, diag=True)
    info.update(batch=int(B))
    return info


def arm_iem(ctx, o):
    p0 = ctx.init_rows_params()
    p = gmm.incremental_em(ctx.eng, ctx.X, p0, ctx.reg, n_batches=o.get("M", 32), laps=o["T"],
                           seed=ctx.seed, on_lap=lambda lap, pp: ctx.point("lap%d" % lap, pp, full=True))
    ctx.point("final", p, full=True, diag=True)
    return dict()


def arm_semvr(ctx, o):
    B = max(1, int(round(ctx.n / o.get("bf", 100))))
    p0 = ctx.init_rows_params()
    p, clipped = gmm.semvr(ctx.eng, ctx.X, p0, ctx.reg, outer=int(math.ceil(o["T"] / 2)), batch=B,
                           rho=o.get("rho", 0.1), seed=ctx.seed,
                           on_point=lambda tag, pp: ctx.point(tag, pp, full=True))
    ctx.point("final", p, full=True, diag=True)
    return dict(batch=int(B), clipped=int(clipped))


ARMS = dict(em_km=arm_em_km, em_rand=arm_em_rand, A=arm_A, B=arm_B, eem=arm_eem, oem=arm_oem,
            iem=arm_iem, semvr=arm_semvr)


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                keys.add(json.loads(line)["key"])
            except Exception:
                pass
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reg", type=float, default=REG)
    ap.add_argument("--stage", default="dev")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rows_dir = os.path.splitext(args.out)[0] + "_rows"
    os.makedirs(rows_dir, exist_ok=True)
    done = done_keys(args.out)
    todo = []
    for spec in args.arms.split("+"):
        key = "%s|K%d|s%d|reg%g|%s" % (args.dataset, args.K, args.seed, args.reg, spec)
        if key not in done:
            todo.append((spec, key))
    if not todo:
        return
    X, Xte, info = datasets.load(args.dataset)
    eng = gmm.Engine(threads=args.threads)
    ctx = Ctx(args, X, Xte, info, eng)
    ch = code_hash()
    for spec, key in todo:
        name, opts = parse_arm(spec)
        ctx.begin(key)
        load0 = os.getloadavg()[0]
        res = ARMS[name](ctx, opts)
        wall = time.perf_counter() - ctx.t0
        passes = eng.rows_counted / ctx.n
        rec = dict(key=key, dataset=args.dataset, K=args.K, seed=args.seed, arm=name, spec=spec, opts=opts,
                   reg=args.reg, stage=args.stage, n=ctx.n, d=ctx.d, n_test=int(len(Xte)), info=info,
                   curve=ctx.curve, result=res, passes_engine=passes, passes_extra=ctx.extra_passes,
                   passes_total=passes + ctx.extra_passes, light_sweeps=eng.light_rows / ctx.n,
                   secs_estep=eng.secs_counted, secs_per_pass=(eng.secs_counted / passes) if passes else None,
                   secs_wall=wall, secs_eval=ctx.eval_secs, threads=args.threads, kernel=eng.kernel, numpy_soft_calls=eng.numpy_soft_calls,
                   host=socket.gethostname(),
                   load_before=load0, load_after=os.getloadavg()[0], code=ch,
                   time=time.strftime("%Y-%m-%d %H:%M:%S"))
        safe = key.replace("|", "__").replace(":", "-").replace(",", "_").replace("=", "")
        np.savez_compressed(os.path.join(rows_dir, safe + ".npz"), **ctx.rowlls)
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        fin = ctx.curve[-1]
        print("%s | passes %.2f | test_ll %.4f | trainsub_ll %s | %.1fs (%.2f s/pass) | %s" % (
            key, rec["passes_total"], fin["test_ll"], fin.get("trainsub_ll"), wall,
            rec["secs_per_pass"] or 0, json.dumps(res)), flush=True)


if __name__ == "__main__":
    main()
