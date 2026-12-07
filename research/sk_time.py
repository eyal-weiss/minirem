"""Seconds per EM iteration of scikit-learn's GaussianMixture (diagonal), as an outside anchor for the
E-step kernel that every arm of the comparison shares. Same data, same K, same thread count (BLAS).

  python sk_time.py --dataset msd_z --K 256 --threads 8 --out runs/x/sk.jsonl
"""
import argparse
import json
import os
import socket
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--K", type=int, required=True)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--iters", type=int, default=3)
ap.add_argument("--out", required=True)
args = ap.parse_args()
for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = str(args.threads)

import numpy as np
import sklearn
from sklearn.mixture import GaussianMixture

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets

X, Xte, info = datasets.load(args.dataset)
X = np.ascontiguousarray(X, dtype=np.float64)        # scikit-learn's own validation would make this copy
n, d = X.shape
rng = np.random.RandomState(0)
mu0 = X[rng.choice(n, args.K, replace=False)]
prec0 = np.tile(1.0 / X.var(axis=0), (args.K, 1))
w0 = np.full(args.K, 1.0 / args.K)


def fit(iters):
    g = GaussianMixture(args.K, covariance_type="diag", tol=0.0, max_iter=iters, reg_covar=1e-6,
                        weights_init=w0, means_init=mu0, precisions_init=prec0)
    t = time.perf_counter()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.fit(X)
    return time.perf_counter() - t, g.lower_bound_


load0 = os.getloadavg()[0]
t1, _ = fit(1)
tk, lb = fit(1 + args.iters)
rec = dict(dataset=args.dataset, K=args.K, n=n, d=d, threads=args.threads, secs_fit_1=t1, secs_fit_k=tk, iters=args.iters,
           secs_per_iter=(tk - t1) / args.iters, lower_bound=float(lb), sklearn=sklearn.__version__,
           host=os.environ.get("GMM_HOST_LABEL", socket.gethostname()), load_before=load0, load_after=os.getloadavg()[0],
           time=time.strftime("%Y-%m-%d %H:%M:%S"))
with open(args.out, "a") as f:
    f.write(json.dumps(rec) + "\n")
print(json.dumps(rec))
