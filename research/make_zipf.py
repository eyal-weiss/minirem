"""Synthetic development set with uneven component sizes (where a mass-based revival rule can hurt).

True model: K0 = 256 diagonal Gaussians in d = 32; means N(0, I); per-dimension standard deviations
U(0.25, 0.6); weights proportional to k^-1.3 (about a third of the components have weight below
0.1 / K0, the mass threshold of e-means' revival). n = 500,000 training rows, 50,000 test rows.
meta.json records the true model's mean log-likelihood on the test rows (raw units).

  python make_zipf.py OUT_DIR [NAME SD_LOW SD_HIGH]     (zipf32b: 0.6 1.1, components overlap)
"""
import json
import os
import sys

import numpy as np

import gmm

name = sys.argv[2] if len(sys.argv) > 2 else "zipf32"
lo_sd, hi_sd = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0.25, 0.6)
out = os.path.join(sys.argv[1], name)
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(20261123 if name == "zipf32" else 20261124)
K0, d, n, nt = 256, 32, 500_000, 50_000
w = np.arange(1, K0 + 1) ** -1.3
w /= w.sum()
mu = rng.standard_normal((K0, d))
sd = rng.uniform(lo_sd, hi_sd, size=(K0, d))
z = rng.choice(K0, size=n + nt, p=w)
x = (mu[z] + sd[z] * rng.standard_normal((n + nt, d))).astype(np.float32)
np.save(os.path.join(out, "train.npy"), x[:n])
np.save(os.path.join(out, "test.npy"), x[n:])
eng = gmm.Engine(threads=4)
p = gmm.Params(w, mu, sd ** 2)
ev, _ = gmm.evaluate(eng, x[n:], p, want_rows=False)
evt, _ = gmm.evaluate(eng, x[:100000], p, want_rows=False)
meta = dict(name=name, sd_range=[lo_sd, hi_sd], K_true=K0, d=d, n_train=n, n_test=nt, true_test_ll_raw=ev["ll"],
            true_train100k_ll_raw=evt["ll"], share_weight_below_0p1_over_K=float((w < 0.1 / K0).mean()),
            min_weight_times_K=float(w.min() * K0))
json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
print(json.dumps(meta))
