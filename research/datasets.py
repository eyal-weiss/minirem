"""Dataset loading and the one preprocessing used for every arm.

Layout: $GMM_DATA/<name>/{train.npy, test.npy} (float32). A name may carry a suffix:
  name:pcaD   project on the top D principal components of the training rows
  name:nN     use only the first N training rows (development / quick looks)
  name:dq     uniform dequantisation: add U[0,1) noise (fixed seeds) to integer-valued data (SIFT),
              the usual treatment of discrete data in density estimation; without it a diagonal
              mixture gains likelihood without bound, up to the floor, by collapsing a variance onto
              a repeated integer value

Preprocessing (identical for every arm): subtract the training mean; divide by one global scalar s,
the square root of the mean per-dimension training variance, so that the average variance is 1 and
the variance floor reg_covar has the same meaning on every dataset. A single scalar keeps the
geometry; log-likelihoods in original units are ll - d * log(s).
"""
import json
import os

import numpy as np

_CACHE = {}


def data_root():
    return os.environ.get("GMM_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))


def load(name):
    """(train float32, test float32, info)."""
    if name in _CACHE:
        return _CACHE[name]
    parts = name.split(":")
    base = parts[0]
    d = os.path.join(data_root(), base)
    train = np.load(os.path.join(d, "train.npy"), mmap_mode="r")
    test = np.load(os.path.join(d, "test.npy"))
    pca = None
    dq = False
    for opt in parts[1:]:
        if opt == "dq":
            dq = True
        elif opt.startswith("n"):
            train = train[:int(opt[1:])]
        elif opt.startswith("pca"):
            pca = int(opt[3:])
        else:
            raise KeyError(opt)
    train = np.asarray(train, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    if dq:
        train += np.random.default_rng(20261123).random(train.shape, dtype=np.float32)
        test += np.random.default_rng(20261124).random(test.shape, dtype=np.float32)
    mean = train.mean(0)
    train -= mean
    test -= mean
    info = dict(name=name, n=int(train.shape[0]), n_test=int(test.shape[0]), d_raw=int(train.shape[1]))
    if pca is not None:
        cov = (train.T @ train) / len(train)
        evals, evecs = np.linalg.eigh(cov)
        P = evecs[:, ::-1][:, :pca]
        info["pca_explained"] = float(evals[::-1][:pca].sum() / evals.sum())
        train = train @ P
        test = test @ P
    s = float(np.sqrt(train.var(0).mean()))
    train /= s
    test /= s
    info.update(d=int(train.shape[1]), scale=s, ll_shift_to_original=float(-train.shape[1] * np.log(s)))
    out = (np.ascontiguousarray(train, dtype=np.float32), np.ascontiguousarray(test, dtype=np.float32), info)
    _CACHE[name] = out
    return out
