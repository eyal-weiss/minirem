"""Random hold-out split of a training matrix: test = 50,000 rows drawn with RandomState(1234), train = the rest.

  python make_holdout.py <data root> <source> <new name> [--l2]

<source> is a dataset directory under the data root (its train.npy is split; its own test rows are not
used) or an ann-benchmarks HDF5 file (dataset "train"). --l2 normalizes every row to unit length first
(Flash-GMM's preprocessing of GloVe-100). Same construction as sift950k (make_sift950k.py).
"""
import json, os, sys
import numpy as np

root, src, name = sys.argv[1:4]
l2 = "--l2" in sys.argv
if src.endswith(".hdf5"):
    import h5py
    with h5py.File(src, "r") as f:
        x = np.asarray(f["train"], dtype=np.float32)
else:
    x = np.load(os.path.join(root, src, "train.npy"), mmap_mode="r")
if l2:
    x = np.asarray(x, dtype=np.float64)
    x = (x / np.maximum(np.sqrt((x * x).sum(1, keepdims=True)), 1e-30)).astype(np.float32)
perm = np.random.RandomState(1234).permutation(len(x))
te, tr = np.sort(perm[:50000]), np.sort(perm[50000:])
out = os.path.join(root, name)
os.makedirs(out, exist_ok=True)
np.save(os.path.join(out, "train.npy"), np.ascontiguousarray(x[tr], dtype=np.float32))
np.save(os.path.join(out, "test.npy"), np.ascontiguousarray(x[te], dtype=np.float32))
json.dump(dict(name=name, source=src, l2_normalised=l2, n_train=int(len(tr)), n_test=int(len(te)), d=int(x.shape[1]),
               split="RandomState(1234).permutation; first 50,000 = test"), open(os.path.join(out, "meta.json"), "w"), indent=1)
print("ok", name, len(tr), len(te), x.shape[1])
