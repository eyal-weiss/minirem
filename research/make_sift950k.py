import numpy as np, os
b='$HOME/gmm-em/data/'
x=np.load(b+'sift1m/train.npy', mmap_mode='r')
perm=np.random.RandomState(1234).permutation(len(x))
te=np.sort(perm[:50000]); tr=np.sort(perm[50000:])
os.makedirs(b+'sift950k', exist_ok=True)
np.save(b+'sift950k/train.npy', np.ascontiguousarray(x[tr])); np.save(b+'sift950k/test.npy', np.ascontiguousarray(x[te]))
print('ok', len(tr), len(te))
