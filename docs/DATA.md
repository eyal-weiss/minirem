# Data

No dataset is redistributed here. `research/datasets.py` reads `$GMM_DATA/<name>/{train.npy, test.npy}` (float32) and applies the one preprocessing shared by every arm: subtract the training mean and divide by one global scalar, so that the mean per-dimension variance is 1. Suffixes on a name select options: `:dq` adds uniform noise in [0, 1) to integer-valued data, `:pcaD` projects on the top D principal components of the training rows.

## Embedding datasets

| Name | Source | Preparation | Rows (train / held-out), d |
|---|---|---|---|
| `sift950k` | SIFT1M, the first 1,000,000 base vectors of BIGANN (Jégou et al. 2011) | `research/make_holdout.py <root> sift1m sift950k`: 50,000 random rows held out (RandomState(1234)). Run as `sift950k:dq` | 950,000 / 50,000, 128 |
| `deep950k` | the first 1,000,000 vectors of Deep1B (Babenko and Lempitsky 2016) | `research/make_holdout.py <root> deep1m deep950k` | 950,000 / 50,000, 96 |
| `deep9950k` | the first 10,000,000 vectors of Deep1B | `research/make_holdout.py <root> deep10m deep9950k` | 9,950,000 / 50,000, 96 |
| `glove1m` | GloVe-100 (Pennington et al. 2014), file `glove-100-angular.hdf5` of ann-benchmarks | `research/make_holdout.py <root> <file>.hdf5 glove1m --l2`: rows scaled to unit length, 50,000 random rows held out | 1,133,514 / 50,000, 100 |

## Tabular datasets

Prepared with the scripts of the earlier e-means study, which are public: `research/datasets.py` and `research/datasets_extra.py` in https://github.com/eyal-weiss/emeans-net-gain-revival. Their protocol: parse; one-hot encode categorical text columns (KDD only); remove exact duplicate rows; hold out 20,000 random rows (RandomState(1234)), of which the second half (10,000 rows) is the test set used here; standardize each feature with training statistics (names ending in `_z`); MNIST pixels are divided by 255 with no per-feature scaling (`mnist_255`).

| Name | Source | Rows (train / held-out), d | Used as |
|---|---|---|---|
| `msd_z` | YearPredictionMSD, UCI (Bertin-Mahieux et al. 2011) | 495,129 / 10,000, 90 | `msd_z` (K = 256), `msd_z:pca25` (K = 50) |
| `corel_z` | Corel Image Features, UCI | 47,836 / 10,000, 16 | K = 64 |
| `covtype_z` | Covertype, UCI (Blackard and Dean 1999) | 561,012 / 10,000, 54 | K = 256 |
| `kdd_z` | KDD Cup 1999, full training file, duplicates removed | 1,054,974 / 10,000, 122 | K = 256 |
| `census_z` | US Census 1990, UCI | 1,978,492 / 10,000, 68 | K = 256 |
| `shuttle_z` | Statlog (Shuttle), UCI | 38,000 / 10,000, 9 | K = 64 |
| `mnist_255` | MNIST (LeCun et al. 1998), train and test images together | 50,000 / 10,000, 784 | `mnist_255:pca50` (K = 100) |
| `higgs_z` | HIGGS, the 98,049-row subsample on OpenML (data id 23512) | 78,024 / 10,000, 28 | K = 150 |
| `sensit_z` | SensIT Vehicle (combined), LIBSVM datasets (Duarte and Hu 2004) | 78,500 / 10,000, 100 | K = 100 |
| `power_z` | Individual Household Electric Power Consumption, UCI, 7 numeric columns | 1,886,698 / 10,000, 7 | K = 256 |

## Synthetic datasets

`research/make_zipf.py` writes `zipf32` and `zipf32b`: 500,000 training and 50,000 held-out rows in 32 dimensions from a known diagonal mixture of 256 components whose weights follow a Zipf law; `zipf32b` has overlapping components.

## Development and held-out

Which datasets were used while the method was designed, and which were run once with the frozen code, is recorded in `protocol.md`, Section 5.
