# miniREM: mini-batch revival EM for Gaussian mixtures

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24986274.svg)](https://doi.org/10.5281/zenodo.24986274)

Code, protocol and run records for the paper *miniREM: a few-pass EM algorithm for Gaussian mixtures*
(Eyal Weiss, 2026; [arXiv:2612.11252](https://arxiv.org/abs/2612.11252)).

Exact EM for a Gaussian mixture reads the whole dataset at every iteration and needs tens to hundreds of such passes.
miniREM (mini-batch revival EM) fits a diagonal Gaussian mixture in a fixed, small number of passes, with nothing to tune:

- mini-batch updates of the sufficient statistics, with the batch size and the step given by the scaling laws of
  [e-means](https://arxiv.org/abs/2611.09501), unchanged;
- net-gain revival: a component is freed and reused to split another only when the estimated likelihood gain of the
  split exceeds the estimated cost of the removal, both read off the responsibilities at no extra pass;
- a closing M-step over the sums of the last pass, which costs no extra pass.

The only input besides the data and the number of components is the number of passes.

<a href="docs/minirem_vs_em.mp4"><img src="docs/figures/video_frame.png" width="440" alt="Two maps of one million places on Earth with the ellipses of 64 fitted components: EM after 43 passes above, miniREM after 2 passes below, and their held-out likelihood curves"></a>

*Video, 30 seconds: [docs/minirem_vs_em.mp4](docs/minirem_vs_em.mp4) (the picture is a frame of it). Exact EM and miniREM
fit a mixture with 64 components to one million places on Earth from the same random start: EM stops after 43 passes,
miniREM is done after 2. The video is an illustration, not one of the paper's experiments, and its run is not among the
records in `results/`. Data: [GeoNames](https://www.geonames.org), CC BY 4.0.*

![Passes needed by exact EM and by miniREM on every dataset](docs/figures/passes.png)

*Passes over the training data needed by exact EM to meet scikit-learn's stopping rule (blue) and by miniREM to reach
the same held-out log-likelihood (orange). Held-out datasets above the line, development datasets below; the three
development datasets with one-hot columns use the fixed training subsample.*

| Held-out dataset | K | Exact EM, passes to scikit-learn's stopping rule | miniREM, passes to the same held-out likelihood | Fewer passes |
|---|---|---|---|---|
| GloVe-100 | 1024 | 80 | 3 | 26x |
| GloVe-100 | 256 | 58 | 2 | 29x |
| DEEP 1M | 1024 | 94 | 2 | 46x |
| DEEP 1M | 256 | 84 | 2 | 42x |
| DEEP 1M | 4096 | 110 | 5 | 22x |
| DEEP 10M | 1024 | 87 | 2 | 44x |
| MNIST, PCA-50 | 100 | 61 | 2 | 30x |
| MSD, PCA-25 | 50 | 50 | 2 | 22x |
| HIGGS (98k) | 150 | 85 | 5 | 14x |
| SensIT | 100 | 110 | 2 | 55x |
| Household power | 256 | 100 | 2 | 50x |

Medians over ten seeds (three for K = 4096 and for DEEP 10M); "fewer passes" is the median of the per-seed ratio. These
datasets were run once, with the code frozen beforehand (`docs/protocol.md`); MSD reduced by PCA is a new setting of a
dataset used in development. On the datasets used while the method was designed the range is 1 to 20 passes, and SIFT
descriptors are the hardest case. The paper also reports where the method does not help: a single pass, one small
dataset on which the size rule of e-means does better, and the closing step at two passes.

## Installation

```bash
pip install -r requirements.txt     # numpy and scipy to fit; scikit-learn, faiss-cpu, matplotlib for tests and analysis
bash minirem/build.sh           # the C++ E-step kernel (g++ with OpenMP); without it a slower NumPy kernel is used
python tests/test_minirem.py
```

## Usage

```python
from minirem import MiniREM

g = MiniREM(n_components=1024, passes=5).fit(X)   # X: (n, d) array; the only tuning input is passes
g.score(X_test)                                       # mean log-likelihood per row
g.weights_, g.means_, g.variances_                    # diagonal mixture, in the units of X
g.predict_proba(X_test)                               # responsibilities
g.score_samples(X_test)                               # log-likelihood of each row
```

Two to ten passes is the useful range. A single pass is not recommended on data with rare one-hot values. Covariances
are diagonal. The implementation runs on the CPU. Run one fit at a time per process: the kernel shares its accumulators
within a process (the threads of one fit are safe).

`revival="mass"` uses the size rule of e-means and `revival=None` turns revival off; both are the paper's comparison arms.

To have an AI coding assistant run it for you, give it this message: "Clone this repository, read AGENTS.md and follow
it to fit a Gaussian mixture to my data; ask me for anything AGENTS.md says to ask." The assistant must be able to run
programs; a chat that cannot will not work. `AGENTS.md` tells it to install and run only what your request needs.

## How the numbers are computed

Every number, table and figure of the paper is generated from the records in `results/` by the two commands in
`research/README.md`. `docs/protocol.md` defines the metric, the accounting of passes, the criteria and the tests;
`results/README.md` describes the fields of a record.

## Known defects

After the experiments, two defects were found in the revival rule of this engine: the removal cost is counted twice
for rows shared almost evenly by more than twenty components, and the pairing of removal candidates with donors can stop
early. Rerunning the method with both corrected gave results identical to the last digit in 404 of 438 runs, and
differences within noise in the others (at most 0.05 nats in the mean). The engine is therefore released as it was when
the records were made, so that every record can be reproduced exactly; `research/variants/` holds the two corrections
and `results/corrected_rerun.jsonl.gz` the reruns.

## Contents

- `minirem/`: the code to run: the class above (`model.py`) and the engine (`gmm.py`, `gmmk.cpp`), which is a
  byte-identical copy of the engine in `research/`.
- `research/`: the research code, kept as it produced the paper's runs: the engine with every arm of the comparison on
  one E-step kernel (exact EM, online EM, incremental EM, variance-reduced stochastic EM, the method with each revival
  rule), the experiment driver, the job scripts, the analysis that generates the paper's tables and figures, and the
  two corrections. `research/README.md` maps scripts to records; `research/MANIFEST.md` lists the hashes.
- `results/`: one record per run (JSON lines): 5,090 runs of the final campaign, 1,380 ablation runs, 176 timing runs,
  438 reruns with the corrected engine, and the development runs. `results/README.md` describes the fields;
  `results/tables.md` has the method at every budget, the alternatives at 2, 5 and 10 passes, and the per-seed pass
  counts.
- `docs/technical_report.pdf`: how the method was developed: what was tried and dropped, how the baselines were tuned,
  every change after the protocol was frozen, and the two defects found in the code after the experiments. Read it to understand the
  released records.
- `docs/minirem_vs_em.mp4`: the video above.
- `docs/protocol.md`: the experimental protocol, frozen before the held-out datasets were run, with every change made
  after the freeze. `docs/DATA.md`: where each dataset comes from and how it was prepared (no dataset is redistributed).
- `AGENTS.md`: instructions for an AI coding agent that runs the code for you.
- `tests/`: the class against the engine and against scikit-learn, the scaling laws against FAISS, exact EM against
  scikit-learn, the hard-assignment mode against FAISS e-means, thread invariance, and the identity of the two engine
  copies.

The experiments ran on two machines, named `host_a` and `host_b` in the code and records. The revival rule is the
mixture counterpart of [net-gain revival for e-means](https://github.com/eyal-weiss/emeans-net-gain-revival).
Third-party notices: `NOTICE`.

## Citation

The code and data are archived on Zenodo: version 1.0.1, [10.5281/zenodo.24986275](https://doi.org/10.5281/zenodo.24986275);
all versions, [10.5281/zenodo.24986274](https://doi.org/10.5281/zenodo.24986274).

If you use this code or its results, please cite the paper ([arXiv:2612.11252](https://arxiv.org/abs/2612.11252)):

```bibtex
@misc{weiss2026minirem,
  title         = {{miniREM}: a few-pass {EM} algorithm for {G}aussian mixtures},
  author        = {Weiss, Eyal},
  year          = {2026},
  eprint        = {2612.11252},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.11252}
}
```

## License

MIT (see `LICENSE`).
