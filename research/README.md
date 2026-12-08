# Research code

The code as it produced the paper's runs. Nothing here is needed to use the method (see `minirem/`).

## Engine and driver

| File | Content |
|---|---|
| `gmm.py` | Exact EM, online EM, incremental EM, variance-reduced stochastic EM, the method (`stream_em`), the revival rules (`NetGain` and the size rule), the closing step, evaluation |
| `gmmk.cpp`, `build.sh` | The E-step kernel shared by every arm (double precision; results do not depend on the number of threads) |
| `run.py` | The experiment driver: one JSON line per run. Arms are written `name:option=value,...`, joined by `+` |
| `datasets.py` | Loading and preparation: held-out split, centering, scaling to unit average variance, PCA fitted on training rows |

Every record stores, in its field `code`, the first 16 hex digits of the SHA-256 of these four files concatenated
(`gmm.py`, `run.py`, `datasets.py`, `gmmk.cpp`). `MANIFEST.md` lists the hashes. Do not edit the four files if you want
new records to carry the same hash.

```bash
bash build.sh
GMM_DATA=/path/to/data python run.py --stage dev --dataset shuttle_z --K 64 --seed 0 --threads 8 \
    --out out/shuttle.jsonl --arms 'eem:T=2+eem:T=5+em_km:max=300'
```

`docs/DATA.md` says how each dataset is obtained and where `datasets.py` expects it.

## Arms

| Arm | Meaning |
|---|---|
| `eem:T=5` | The method with 5 passes. Options: `rev=1` size rule, `rev=0` no revival, `closing=0` no closing step, and the ablation options of `jobs/final_ablate_*.sh` |
| `em_km:max=300` | Exact EM from ten Lloyd iterations of k-means; the record's curve holds every iteration. `pp=1`: k-means++ seeding |
| `A:ep=2,max=5` | e-means for 2 passes (FAISS), then up to 5 EM iterations |
| `B` | k-means and EM on a subsample of 256 rows per component, then one full EM iteration |
| `oem:T=5,bf=30,kappa=0.6` | Online EM, batch n/30, step exponent 0.6; `tau=0.1` adds the size rule (control arm) |
| `iem:T=5,M=30` | Incremental EM with 30 blocks |
| `semvr:T=4,bf=100,rho=0.1` | Variance-reduced stochastic EM |

## From records to tables

```bash
cd research
python final_analysis.py ../results/final.jsonl.gz --md ../out/tables.md --paper ../out \
    --abl ../results/ablations.jsonl.gz --rows ../results/heldout_rows_summary.jsonl.gz --timing ../results/timing.jsonl.gz
python fixcheck_compare.py ../results/final.jsonl.gz ../results/corrected_rerun.jsonl.gz --paper ../out
```

This writes `out/tables.md` (the same as `results/tables.md`), the LaTeX tables and the figures of the paper under
`out/tables` and `out/figures`, and every number quoted in the text as `out/numbers.tex`.

| File | Content |
|---|---|
| `final_analysis.py` | References, paired statistics, Holm adjustment, the reach criterion, the across-dataset test |
| `final_paper.py` | Tables, numbers and figures |
| `fixcheck_compare.py` | The corrected engine against the frozen records |
| `repro_check.py` | The rerun of the development cells against the runs made before the freeze |
| `rows_summary.py` | Per-row summaries of held-out likelihoods (medians, rows below -1000 nats) |
| `props_check.py` | A numerical check of each proposition of the paper |
| `sk_time.py` | Seconds per iteration of scikit-learn's `GaussianMixture` against the kernel |
| `make_holdout.py`, `make_sift950k.py`, `make_zipf.py` | Preparation of the held-out datasets, of the SIFT split and of the synthetic mixtures |

## Job scripts and records

| Scripts in `jobs/` | Records |
|---|---|
| `final_*.sh`, `final2_*`, `final3_*` (with `sched.sh`) | `results/final.jsonl.gz` |
| `final_ablate_*.sh` | `results/ablations.jsonl.gz` |
| `timing6_*.sh` | `results/timing.jsonl.gz` |
| `fixcheck.sh`, `fixcheck_*.jobs` | `results/corrected_rerun.jsonl.gz` |
| `grid_dev*.sh` | the development grids in `results/development/` |

The other runs of `results/development/` were started by one-off scripts that are not published; each record states
the arm, its options and the seed (`arm`, `opts`, `seed`), which is what such a script held.

The scripts are kept as they ran, with the directory layout of the two machines (`host_a`, `host_b`); they need their
paths adapted to run elsewhere. Read a job script before running it: the scripts write under `$HOME/gmm-em`.

What the research code writes besides the output file you name: `run.py` also writes the per-row held-out values of
every run to a directory next to the output file, named after it with the suffix `_rows`; the build scripts write
`libgmmk.so` next to the sources; Matplotlib writes its cache where `MPLCONFIGDIR` points. `run.py` takes the dataset
name from its command line and uses it in file names, so pass only names of your own datasets.

Every new record stores the name of the machine in its field `host`. Replace it before you publish records (the
published records use `host_a` and `host_b`). `sk_time.py` takes the label from the environment variable
`GMM_HOST_LABEL` when it is set.

## The two corrections

`variants/fix1_kernel.patch` and `variants/fix1_pairing.patch` correct the two defects described in the paper's
appendix and in `docs/protocol.md` (Section 12, item 8). Apply them to a copy of this directory (`patch -p1`) and run
`build.sh`; records then carry the hash `b7f17e9582fb34fe`.
