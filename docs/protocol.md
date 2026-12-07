# Protocol: few-pass EM for Gaussian mixtures, stage-1 gate

> Paths in this document are those of the development repository. In this repository `code/` is `research/`, the records of a directory `results/NAME/` or `runs/NAME` are one file under `results/` (see `results/README.md`), and the tests are in `tests/`. The gate report, the manuscript sources and the working files that the text mentions are not published here. A few sentences that recorded internal communication were replaced by neutral statements of the same facts; no rule of the protocol is changed.

**Status: FROZEN after the method description (version 3) and two ablations (freed component's mass, check period) had been checked. The freeze is the git commit that carries this sentence; the code is the tree of that commit (hash of the four engine files in every record: `25d6431aff55f591`; the string first printed here, `c25310220f6d2d4b`, was the hash of `gmm.py` alone, see Section 12, item 4). No held-out dataset had been run with any arm before this commit.** Everything chosen before the freeze is development and is labelled so below. Changes after the freeze are listed in Section 12.

Three additions were agreed at the freeze, before any held-out run: a k-means++ start for the EM reference on every dataset, a method arm without the closing step, and DEEP 10M for scale. A fourth was added in the same commit so that the comparisons can be tested for statistical significance: ten seeds instead of five for the main arms (Section 6), with the tests of Section 8 fixed here.

## 1. Question and decision rule (fixed before the first experiment)

Does a tuning-free recipe reach the quality of exact EM in a small number of passes over the data?

- **Stop:** the method takes more than roughly one third of the passes of exact EM, or one of the cheap baselines (A, B) or the strongest existing few-pass method is within noise of it when given the same number of passes.
- **Strong:** the method takes at most a fifth of the passes of exact EM run to convergence and is clearly ahead of the cheap baselines and of the strongest existing few-pass method, on the embedding datasets and on one classical benchmark or more, with nothing retuned.
- **In between:** report it as such, with the cheapest experiment that would decide.

The gate is decided on passes. Seconds are reported next to it as passes x seconds per pass.

## 2. The method arm (frozen)

`method.pdf`, version 3. Diagonal covariance. e-means' batch and step laws with K in place of k, cosine schedule, running statistics (N, S, Q), closing M-step over the last pass. Revival: likelihood net-gain rule (exact removal cost, warm-up correction of the running statistics, shrinkage 16 pseudo-points, minimum age 5 updates, minimum half 8 effective points); a move during the last pass shares the donor's closing sums between its two halves. The only input is the number of passes T. Code: `code/gmm.py` (`stream_em`, `NetGain`), `code/gmmk.cpp`, arm `eem` in `code/run.py`; every record stores a hash of these files.

Decisions before the freeze: net-gain revival is the default; the reference for "on par" is EM at scikit-learn's stop, with EM at 300 iterations reported next to it.

What was chosen on development data (Section 5 lists the data): the three net-gain constants (on SIFT, MSD, Corel, Zipf); removing the 200-nat cap on the removal cost, the warm-up correction that stops bursts of moves, and the treatment of moves in the last pass (today, after KDD, Shuttle and PCA-16 exposed defects; working notes, not published). The batch law, step law, schedule and check period are e-means' and were not changed.

## 3. Arms

Every arm of a seed starts from the same K random training rows and runs through the same E-step kernel. T is the number of passes.

| Arm | Spec in `run.py` | Budgets |
|---|---|---|
| Exact EM after k-means (reference) | `em_km:max=300`: 10 Lloyd passes, then EM to tol 1e-5 or 300 iterations. The value at scikit-learn's stop (change below 1e-3, or iteration 100) is read off the same run | to its end |
| Method | `eem:T=..` | T = 1, 2, 3, 5, 10, 15, 20 |
| Method with e-means' mass rule (the unchanged transplant) | `eem:T=..,rev=1` | 2, 3, 5, 10 |
| Method without revival | `eem:T=..,rev=0` | 2, 5, 10 |
| Method without the closing step (returns the running estimate) | `eem:T=..,closing=0` | 2, 5, 10 |
| Exact EM after k-means++ and k-means (scikit-learn's default start) | `em_km:max=300,pp=1`: scikit-learn's `kmeans_plusplus` rows instead of the seed's random rows, then as the reference. Charged 2 + floor(log K) passes for the seeding (that many candidate centres are compared with every row for each of K centres) | to its end |
| Cheap baseline A | `A:ep=2,max=5`: e-means for 2 passes, mixture from its final assignment, then 0-5 EM steps | 2 + j |
| Cheap baseline B | `B`: k-means + EM (tol 1e-3, cap 100) on 256 points per component, then one full EM step | as it comes |
| Online EM, published setting | `oem:T=..,bf=10,kappa=0.6`: batch n/10, step t^-0.6 (Nguyen, Forbes and McLachlan 2020) | 2, 5, 10 |
| Online EM, best development setting | `oem:T=..,bf=30,kappa=0.6` (best of batch n/10, n/30, n/100, n/300 x exponent 0.6, 0.8, 1.0 on SIFT K=1024, seed 0) | 2, 3, 5, 10 |
| Incremental EM, best development setting | `iem:T=..,M=30` (best of 30 and 300 blocks) | 2, 5 |
| Variance-reduced stochastic EM | `semvr:T=4,bf=100,rho=0.1` (unstable at all three settings tried in development; kept so the failure is on record) | 4 |
| Control: online EM plus e-means' mass revival | `oem:T=..,bf=100,kappa=0.6,tau=0.1`. Not an existing method: revival is our ingredient | 2, 5, 10 |

K = 4096 cells run a reduced set: `em_km:max=100`, `A:ep=2,max=5`, `eem` at T = 2, 5, 10 with net-gain and with the mass rule; 3 seeds.

DEEP 10M runs: `eem` at T = 1, 2, 3, 5, 10; the mass rule and the best online EM setting at T = 2, 5, 10; `A:ep=2,max=5`; `em_km:max=100` and `em_km:max=100,pp=1`; 3 seeds.

**Main arms** (ten seeds, Section 6): the method at all seven budgets, both EM references (`em_km:max=300` with and without `pp=1`), baseline A, the best online EM setting and the mass rule at T = 2, 5, 10.

## 4. Baseline table

| Baseline | Sense in which it is state of the art | What it changes relative to plain EM | Source, version | How it was verified |
|---|---|---|---|---|
| Exact EM, scikit-learn semantics | Fewest passes: this is what every fast implementation computes | Nothing | Our `exact_em`; scikit-learn 1.9.1 as the check | `tests/test_core.py`: same iteration count as `GaussianMixture` (diag) from identical starts, lower bound within 1e-7, means within 1e-5, variances within 1e-4 relative. Kernel: C++ against NumPy to 3e-15 on six shapes; identical for 1 and 8 threads. Per iteration it is 17-25x faster than scikit-learn's own |
| Exact EM, converged reference | Same | Nothing | Same run, tol 1e-5 or 300 iterations | Same |
| Online EM (Cappé and Moulines 2009; mini-batch form of Nguyen et al. 2020, arXiv:1902.03335; code hiendn/StoEMMIX at 565485c, read) | Closest published few-pass method | Passes | Our `stream_em` with their step and batch | Not reproduced against their published numbers: their experiments are full covariance at K <= 14. Their code was read (it blends raw batch sums, as ours does). It shares `stream_em` with the method, whose hard-assignment mode is checked against e-means |
| Incremental EM (Neal and Hinton 1998; Hughes and Sudderth 2013; bnpy at ffc2242, read) | Few-pass | Passes | Our `incremental_em` | Not reproduced against published numbers (theirs are full covariance, K = 100, 200 passes). No check of its own beyond the shared E-step |
| sEM-vr (Chen et al. 2018) | Few-pass, variance reduced | Passes. Charged 2 passes per outer epoch (one full pass, one mini-batch epoch); the second E-step per batch at the snapshot is not charged, as it could be cached | Our `semvr` from the paper's Section 3.1 | Not reproducible at this scale: the paper's only GMM experiment has 2 components and one unknown parameter |
| Cheap baseline A | Needs no new algorithm | Passes spent on initialisation | `faiss.contrib.e_means.NumpyEmeans` (faiss-cpu 1.16.0), then our `exact_em` | Our hard-assignment mode reproduces the library's centroids to 8e-7 with identical split counts |
| Cheap baseline B | Needs no new algorithm | Cost per pass (subsample) | Our code | None beyond the EM check |
| Flash-GMM (IBM/Flash-GMM at 375d857; arXiv:2606.10896) | Fastest implementation (GPU) | Seconds per pass only | Read, not run | Code audit: exact full-batch EM; "streaming" sums exact statistics over chunks; no mini-batch or online mode |
| Turbo-GMM (mominabbass/turbo-gmm at 7dfe42e; arXiv:2611.02449) | Fastest implementation (GPU) for small K x d | Seconds per pass only | Read, not run | Same audit; the paper calls pass reduction orthogonal (its Section 6) |
| cuVS GMM (NVIDIA/cuvs v26.10.00) | Maintained GPU library | Seconds per pass only | Read, not run | Same audit: scikit-learn defaults (tol 1e-3, 100 iterations), exact EM over tiles |

The state-of-the-art list was re-checked before the freeze: no new few-pass or mini-batch GMM method was found; an "e-GMM" repository existed and is no longer reachable.

**Not run in this stage:** the GPU implementations. Their pass counts are those of exact EM, which is in the grid; the seconds comparison on a shared kernel is left for after the gate (decision 5). The report must say this.

## 5. Datasets

Preprocessing, identical for every arm (`code/datasets.py`): subtract the training mean, divide by one global scalar so that the mean per-dimension variance is 1. Integer-valued SIFT gets uniform noise in [0, 1) first (`:dq`). Variance floor 1e-6, added (scikit-learn's `reg_covar`), on the scaled data.

Held-out rows: a random 50,000-row hold-out for the embedding sets (`code/make_holdout.py`, `make_sift950k.py`), because the e-means test rows are not exchangeable with the training rows; the existing 10,000-row hold-outs for the others.

| Dataset | n train / test | d | K | Label | Setting follows |
|---|---|---|---|---|---|
| SIFT 1M, dequantised (`sift950k:dq`) | 950,000 / 50,000 | 128 | 1024, 256, 4096 | development | Flash-GMM (K = 1024 headline) |
| SIFT PCA-16 (`sift950k:dq:pca16`; development runs used `sift1m:dq:pca16` with the e-means test rows) | 950,000 / 50,000 | 16 | 1024 | development | probe of real overlap between components |
| MSD (`msd_z`) | 495,129 / 10,000 | 90 | 256 | development | Hosseini and Sra, Lucic et al. used this data |
| Corel (`corel_z`) | 47,836 / 10,000 | 16 | 64 | development | Hosseini and Sra used Corel features |
| Synthetic uneven mixtures (`zipf32`, `zipf32b`) | 500,000 / 50,000 | 32 | 256 | development | known true model |
| Covertype, KDD Cup 99, US Census 1990 (`covtype_z`, `kdd_z`, `census_z`) | 561,012; 1,054,974; 1,978,492 / 10,000 | 54; 122; 68 | 256 | development (first run today, before any change; the two fixes of Section 2 followed) | uneven component sizes |
| Shuttle (`shuttle_z`) | 38,000 / 10,000 | 9 | 64 | development | uneven component sizes |
| **DEEP 1M** (`deep950k`) | 950,000 / 50,000 | 96 | 1024, 256, 4096 | **held-out** | e-means suite |
| **DEEP 10M** (`deep9950k`: the 10M file with 50,000 random rows held out) | 9,950,000 / 50,000 | 96 | 1024 | **held-out** | scale (Flash-GMM and Turbo-GMM report 10M-row runs) |
| **GloVe-100**, rows scaled to unit length (`glove1m`) | 1,133,514 / 50,000 | 100 | 1024, 256 | **held-out** | Flash-GMM |
| **MNIST, PCA to 50** (`mnist_255:pca50`) | 50,000 / 10,000 | 50 | 100 | **held-out** | Hughes and Sudderth (K = 100) |
| **MSD, PCA to 25** (`msd_z:pca25`) | 495,129 / 10,000 | 25 | 50 | **held-out setting** of a development dataset | Lucic et al. (25 components, K = 50) |
| **HIGGS** (`higgs_z`; the 98k OpenML subsample, 28 features) | 78,024 / 10,000 | 28 | 150 | **held-out** | Lucic et al. used K = 150, but on 11M rows reduced to 2 dimensions; this is not their setting |
| **SensIT** (`sensit_z`) | 78,500 / 10,000 | 100 | 100 | **held-out** | none (extra) |
| **Household power** (`power_z`) | 1,886,698 / 10,000 | 7 | 256 | **held-out** | none (extra; low dimension, uneven) |

The papers behind the classical benchmarks used full covariances at K <= 150; here everything is diagonal (decision 4), so values are not comparable to their published likelihoods. Held-out data has not been run with any arm before the freeze.

## 6. Seeds

Seeds 0-4 for every arm. Seeds 5-9 as well for the main arms of Section 3, on every dataset, development and held-out. K = 4096 and DEEP 10M: seeds 0-2 only. The seed fixes the initial rows, shared by every arm (the k-means++ arm draws its own rows from the same seed), and the order of the data in stochastic arms.

The development cells are rerun in full with the frozen code, seeds 0-4 included, so that every record of the final campaign carries one code hash. Baseline arms must reproduce the development grid of the afternoon (`results/grid_dev`) exactly; any difference is reported.

## 7. Metric and pass accounting

- Primary: mean log-likelihood per held-out row, in the scaled units of Section 5. Also the same on a fixed 100,000-row training subsample. Statistics and likelihoods are float64.
- A pass = n training rows evaluated against all K components, counted by the engine. Counted for every arm: k-means or e-means initialisation passes, EM iterations, and any closing step that reads the data. The method's closing step reads nothing. Exact EM is reported with and without its 10 initialisation passes.
- Each run also records: the smallest variance, the number of variances at the floor, the number of components with weight below 0.1/K and below 0.001/K, and the share of rows whose largest responsibility exceeds 0.99.
- Held-out means can be decided by one or two rows on data with one-hot columns (seen on KDD). The median over held-out rows and the number of rows below -1000 are reported next to the mean, for every arm.

## 8. Headline numbers

For each dataset and K, medians and ranges over seeds of:
1. Passes of the method to reach the conventional reference's held-out value: the smallest T in {1, 2, 3, 5, 10, 15, 20} whose held-out mean is at least the reference's, per seed; "above 20" otherwise. The same against the converged reference.
2. Gap to the converged reference at T = 2, 3, 5 (and 10), for the method and for every other arm at the nearest budget.
3. Paired differences between the method and each alternative at equal passes. "Within noise" means the mean paired difference over seeds is smaller than twice its standard error.
4. The pass saving: conventional-reference passes (with and without initialisation) divided by item 1.

**Significance (fixed at the freeze).** The unit is the seed; every comparison is paired within a seed (same initial rows).
- Per dataset and budget, method minus alternative: mean paired difference, its standard error, a 95% interval from the t distribution, and two-sided p-values from the paired t-test and from the exact Wilcoxon signed-rank test. With ten seeds the signed-rank test can reach p = 0.002; with five it cannot go below 0.0625, so five-seed arms get the t-test only and are labelled so.
- "The method reaches the reference at T passes" is claimed for a dataset when the one-sided 95% lower bound of (method at T minus reference) is above -0.01 nats per row, a margin set here as "practically equal": 0.01 nats is a 1% change in the per-row likelihood ratio, and it is below the seed-to-seed standard deviation of exact EM's held-out value on every development cell except SIFT PCA-16 (0.001 to 0.003), where the plain difference is what should be read. The plain per-seed count of item 1 is reported next to it.
- Across datasets (one value per dataset = mean over seeds): the Wilcoxon signed-rank test of method against each alternative at equal passes, over the held-out datasets alone and over all datasets.
- The headline comparisons are: method at T = 2, 5, 10 against (a) the reference at scikit-learn's stop, (b) baseline A at equal passes, (c) the best online EM setting at equal passes, (d) the mass rule at equal passes. p-values within this family are Holm-adjusted per dataset; everything else is descriptive.
- Held-out and training-subsample values are both tested; the held-out value is primary. Where held-out means are decided by one or two rows (item on one-hot data in Section 7), the test is run on the training subsample and this is said.

## 9. Seconds

Reported separately (working notes, not published and a rerun with the frozen code): one process at a time, 8 threads, nice 10, nothing else of ours on the host, load recorded. Fit seconds exclude evaluation. Seconds from the grid itself are not clean (several processes per host) and are not used.

## 10. Execution

host A and host B, at most 32 threads per host (4 processes x 8 threads), nice 10, BLAS threads 1. One JSON line per (dataset, K, seed, arm), append-only; a rerun skips keys that are present. Per-row held-out values are saved next to each file.

Final campaign: `code/jobs/final_host_a.sh`, `code/jobs/final_host_b.sh`, code directory `code_frozen3` on both hosts, output `runs/final`, stage label `heldout` or `dev` in every record. Order:

| Host | Queue |
|---|---|
| host A | held-out cells, seeds 0-4, all arms; DEEP 1M at K = 4096; development cells, seeds 0-4, all arms; SIFT at K = 4096; seeds 5-9, main arms, held-out cells and Covertype |
| host B | DEEP 10M (3 seeds); seeds 5-9, main arms, the other development cells |

Expected run time, stated before launch (from the afternoon's development grid: 80 minutes on host A for 11 cells x 5 seeds at a host load of 33-74): host A about 8-9 hours, host B about 6-8 hours. DEEP 10M was not timed beforehand; from the 950k timings it should take 20-40 seconds per pass, about 290 passes per seed.

The earlier development runs (`code/jobs/grid_dev_*.sh`, `results/grid_dev`, `results/grid3`) are kept as development history and are not used for the final tables.

## 11. What the report must state plainly

- Which conclusions rest on held-out data and which on development data.
- That the GPU baselines were read and not run.
- Every arm that failed or diverged.
- The regimes: near one-hot responsibilities (embedding sets at K = 1024) against real overlap (PCA-16, small K).

## 12. Changes after the freeze

1. **(before any result of the final campaign was read): ablation runs added.** `code/jobs/final_ablate_host_a.sh`, output `runs/final_abl`, stage `ablation`. Six development cells (SIFT K = 1024, MSD, Covertype, synthetic uneven, SIFT PCA-16, Shuttle), seeds 0-4, T = 2 and 10: each constant of the rule moved both ways (warm-up correction off, no moves in the last pass, shrinkage 0 and 64, minimum age 1 and 20, minimum half 2 and 32, check period 1, 2, 10, 20, freed mass merged or shared), the batch divided and multiplied by 4, the peak step divided by 2 and by 4 (or doubled where it is below 0.5), the closing step off, the mass rule, no revival, and a k-means++ start for the method. Development data only; descriptive (no headline claim rests on it). Runs on host A after the campaign's queue, same limits.
3. **EM capped at 100 iterations for seeds 5-9; new launcher.** Read before this change: the first complete held-out cell (GloVe, K = 1024, seeds 0-3). Its two EM arms (`em_km:max=300` with and without `pp=1`) took 75 of the 105 minutes of each job, because EM does not meet tolerance 1e-5 within 300 iterations on the embedding sets. For seeds 5-9 both arms are run as `em_km:max=100`: the value at scikit-learn's stop, which is the reference of the gate, is the same run up to iteration 100 and is unaffected; "EM at its end" is reported from seeds 0-4 only. Nothing else in the arm sets changed. The queues are run by `code/jobs/final2_*.sh` through `code/jobs/sched.sh` (same order, at most four of our processes per host, jobs already running left to finish).
4. **correction of the hash quoted in the status paragraph.** The status paragraph gives `c25310220f6d2d4b`. That is the SHA-256 prefix of `gmm.py` alone. The hash stored in every record is computed over the four engine files together (`code_hash` in `run.py`) and is `25d6431aff55f591`; all records of the final campaign carry it, and it matches the files of the freeze commit (`gmm.py` c25310220f6d2d4b, `run.py` ad3df5105cbb54f7, `datasets.py` 4f8950aed1a6ddcf, `gmmk.cpp` fefdc01a822b5e12). Nothing was rerun; only the quoted string was wrong.
5. **reproduction check of the development rerun (Section 6).** `code/repro_check.py results/final results/grid_dev results/grid3`. The method's arms reproduce the afternoon's version-3 runs to the last digit (385 of 385 records). Baseline arms reproduce the afternoon grid to the last digit in every cell that ran on the same host both times. Two cells ran on host B in the afternoon and on host A in the final campaign: SIFT PCA-16 (differences up to 1e-13 for the few-pass baselines, 5e-4 for EM at its end, 0.015 for the method's arms with the mass rule or without revival) and SIFT at K = 4096 (0.04 for EM, 0.11 for baseline A). Results depend on the processor in the last bits, and long runs amplify that; all arms of one seed always run on one host, so paired comparisons are unaffected.
6. **One-hot datasets.** As Section 7 and Section 8 prescribe, tables use the training subsample for Covertype, KDD and Census; per-row summaries of the held-out rows are in `results/final_rows_summary.jsonl` (made by `code/rows_summary.py`).
7. **queue rebalanced.** host A finished its queue while host B had 34 development jobs of seeds 5-9 not yet started. KDD, Census and MSD (seeds 6-9) moved to host A (`code/jobs/final3_host_a.sh`, after the ablations); the synthetic sets, Shuttle and Corel stay on host B (`final3_host_b.sh`). Same arms, same code. The clean timing run on host A follows automatically.
2. **Run time.** The estimates of Section 10 were too low. Measured in the first 15 minutes: the method's passes on DEEP 10M take about 150 seconds with three such processes on host B (estimate: 20-40), and a held-out embedding cell with all arms takes about 75 minutes per seed on host A. Nothing was changed in the queue.

8. **corrections of the analysis after the campaign; two defects in the frozen engine.** The analysis was checked against this protocol, and the code against the description of the method. No run was changed. What was corrected, all in `code/final_analysis.py` and `code/final_paper.py` (not part of the record hash):
   - *Across-dataset test (Section 8).* It had been computed with one value per dataset-K cell. It now uses one value per dataset, as Section 8 says: cells that share rows (several K, a PCA projection of the same rows, DEEP with one and with ten million rows) are averaged. Held-out: 7 datasets; all: 15.
   - *Median of the per-seed pass counts.* With an even number of seeds the smaller of the two middle values had been taken; it is now the larger. This changes MSD at K = 256 from 15 to 20 passes, and three entries of the comparison with k-means++-started EM (HIGGS 10 to 15, MSD 5 to 15, Corel 2 to 5).
   - *Pass saving (Section 8, item 4).* It had been the median EM passes divided by the median pass count. It is now the median over seeds of the per-seed ratio (the smaller middle value). Held-out range: 14x to 55x (before: 17x to 55x).
   - *Baseline B.* The method's budget is matched to B's passes within each seed, not to B's median passes.
   - *Figure of likelihood against passes.* EM curves use all seeds up to the last iteration all of them reach, and the 300-iteration seeds beyond it; before, only the 300-iteration seeds.
   - *Item 6 above, restated.* Sections 7 and 8 prescribe the training subsample for the tests where held-out means are decided by one or two rows. Using it for the tables of all three one-hot datasets, Covertype included (where EM and the method have no such row in seeds 0-4), is a reporting decision taken after the freeze.
   - *Reach criterion.* The one-sided bound is pointwise per budget; the smallest budget that meets it is reported without correction for the search over seven budgets. Stated in the paper.
   - *Evaluation passes.* Evaluations for reporting (held-out rows, the training subsample) are not counted as passes of any arm; Section 7 did not say so explicitly.

   Two defects in the frozen engine, both in the net-gain rule, were found and confirmed:
   - `gmmk.cpp`, removal cost, dense accumulation path: when a row's largest responsibility is between 1e-6 and 0.05, the cost term of that component is added twice (once by the polynomial branch, once by the exact branch). The sparse path, used when fewer than a sixth of a block's responsibilities are non-zero, is correct. Check: one row, 32 identical components: 0.000997 instead of 0.000499.
   - `gmm.py`, `NetGain.check`: when the cheapest removal candidate is itself the best remaining donor, the pairing loop stops if there is no second donor, or if the second donor's gain does not exceed the candidate's cost, although a later candidate could still be paired with the best donor.

   The frozen files and all records are unchanged; the paper describes the pairing as implemented. The corrected engine is the frozen one with `code/variants/fix1_kernel.patch` and `code/variants/fix1_pairing.patch` applied. **Fix-check run** (stage `fixcheck`, output `runs/fixcheck_KP`): the method at T = 2, 5, 10 with the corrected engine, on every cell, on the host that produced the frozen record of the same cell and seed (host A: seeds 0-4, three seeds at K = 4096; host B: DEEP 10M, three seeds, and seeds 5-9 of the development cells that ran there). Compared with the frozen records by `code/fixcheck_compare.py`. **Result (438 runs, code hash of the corrected engine `b7f17e9582fb34fe`):** 404 runs are identical to the frozen records to the last digit, in both likelihoods and in the number of moves, including every run on the embedding datasets (GloVe, DEEP with one and ten million rows, SIFT, K up to 4096). The 34 runs that differ are on Household power (15), KDD (15) and Shuttle (4). Largest mean difference, corrected minus frozen: +0.047 ± 0.071 nats (Household power, T = 2); KDD: within ± 0.04 ± 0.04 on the training subsample; Shuttle: below 0.001. The comparison "at least EM's value at the conventional stop" changes in 0 of 438 runs. The tables of the paper stay those of the frozen code; the comparison per dataset is in the technical report (`docs/technical_report.pdf`; records in `results/corrected_rerun.jsonl.gz`).
