# Run records

One JSON object per line, one line per run, gzip-compressed.

| File | Runs | Content |
|---|---|---|
| `final.jsonl.gz` | 5,090 | The final campaign: 11 held-out and 12 development combinations of dataset and K, every arm |
| `ablations.jsonl.gz` | 1,380 | Ablations of the method on six development combinations, 2 and 10 passes |
| `timing.jsonl.gz` | 176 | Wall-clock runs, one process at a time |
| `corrected_rerun.jsonl.gz` | 438 | The method at 2, 5 and 10 passes with the two corrections of `research/variants/` |
| `heldout_rows_summary.jsonl.gz` | 4,906 | Per run of the final campaign: median, mean, minimum of the held-out rows' log-likelihoods and the number below -1000 nats |
| `tables.md` | | The method at every budget, the alternatives at 2, 5 and 10 passes, per-seed pass counts (generated) |
| `headline_tests.csv` | | Every headline comparison: mean paired difference, standard error, 95% interval, both p-values, raw and Holm-adjusted (generated) |
| `development/` | | Runs made while the method was designed, by earlier states of the code; kept for the history of the method |

## Fields of a run record

| Field | Meaning |
|---|---|
| `dataset`, `K`, `seed`, `spec` | The run: dataset as `research/datasets.py` names it, number of components, seed, arm with its options |
| `code` | Hash of the four engine files (`research/MANIFEST.md`) |
| `passes_total` | Passes over the training rows, initialization included (`passes_engine` counted by the kernel, `passes_extra` for passes made outside it) |
| `curve` | Evaluation points. Each has `tag` (`final`, or `em12` for EM iteration 12), `passes`, `test_ll` (mean log-likelihood per held-out row), `trainsub_ll` (the same on a fixed 100,000-row subsample of the training rows), and diagnostics |
| `result` | Arm-specific: number of updates, number of moves (`n_splits`), batch size, peak step |
| `n`, `n_test`, `d`, `reg` | Training rows, held-out rows, dimension, variance floor |
| `secs_estep`, `secs_per_pass`, `secs_wall`, `load_before`, `load_after` | Timings and the host's load average; only the timing runs are clean |
| `host`, `threads`, `stage` | Machine (`host_a` or `host_b`), threads, campaign stage. The records of a file are in the order in which the runs were made; the date and hour of a run are not published |

Log-likelihoods are in nats per row, on data centered and scaled by one global scalar to unit average variance.

```python
import gzip, json
runs = [json.loads(line) for line in gzip.open("results/final.jsonl.gz", "rt")]
r = next(r for r in runs if r["dataset"] == "glove1m" and r["K"] == 1024 and r["seed"] == 0 and r["spec"] == "eem:T=5")
print(r["passes_total"], [c["test_ll"] for c in r["curve"] if c["tag"] == "final"])
```
