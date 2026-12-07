"""Per-row summaries of the held-out log-likelihoods saved next to the run records.

  python rows_summary.py RUNS_DIR OUT.jsonl

For every record of RUNS_DIR/*.jsonl and each of its saved evaluation points that matters (the end of the run and,
for exact EM, the point where scikit-learn's rule stops), one JSON line: key, tag, mean, median, 1st percentile,
minimum, and the number of rows below -1000 nats. Needed where held-out means are decided by one or two rows
(data with one-hot columns): protocol.md, Section 7.
"""
import glob, json, os, sys

import numpy as np

src, out = sys.argv[1], sys.argv[2]
done = set()
if os.path.exists(out):
    for line in open(out):
        try:
            j = json.loads(line)
            done.add((j["key"], j["tag"]))
        except Exception:
            pass
with open(out, "a") as fo:
    for f in sorted(glob.glob(os.path.join(src, "*.jsonl"))):
        rows_dir = os.path.splitext(f)[0] + "_rows"
        for line in open(f):
            try:
                r = json.loads(line)
            except Exception:
                continue
            key = r["key"]
            tags = ["final"] + [c["tag"] for c in r["curve"] if c.get("stop_1e3")]
            if all((key, t) in done for t in tags):
                continue
            safe = key.replace("|", "__").replace(":", "-").replace(",", "_").replace("=", "")
            if os.sep in safe or "/" in safe or "\\" in safe or safe.startswith(".") or ".." in safe:
                continue                               # a key that would name a file outside rows_dir is not one of ours
            path = os.path.join(rows_dir, safe + ".npz")
            if not os.path.exists(path):
                continue
            z = np.load(path)
            for t in tags:
                if t not in z.files or (key, t) in done:
                    continue
                v = z[t].astype(np.float64)
                fo.write(json.dumps(dict(key=key, dataset=r["dataset"], K=r["K"], seed=r["seed"], spec=r["spec"], tag=t,
                                         n=int(len(v)), mean=float(v.mean()), median=float(np.median(v)),
                                         p01=float(np.percentile(v, 1)), min=float(v.min()),
                                         below_m1000=int((v < -1000).sum()))) + "\n")
