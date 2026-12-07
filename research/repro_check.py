"""Do the arms of the final campaign reproduce the development grids (protocol.md, Section 6)?

  python repro_check.py results/final results/grid_dev results/grid3

For every (dataset, K, seed, arm spec) present in the final records and in an earlier grid, compares the held-out
and training-subsample log-likelihood at the end of the run. Baseline arms are expected to be identical (same
code paths); the method's arms are compared with the version-3 rerun of the afternoon (results/grid3).
"""
import glob, json, os, sys
from collections import defaultdict


def load(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        for line in open(f):
            try:
                r = json.loads(line)
            except Exception:
                continue
            c = r["curve"][-1]
            out[r["key"]] = (c["test_ll"], c.get("trainsub_ll"), r["arm"], r["dataset"], r["K"], r.get("code"))
    return out


fin = load(sys.argv[1])
for old_dir in sys.argv[2:]:
    old = load(old_dir)
    stat = defaultdict(lambda: [0, 0, 0.0, []])
    for k, v in fin.items():
        if k not in old:
            continue
        o = old[k]
        d = max(abs(v[0] - o[0]), abs((v[1] or 0) - (o[1] or 0)))
        s = stat[(v[3], v[4], v[2])]
        s[0] += 1
        s[1] += d == 0
        s[2] = max(s[2], d)
        if d > 0:
            s[3].append(k.split("|")[-1])
    print("== against %s: %d common keys" % (old_dir, sum(s[0] for s in stat.values())))
    for (ds, K, arm), (n, same, mx, bad) in sorted(stat.items()):
        if same != n:
            print("  %-22s K=%-5d %-6s identical %d of %d, largest difference %.3g  (%s)" % (ds, K, arm, same, n, mx, ", ".join(sorted(set(bad))[:6])))
    tot = sum(s[0] for s in stat.values())
    ok = sum(s[1] for s in stat.values())
    print("  identical to the last digit: %d of %d" % (ok, tot))
