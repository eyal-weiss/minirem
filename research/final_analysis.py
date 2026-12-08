"""Tables, numbers and figures from the final campaign's records (protocol.md, Section 8).

  python final_analysis.py results/final [--paper paper] [--md report_tables.md]

Reads every *.jsonl under the source directory (one JSON line per run). Writes, when --paper is given,
paper/numbers.tex (macros \res{key}), paper/tables/*.tex and paper/figures/*.pdf; when --md is given, the same
tables as Markdown for report.md. All comparisons are paired within a seed.
"""
import glob, json, math, os, sys
from collections import defaultdict

import numpy as np
from scipy import stats

# (dataset, K): (label, display name, group)
CELLS = {
    ("glove1m", 1024): ("held-out", "GloVe-100", "emb"), ("glove1m", 256): ("held-out", "GloVe-100", "emb"),
    ("deep950k", 1024): ("held-out", "DEEP 1M", "emb"), ("deep950k", 256): ("held-out", "DEEP 1M", "emb"),
    ("deep950k", 4096): ("held-out", "DEEP 1M", "emb"), ("deep9950k", 1024): ("held-out", "DEEP 10M", "emb"),
    ("mnist_255:pca50", 100): ("held-out", "MNIST, PCA-50", "tab"), ("msd_z:pca25", 50): ("held-out", "MSD, PCA-25", "tab"),
    ("higgs_z", 150): ("held-out", "HIGGS (98k)", "tab"), ("sensit_z", 100): ("held-out", "SensIT", "tab"),
    ("power_z", 256): ("held-out", "Household power", "tab"),
    ("sift950k:dq", 1024): ("development", "SIFT 1M", "emb"), ("sift950k:dq", 256): ("development", "SIFT 1M", "emb"),
    ("sift950k:dq", 4096): ("development", "SIFT 1M", "emb"), ("sift950k:dq:pca16", 1024): ("development", "SIFT, PCA-16", "tab"),
    ("msd_z", 256): ("development", "MSD", "tab"), ("corel_z", 64): ("development", "Corel", "tab"),
    ("covtype_z", 256): ("development", "Covertype", "uneven"), ("kdd_z", 256): ("development", "KDD Cup 99", "uneven"),
    ("census_z", 256): ("development", "US Census 1990", "uneven"), ("shuttle_z", 64): ("development", "Shuttle", "uneven"),
    ("zipf32", 256): ("development", "Synthetic uneven", "uneven"), ("zipf32b", 256): ("development", "Synthetic uneven, overlapping", "uneven"),
}
ORDER = list(CELLS)
TS = [1, 2, 3, 5, 10, 15, 20]
FAM = {"method": "eem:T=%d", "mass": "eem:T=%d,rev=1", "norev": "eem:T=%d,rev=0", "noclose": "eem:T=%d,closing=0",
       "oem": "oem:T=%d,bf=30,kappa=0.6", "oem_pub": "oem:T=%d,bf=10,kappa=0.6", "iem": "iem:T=%d,M=30",
       "control": "oem:T=%d,bf=100,kappa=0.6,tau=0.1"}
FAMNAME = {"A": "A: e-means (2 passes) + EM steps", "oem": "Online EM, best development setting",
           "oem_pub": "Online EM, published setting", "iem": "Incremental EM", "mass": "Ours with the size rule",
           "norev": "Ours without revival", "noclose": "Ours without the closing step",
           "control": "Control: online EM + size rule"}
MARGIN = 0.01


def lines(src):
    """Lines of a record source: a directory of .jsonl or .jsonl.gz files, or one such file."""
    import gzip
    files = sorted(glob.glob(os.path.join(src, "*.jsonl")) + glob.glob(os.path.join(src, "*.jsonl.gz"))) if os.path.isdir(src) else [src]
    for f in files:
        with (gzip.open(f, "rt") if f.endswith(".gz") else open(f)) as fh:
            for line in fh:
                yield line


def load(src):
    cells = defaultdict(lambda: defaultdict(dict))
    n = 0
    if True:
        for line in lines(src):
            try:
                r = json.loads(line)
            except Exception:
                continue
            cells[(r["dataset"], r["K"])][r["spec"]][r["seed"]] = r
            n += 1
    return cells, n


def pt(r, tag):
    for c in r["curve"]:
        if c["tag"] == tag:
            return c
    return None


def references(C, pp=False):
    """seed -> stop/end passes and values of the EM reference (pp: the k-means++ start).

    Seeds 0-4 ran EM to 300 iterations, seeds 5-9 to 100 (protocol.md, Section 12): the value at the
    conventional stop comes from either; the end value only from the longest runs of the cell."""
    specs = [s for s in C if s.startswith("em_km") and (("pp=1" in s) == pp)]
    out = {}
    if not specs:
        return out
    cap = lambda s: int(s.split("max=")[1].split(",")[0]) if "max=" in s else 300
    top = max(cap(s) for s in specs)
    for spec in sorted(specs, key=cap):            # longer runs overwrite shorter ones of the same seed
        for s, r in C[spec].items():
            stop = next((c for c in r["curve"] if c.get("stop_1e3")), None)
            f = pt(r, "final")
            if stop is None or f is None:
                continue
            out[s] = dict(stopP=stop["passes"], stopTe=stop["test_ll"], stopTr=stop["trainsub_ll"],
                          iters=r["result"]["em_iters"], conv=bool(r["result"]["converged_tol"]))
            if cap(spec) == top:
                out[s].update(endP=f["passes"], endTe=f["test_ll"], endTr=f["trainsub_ll"])
    return out


def values(C):
    """(family, T) -> metric -> seed -> value at the end of the run."""
    val = defaultdict(lambda: defaultdict(dict))
    for name, pat in FAM.items():
        for T in TS:
            for s, r in C.get(pat % T, {}).items():
                f = pt(r, "final")
                val[(name, T)]["te"][s] = f["test_ll"]
                val[(name, T)]["tr"][s] = f["trainsub_ll"]
                val[(name, T)]["mv"][s] = r["result"].get("n_splits", 0)
                if name == "method":
                    e = pt(r, "ema")
                    if e is not None:
                        val[("running", T)]["te"][s] = e["test_ll"]
                        val[("running", T)]["tr"][s] = e["trainsub_ll"]
    aspec = next((s for s in C if s.startswith("A:")), None)
    if aspec:
        for s, r in C[aspec].items():
            for j in range(0, 6):
                c = pt(r, "em%d" % j)
                if c is not None and "trainsub_ll" in c:
                    val[("A", 2 + j)]["te"][s] = c["test_ll"]
                    val[("A", 2 + j)]["tr"][s] = c["trainsub_ll"]
    return val


def paired(a, b):
    """Statistics of a[s] - b[s] over common seeds."""
    ss = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in ss], dtype=float)
    n = len(d)
    out = dict(n=n, mean=float("nan"), se=float("nan"), lo=float("nan"), hi=float("nan"), lb1=float("nan"),
               pt=float("nan"), pw=float("nan"))
    if n == 0:
        return out
    out["mean"] = float(d.mean())
    if n < 2:
        return out
    se = float(d.std(ddof=1) / math.sqrt(n))
    out["se"] = se
    if se > 0 and math.isfinite(se):
        t2 = stats.t.ppf(0.975, n - 1)
        t1 = stats.t.ppf(0.95, n - 1)
        out.update(lo=out["mean"] - t2 * se, hi=out["mean"] + t2 * se, lb1=out["mean"] - t1 * se,
                   pt=float(2 * stats.t.sf(abs(out["mean"] / se), n - 1)))
        if n >= 6 and np.all(d != 0):
            try:
                out["pw"] = float(stats.wilcoxon(d, mode="exact").pvalue)
            except Exception:
                pass
    else:
        out.update(lo=out["mean"], hi=out["mean"], lb1=out["mean"], pt=(1.0 if out["mean"] == 0 else 0.0))
    return out


def holm(ps):
    """Holm-adjusted p-values (NaN kept)."""
    idx = [i for i, p in enumerate(ps) if math.isfinite(p)]
    m = len(idx)
    adj = [float("nan")] * len(ps)
    run = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: ps[i])):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def reach(val, ref, metric, which, fam="method"):
    """Passes of the method to reach a reference: per-seed counts and the interval criterion."""
    key = which + ("Te" if metric == "te" else "Tr")
    ref = {s: r for s, r in ref.items() if key in r}
    per = []
    for s in sorted(ref):
        hit = None
        for T in TS:
            v = val.get((fam, T), {}).get(metric, {})
            if s in v and v[s] >= ref[s][key]:
                hit = T
                break
        if any(s in val.get((fam, T), {}).get(metric, {}) for T in TS):
            per.append(hit)
    crit = None
    for T in TS:
        v = val.get((fam, T), {}).get(metric, {})
        if not v:
            continue
        st = paired(v, {s: ref[s][key] for s in ref})
        if st["n"] >= 3 and st["lb1"] > -MARGIN:
            crit = T
            break
    return per, crit


def reach_by_seed(val, ref, metric, which, fam="method"):
    """Per seed: the smallest budget at which the method's value is at least the reference's (None: not within 20)."""
    key = which + ("Te" if metric == "te" else "Tr")
    out = {}
    for s in sorted(s for s, r in ref.items() if key in r):
        have = [T for T in TS if s in val.get((fam, T), {}).get(metric, {})]
        if have:
            out[s] = next((T for T in have if val[(fam, T)][metric][s] >= ref[s][key]), None)
    return out


def medp(per):
    if not per:
        return None
    x = sorted(21 if p is None else p for p in per)
    return x[len(x) // 2]                  # upper median of the per-seed counts (the larger of the two middle values
    #                                        when the number of seeds is even); 21 stands for "above 20"


def showp(p):
    return "n/a" if p is None else (">20" if p > 20 else str(p))


def fmt(x, nd=3):
    if x is None or not math.isfinite(x):
        return "n/a"
    a = abs(x)
    if a >= 1000:
        return "%.0f" % x
    if a >= 100:
        return "%.2f" % x
    return ("%." + str(nd) + "f") % x


def fd(x, se=None):
    """difference with a sensible number of digits."""
    if x is None or not math.isfinite(x):
        return "n/a"
    nd = 3 if abs(x) < 1 else (2 if abs(x) < 10 else 1)
    s = ("%+." + str(nd) + "f") % x
    if se is not None and math.isfinite(se):
        s += " ± " + ("%." + str(nd) + "f") % se
    return s


def analyze(cells):
    A = {}
    for ck in ORDER:
        if ck not in cells:
            continue
        C = cells[ck]
        ref, refpp, val = references(C), references(C, pp=True), values(C)
        if not ref or ("method", 2) not in val:
            continue
        any_rec = next(iter(next(iter(C.values())).values()))
        a = dict(ref=ref, refpp=refpp, val=val, n=any_rec["n"], d=any_rec["d"], seeds_ref=len(ref),
                 seeds_m=len(val[("method", 2)]["te"]))
        a["endcap"] = max([int(s.split("max=")[1].split(",")[0]) if "max=" in s else 300 for s in C if s.startswith("em_km") and "pp=1" not in s])
        a["stopP"] = float(np.median([r["stopP"] for r in ref.values()]))
        a["endP"] = float(np.median([r["endP"] for r in ref.values() if "endP" in r]))
        for metric in ("te", "tr"):
            k = "Te" if metric == "te" else "Tr"
            for which in ("stop", "end"):
                a[("reach", metric, which)] = reach(val, ref, metric, which)
                if refpp:
                    a[("reachpp", metric, which)] = reach(val, refpp, metric, which)
            for T in TS:
                if ("method", T) in val:
                    a[("gap", metric, "stop", T)] = paired(val[("method", T)][metric], {s: ref[s]["stop" + k] for s in ref})
                    a[("gap", metric, "end", T)] = paired(val[("method", T)][metric], {s: ref[s]["end" + k] for s in ref if "end" + k in ref[s]})
                    if refpp:
                        a[("gappp", metric, "stop", T)] = paired(val[("method", T)][metric], {s: refpp[s]["stop" + k] for s in refpp})
                        a[("gappp", metric, "end", T)] = paired(val[("method", T)][metric], {s: refpp[s]["end" + k] for s in refpp if "end" + k in refpp[s]})
                    for f in list(FAMNAME) + ["running"]:
                        if (f, T) in val:
                            a[("vs", metric, f, T)] = paired(val[("method", T)][metric], val[(f, T)][metric])
            # Holm within the headline family of the dataset: T = 2, 5, 10 against stop, A, oem, mass
            keys = [("gap", metric, "stop", T) for T in (2, 5, 10)] + [("vs", metric, f, T) for f in ("A", "oem", "mass") for T in (2, 5, 10)]
            keys = [q for q in keys if q in a]
            adj = holm([a[q]["pt"] for q in keys])
            for q, p in zip(keys, adj):
                a[q]["pt_holm"] = p
            adjw = holm([a[q]["pw"] for q in keys])
            for q, p in zip(keys, adjw):
                a[q]["pw_holm"] = p
        if refpp:
            for metric, k in (("te", "Te"), ("tr", "Tr")):
                a[("pp_vs_rand", metric, "stop")] = paired({s: refpp[s]["stop" + k] for s in refpp}, {s: ref[s]["stop" + k] for s in ref})
                a[("pp_vs_rand", metric, "end")] = paired({s: refpp[s]["end" + k] for s in refpp if "end" + k in refpp[s]}, {s: ref[s]["end" + k] for s in ref if "end" + k in ref[s]})
            a["stopPpp"] = float(np.median([r["stopP"] for r in refpp.values()]))
            a["endPpp"] = float(np.median([r["endP"] for r in refpp.values() if "endP" in r]))
        A[ck] = a
    return A


def source(ck):
    """The dataset a cell belongs to. Cells that share rows are one dataset: several K, a PCA projection of the
    same rows, and DEEP with one and with ten million rows."""
    b = ck[0].split(":")[0]
    return {"deep950k": "deep", "deep9950k": "deep"}.get(b, b)


def across(A, label, key_fn, metric_fn):
    """Signed-rank test over datasets (protocol.md, Section 8): one value per dataset, the mean over its cells of
    the per-cell mean paired difference."""
    g = defaultdict(list)
    for ck, a in A.items():
        if label is not None and CELLS[ck][0] != label:
            continue
        st = a.get(key_fn(metric_fn(ck)))
        if st is not None and math.isfinite(st["mean"]):
            g[source(ck)].append(st["mean"])
    d = [float(np.mean(v)) for v in g.values()]
    d = [x for x in d if x != 0]
    out = dict(n=len(d), pos=sum(1 for x in d if x > 0), p=float("nan"))
    if len(d) >= 6:
        try:
            out["p"] = float(stats.wilcoxon(d, mode="exact").pvalue)
        except Exception:
            pass
    return out


def sig(st):
    """marker: * if the paired t-test has p < 0.05 (Holm-adjusted when the comparison is in the headline family)."""
    p = st.get("pt_holm", st.get("pt", float("nan")))
    return "*" if math.isfinite(p) and p < 0.05 else ""


def md_tables(A, nrec, src):
    L = []
    P = L.append
    P("# Final campaign tables (%s; %d records)\n" % (src, nrec))
    P("Mean log-likelihood per row, nats. Differences are method minus alternative, paired by seed: mean ± standard error. An asterisk marks a paired t-test with p < 0.05 (Holm-adjusted within the dataset's headline family where the comparison belongs to it). Passes to reach a reference: per-seed smallest T in 1, 2, 3, 5, 10, 15, 20 (median; all seeds), and the interval criterion of protocol.md (one-sided 95%% lower bound above -%.2f). Pass saving: the median over seeds of EM's passes divided by the method's passes to reach it in the same seed, on held-out rows (the paper's table uses the training subsample for the three datasets with one-hot columns).\n" % MARGIN)
    for label in ("held-out", "development"):
        if not any(CELLS[ck][0] == label for ck in A):
            continue
        P("\n## Passes to reach exact EM: %s datasets (held-out rows; training rows in brackets)\n" % label)
        P("| Dataset | K | n | Seeds (method / EM) | EM passes at the conventional stop | Method: passes to reach it, per-seed median | per seed | by the interval criterion | Pass saving | To reach EM at its end (EM passes) |")
        P("|---|---|---|---|---|---|---|---|---|---|")
        for ck, a in A.items():
            if CELLS[ck][0] != label:
                continue
            per, crit = a[("reach", "te", "stop")]
            per2, crit2 = a[("reach", "tr", "stop")]
            pe, ce = a[("reach", "te", "end")]
            m = medp(per)
            bys = reach_by_seed(a["val"], a["ref"], "te", "stop")
            rat = sorted((a["ref"][s_]["stopP"] / t_) if t_ else 0.0 for s_, t_ in bys.items())
            sv = rat[(len(rat) - 1) // 2] if rat else 0.0      # median over seeds of the per-seed ratio (the smaller middle value), as in the paper
            sav = "n/a" if not sv else "%.0fx" % sv
            P("| %s | %d | %s | %d / %d | %.0f | %s (%s) | %s | %s (%s) | %s | %s (%.0f) |" % (
                CELLS[ck][1], ck[1], "{:,}".format(a["n"]), a["seeds_m"], a["seeds_ref"], a["stopP"], showp(m), showp(medp(per2)),
                "/".join(showp(21 if p is None else p) for p in per), showp(21 if crit is None else crit), showp(21 if crit2 is None else crit2), sav,
                showp(medp(pe)), a["endP"]))
        P("\n## Method minus EM at the conventional stop: %s datasets (held-out rows)\n" % label)
        P("| Dataset | K | " + " | ".join("T=%d" % T for T in TS) + " |")
        P("|---|---|" + "---|" * len(TS))
        for ck, a in A.items():
            if CELLS[ck][0] != label:
                continue
            row = []
            for T in TS:
                st = a.get(("gap", "te", "stop", T))
                row.append("" if st is None else fd(st["mean"], st["se"]) + sig(st))
            P("| %s | %d | %s |" % (CELLS[ck][1], ck[1], " | ".join(row)))
        P("\n## Method minus alternative at equal passes: %s datasets (held-out rows)\n" % label)
        P("| Dataset | K | Alternative | T=2 | T=5 | T=10 |")
        P("|---|---|---|---|---|---|")
        for ck, a in A.items():
            if CELLS[ck][0] != label:
                continue
            for f, nm in FAMNAME.items():
                row = []
                for T in (2, 5, 10):
                    st = a.get(("vs", "te", f, T))
                    row.append("" if st is None else fd(st["mean"], st["se"]) + sig(st))
                if any(row):
                    P("| %s | %d | %s | %s |" % (CELLS[ck][1], ck[1], nm, " | ".join(row)))
        if any(a["refpp"] for ck, a in A.items() if CELLS[ck][0] == label):
            P("\n## EM started from k-means++: %s datasets (held-out rows)\n" % label)
            P("| Dataset | K | EM, random rows: stop value (passes) | EM, k-means++: stop value (passes) | k-means++ minus random rows, stop | at the end | Method minus EM k-means++ at its stop: T=2 | T=5 | T=10 | Method passes to reach it (per-seed median; criterion) |")
            P("|---|---|---|---|---|---|---|---|---|---|")
            for ck, a in A.items():
                if CELLS[ck][0] != label or not a["refpp"]:
                    continue
                rs = np.mean([r["stopTe"] for r in a["ref"].values()])
                rp = np.mean([r["stopTe"] for r in a["refpp"].values()])
                d1, d2 = a[("pp_vs_rand", "te", "stop")], a[("pp_vs_rand", "te", "end")]
                per, crit = a[("reachpp", "te", "stop")]
                g = [a.get(("gappp", "te", "stop", T)) for T in (2, 5, 10)]
                P("| %s | %d | %s (%.0f) | %s (%.0f) | %s | %s | %s | %s (%s) |" % (
                    CELLS[ck][1], ck[1], fmt(rs), a["stopP"], fmt(rp), a["stopPpp"], fd(d1["mean"], d1["se"]), fd(d2["mean"], d2["se"]),
                    " | ".join("" if x is None else fd(x["mean"], x["se"]) for x in g), showp(medp(per)), showp(21 if crit is None else crit)))
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    src = sys.argv[1]
    cells, nrec = load(src)
    A = analyze(cells)
    if "--md" in sys.argv:
        out = sys.argv[sys.argv.index("--md") + 1]
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        open(out, "w").write(md_tables(A, nrec, src))
        print("wrote", out)
    if "--paper" in sys.argv:
        import final_paper
        paper = sys.argv[sys.argv.index("--paper") + 1]
        final_paper.write(A, cells, paper)
        if "--timing" in sys.argv:
            final_paper.timing_table(load(sys.argv[sys.argv.index("--timing") + 1])[0], A, paper)
        if "--rows" in sys.argv:
            final_paper.onehot_table(sys.argv[sys.argv.index("--rows") + 1], paper)
        if "--abl" in sys.argv:
            final_paper.ablation_tables(load(sys.argv[sys.argv.index("--abl") + 1])[0], paper)
    if "--md" not in sys.argv and "--paper" not in sys.argv:
        print(md_tables(A, nrec, src))
