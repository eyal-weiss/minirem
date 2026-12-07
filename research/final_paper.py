"""LaTeX tables, number macros and figures of the paper, from the analysis of final_analysis.py."""
import math, os

import numpy as np

from final_analysis import (CELLS, FAMNAME, TS, MARGIN, fmt, fd, medp, showp, sig, pt, reach_by_seed, source)

STATIC = {  # n train, n held-out, d after preprocessing: used when a cell has no record yet
    "glove1m": (1133514, 50000, 100), "deep950k": (950000, 50000, 96), "deep9950k": (9950000, 50000, 96),
    "mnist_255:pca50": (50000, 10000, 50), "msd_z:pca25": (495129, 10000, 25), "higgs_z": (78024, 10000, 28),
    "sensit_z": (78500, 10000, 100), "power_z": (1886698, 10000, 7), "sift950k:dq": (950000, 50000, 128),
    "sift950k:dq:pca16": (950000, 50000, 16), "msd_z": (495129, 10000, 90), "corel_z": (47836, 10000, 16),
    "covtype_z": (561012, 10000, 54), "kdd_z": (1054974, 10000, 122), "census_z": (1978492, 10000, 68),
    "shuttle_z": (38000, 10000, 9), "zipf32": (500000, 50000, 32), "zipf32b": (500000, 50000, 32)}
SOURCE = {"glove1m": r"\citet{pennington2014glove}, rows scaled to unit length", "deep950k": r"\citet{babenko2016deep}",
          "deep9950k": r"\citet{babenko2016deep}", "mnist_255:pca50": r"\citet{lecun1998mnist}", "msd_z:pca25": r"\citet{bertin2011msd}",
          "higgs_z": r"\citet{baldi2014higgs}, 98k subsample", "sensit_z": r"\citet{duarte2004sensit}", "power_z": r"\citet{uci_power}",
          "sift950k:dq": r"\citet{jegou2011bigann}, dequantized", "sift950k:dq:pca16": r"\citet{jegou2011bigann}", "msd_z": r"\citet{bertin2011msd}",
          "corel_z": r"\citet{uci_corel}", "covtype_z": r"\citet{blackard1999covertype}", "kdd_z": r"\citet{kddcup99}",
          "census_z": r"\citet{census1990}", "shuttle_z": r"\citet{uci_shuttle}", "zipf32": "synthetic, Zipf weights", "zipf32b": "synthetic, Zipf weights, overlapping"}
SURFACE, INK, INK2, GRID = "#ffffff", "#0b0b0b", "#52514e", "#e6e5e1"
COL = dict(em="#2a78d6", method="#eb6834", A="#1baf7a", empp="#eda100", oem="#e87ba4", mass="#008300")


def _head(size=r"\footnotesize", sep="2.5pt", place="tp"):
    """First line of a table. Tables are set at a readable size and are not scaled to the line width."""
    return r"\begin{table}[%s]\centering%s\setlength{\tabcolsep}{%s}" % (place, size, sep)


def mag(x):
    """magnitude with two significant digits, for prose."""
    x = abs(x)
    if x >= 100:
        return "%.0f" % x
    if x >= 10:
        return "%.0f" % x
    if x >= 1:
        return "%.1f" % x
    return "%.2f" % x


def frac(k, n):
    return "all %d" % n if k == n else ("none of the %d" % n if k == 0 else "%d of the %d" % (k, n))


def tex(s):
    return s.replace("±", r"$\pm$").replace("%", r"\%").replace(">20", r"$>$20")


def dnum(st, star=True):
    """difference as LaTeX: mean (se), bold when significant."""
    if st is None or not math.isfinite(st["mean"]):
        return "--"
    m = st["mean"]
    nd = 3 if abs(m) < 1 else (2 if abs(m) < 10 else (1 if abs(m) < 1000 else 0))
    s = ("%+." + str(nd) + "f") % m
    s = s.replace("-", "$-$").replace("+", "$+$")
    if star and sig(st):
        s = r"\textbf{" + s + "}"
    if math.isfinite(st["se"]):
        s += r"\,{\fontsize{6}{7}\selectfont(" + ("%." + str(nd) + "f") % st["se"] + ")}"
    return s


PDFMETA = {"CreationDate": None}     # figures carry no creation time
ONEHOT = ("kdd_z", "census_z", "covtype_z")     # held-out means decided by single rows: training subsample used
LLKEY = {"te": "test_ll", "tr": "trainsub_ll"}
DAGGER = r" Datasets marked $\dagger$ have one-hot columns, and their held-out means can be decided by a few rows (\cref{app:onehot}); their entries are computed on the fixed training subsample."


def met(ck):
    return "tr" if ck[0] in ONEHOT else "te"


def nm(ck):
    return SHORT.get(CELLS[ck][1], CELLS[ck][1]) + (r"$^\dagger$" if ck[0] in ONEHOT else "")


def write(A, cells, paper):
    os.makedirs(os.path.join(paper, "tables"), exist_ok=True)
    os.makedirs(os.path.join(paper, "figures"), exist_ok=True)
    num = {}
    W = lambda name, text: open(os.path.join(paper, "tables", name), "w").write(text)

    # ---- datasets table
    L = [r"\begin{table}[t]\centering\small", r"\resizebox{\linewidth}{!}{\begin{tabular}{llrrrl}\toprule",
         r"Dataset & Source & $n$ train & $n$ held-out & $d$ & $K$\\\midrule"]
    for label in ("held-out", "development"):
        L.append(r"\multicolumn{6}{l}{\emph{%s}}\\" % ("Held-out datasets" if label == "held-out" else "Development datasets"))
        seen = {}
        for (ds, K), (lab, name, grp) in CELLS.items():
            if lab == label:
                seen.setdefault(ds, (name, []))[1].append(K)
        for ds, (name, Ks) in seen.items():
            n, nt, d = STATIC[ds]
            L.append(r"%s & %s & %s & %s & %d & %s\\" % (name, SOURCE[ds], "{:,}".format(n).replace(",", "{,}"),
                                                           "{:,}".format(nt).replace(",", "{,}"), d, ", ".join(str(k) for k in sorted(Ks))))
        if label == "held-out":
            L.append(r"\midrule")
    L += [r"\bottomrule\end{tabular}}",
          r"\caption{Datasets. Development datasets were used while the method was designed; held-out datasets were run once, after the method was fixed. All are centered and scaled by one global scalar to unit average variance.}\label{tab:data}",
          r"\end{table}"]
    W("datasets.tex", "\n".join(L) + "\n")

    # ---- main table: passes to reach EM
    SAV = {}
    L = [_head(place="H"),
         r"\begin{tabular}{lrrrrrrrr}\toprule",
         r" & & EM & \multicolumn{2}{c}{\ours{}: passes to reach EM} & Pass & \multicolumn{3}{c}{\ours{} minus EM, held-out rows}\\\cmidrule(lr){4-5}\cmidrule(lr){7-9}",
         r"Dataset & $K$ & passes & per-seed median & criterion & saving & $T=2$ & $T=5$ & $T=10$\\\midrule"]
    for label in ("held-out", "development"):
        L.append(r"\multicolumn{9}{l}{\emph{%s}}\\" % ("Held-out datasets" if label == "held-out" else "Development datasets"))
        for ck, a in A.items():
            if CELLS[ck][0] != label:
                continue
            key = "%s-%d" % (ck[0].replace(":", "-"), ck[1])
            per, crit = a[("reach", met(ck), "stop")]
            per2, crit2 = a[("reach", "tr", "stop")]
            m = medp(per)
            bys = reach_by_seed(a["val"], a["ref"], met(ck), "stop")
            ratios = sorted((a["ref"][s]["stopP"] / t) if t else 0.0 for s, t in bys.items())
            SAV[ck] = ratios[(len(ratios) - 1) // 2] if ratios else 0.0   # median over seeds of the per-seed saving (the smaller middle value); 0: not reached
            sav = "--" if not SAV[ck] else r"%.0f$\times$" % SAV[ck]
            rng = "" if not per else " (%s--%s)" % (showp(min(21 if p is None else p for p in per)), showp(max(21 if p is None else p for p in per)))
            g = [a.get(("gap", met(ck), "stop", T)) for T in (2, 5, 10)]
            L.append(r"%s & %d & %.0f & %s & %s & %s & %s\\" % (
                nm(ck), ck[1], a["stopP"], tex(showp(m) + rng), tex(showp(21 if crit is None else crit)), sav, " & ".join(dnum(x) for x in g)))
            num[key + ".empass"] = "%.0f" % a["stopP"]
            num[key + ".reach"] = showp(m)
            num[key + ".reachci"] = showp(21 if crit is None else crit)
            num[key + ".reachtrain"] = showp(medp(per2))
            if ck[0] in ONEHOT:                     # the same on held-out rows, for the appendix on one-hot data
                pte, cte = a[("reach", "te", "stop")]
                num[key + ".te.reach"] = showp(medp(pte))
                num[key + ".te.reachci"] = showp(21 if cte is None else cte)
                for T in (2, 5, 10):
                    ste = a.get(("gap", "te", "stop", T))
                    if ste is not None:
                        num[key + ".te.gap%d" % T] = tex(fd(ste["mean"], ste["se"]))
            num[key + ".saving"] = "n/a" if not SAV[ck] else "%.0f" % SAV[ck]
            num[key + ".seeds"] = "%d" % a["seeds_m"]
            for T in TS:
                st = a.get(("gap", met(ck), "stop", T))
                if st is not None:
                    num[key + ".gap%d" % T] = tex(fd(st["mean"], st["se"]))
        if label == "held-out":
            L.append(r"\midrule")
    L += [r"\bottomrule\end{tabular}",
          (r"\caption{Passes to reach exact EM. \emph{EM passes}: ten k-means iterations plus EM iterations until scikit-learn's stopping rule (median over seeds). \emph{Per-seed median}: the smallest budget $T\in\{1,2,3,5,10,15,20\}$ at which the method's held-out log-likelihood is at least EM's, median over seeds, the larger of the two middle values when their number is even (range in brackets); at $K=4096$ only $T\in\{2,5,10\}$ were run. \emph{Criterion}: the smallest $T$ at which the one-sided 95\%% lower bound of the paired difference is above $-%.2f$ nats. \emph{Pass saving}: the median over seeds of EM's passes divided by the method's passes to reach it in the same seed (the smaller of the two middle values when their number is even). Differences are means over seeds with standard errors in brackets; bold: paired $t$-test, Holm-adjusted $p<0.05$." + DAGGER + r"}\label{tab:main}") % MARGIN,
          r"\end{table}"]
    W("main.tex", "\n".join(L) + "\n")

    # ---- equal passes: headline alternatives
    def equal_table(fams, name, caption, label, Tlist=(2, 5, 10), size=()):
        def ran(f, T):
            return any((lambda st: st is not None and math.isfinite(st["mean"]))(a.get(("vs", met(ck), f, T))) for ck, a in A.items())
        have = [(f, [T for T in Tlist if ran(f, T)]) for f in fams]        # an arm shows only the budgets at which it was run
        ncol = sum(len(ts) for f, ts in have)
        head, rules, c = "", "", 3
        for f, ts in have:
            head += r" & \multicolumn{%d}{c}{%s}" % (len(ts), FAMSHORT[f])
            rules += r"\cmidrule(lr){%d-%d}" % (c, c + len(ts) - 1)
            c += len(ts)
        L = [_head(*size),
             r"\begin{tabular}{lr" + "r" * ncol + r"}\toprule",
             " & " + head + r"\\" + rules,
             "Dataset & $K$" + "".join(" & " + " & ".join("$T=%d$" % T for T in ts) for f, ts in have) + r"\\\midrule"]
        for lab in ("held-out", "development"):
            L.append(r"\multicolumn{%d}{l}{\emph{%s}}\\" % (2 + ncol, "Held-out datasets" if lab == "held-out" else "Development datasets"))
            for ck, a in A.items():
                if CELLS[ck][0] != lab:
                    continue
                cellsx = [dnum(a.get(("vs", met(ck), f, T))) for f, ts in have for T in ts]
                if all(x == "--" for x in cellsx):
                    continue
                L.append(r"%s & %d & %s\\" % (nm(ck), ck[1], " & ".join(cellsx)))
            if lab == "held-out":
                L.append(r"\midrule")
        L += [r"\bottomrule\end{tabular}", r"\caption{%s}\label{%s}" % (caption + DAGGER, label), r"\end{table}"]
        W(name, "\n".join(L) + "\n")

    FAMSHORT = {"A": "e-means + EM steps", "oem": "Online EM (tuned)", "mass": "Size rule", "oem_pub": "Online EM (published)",
                "iem": "Incremental EM", "norev": "No revival", "noclose": "No closing step", "control": "Online EM + size rule"}
    equal_table(["A", "oem"], "equal.tex",
                r"\ours{} minus the two existing methods of the headline comparisons at equal passes $T$, held-out rows, nats per row: mean over seeds, standard error in brackets; bold: paired $t$-test, Holm-adjusted $p<0.05$. e-means followed by EM steps (baseline~A) has no result at 10 passes. A combination in which neither arm was run is left out.", "tab:equal")
    equal_table(["oem_pub", "iem"], "equal_more.tex",
                r"\ours{} minus further existing methods at equal passes, held-out rows; as \cref{tab:equal}, with five seeds and unadjusted tests. Incremental EM was not run at 10 passes.", "tab:equalmore")
    equal_table(["mass", "control"], "equal_size.tex",
                r"\ours{} minus the two arms that use the size rule of e-means, at equal passes, held-out rows; as \cref{tab:equal}. \emph{Size rule}: \ours{} with the size rule in place of its revival rule (ten seeds, Holm-adjusted tests). \emph{Online EM + size rule}: the control arm (five seeds, unadjusted tests).", "tab:size")
    equal_table(["norev", "noclose"], "ablate_parts.tex",
                r"\ours{} minus \ours{} with one ingredient removed, at equal passes, held-out rows; as \cref{tab:equal}, five seeds, unadjusted tests.", "tab:parts")

    # ---- k-means++ table
    L = [_head(),
         r"\begin{tabular}{lrrrrrrr}\toprule",
         r" & & \multicolumn{2}{c}{EM passes} & k-means++ minus & \multicolumn{3}{c}{\ours{} minus EM from k-means++}\\\cmidrule(lr){3-4}\cmidrule(lr){6-8}",
         r"Dataset & $K$ & random & k-means++ & random rows & $T=2$ & $T=5$ & $T=10$\\\midrule"]
    for lab in ("held-out", "development"):
        L.append(r"\multicolumn{8}{l}{\emph{%s}}\\" % ("Held-out datasets" if lab == "held-out" else "Development datasets"))
        for ck, a in A.items():
            if CELLS[ck][0] != lab or not a["refpp"]:
                continue
            g = [a.get(("gappp", met(ck), "stop", T)) for T in (2, 5, 10)]
            L.append(r"%s & %d & %.0f & %.0f & %s & %s\\" % (nm(ck), ck[1], a["stopP"], a["stopPpp"],
                                                             dnum(a[("pp_vs_rand", met(ck), "stop")]), " & ".join(dnum(x) for x in g)))
            key = "%s-%d" % (ck[0].replace(":", "-"), ck[1])
            per, crit = a[("reachpp", met(ck), "stop")]
            num[key + ".reachpp"] = showp(medp(per))
            num[key + ".reachppci"] = showp(21 if crit is None else crit)
            num[key + ".empasspp"] = "%.0f" % a["stopPpp"]
            for T, x in zip((2, 5, 10), g):
                if x is not None and math.isfinite(x["mean"]):
                    num[key + ".gappp%d" % T] = fd(x["mean"], x["se"])
        if lab == "held-out":
            L.append(r"\midrule")
    L += [r"\bottomrule\end{tabular}",
          r"\caption{EM started from k-means++ seeding (the seeding of scikit-learn's default initialization) against EM started from random rows, both followed by ten k-means iterations, and the method against the former. Values at the conventional stop, held-out rows; passes include the seeding. Bold: paired $t$-test, $p<0.05$, unadjusted." + DAGGER + r"}\label{tab:kpp}",
          r"\end{table}"]
    W("kpp.tex", "\n".join(L) + "\n")

    # ---- aggregate numbers per group of datasets (held-out, development)
    sts_all = [a.get(("vs", met(ck), "noclose", 2)) for ck, a in A.items()]
    sts_all = [s for s in sts_all if s is not None and math.isfinite(s["mean"])]
    if sts_all:
        num["all.vs.noclose.2.n"] = str(len(sts_all))
        num["all.vs.noclose.2.neg"] = str(sum(1 for s in sts_all if sig(s) and s["mean"] < 0))
        num["all.vs.noclose.2.pos"] = str(sum(1 for s in sts_all if sig(s) and s["mean"] > 0))
        num["all.vs.noclose.2.amaxneg"] = mag(min(s["mean"] for s in sts_all))
        num["all.vs.noclose.2.amaxpos"] = mag(max(s["mean"] for s in sts_all))
    # "fresh": the held-out cells without MSD reduced by PCA, which is a new setting of a development dataset
    for lab, short in (("held-out", "held"), ("development", "dev"), ("held-out", "fresh")):
        cs = [(ck, a) for ck, a in A.items() if CELLS[ck][0] == lab and not (short == "fresh" and ck[0].startswith("msd_z"))]
        if not cs:
            continue
        num[short + ".ncells"] = str(len(cs))
        num[short + ".ndatasets"] = str(len({source(ck) if lab == "held-out" else ck[0] for ck, a in cs}))   # DEEP with one and ten million rows is one dataset
        med = [medp(a[("reach", met(ck), "stop")][0]) for ck, a in cs]
        ok = [m for m in med if m is not None and m <= 20]
        if ok:
            num[short + ".reach.min"], num[short + ".reach.max"] = str(min(ok)), str(max(ok))
        num[short + ".reach.nfail"] = str(sum(1 for m in med if m is None or m > 20))
        sav = [SAV[ck] for ck, a in cs if SAV.get(ck)]
        if sav:
            num[short + ".saving.min"], num[short + ".saving.max"] = "%.0f" % min(sav), "%.0f" % max(sav)
        num[short + ".empass.min"] = "%.0f" % min(a["stopP"] for ck, a in cs)
        num[short + ".empass.max"] = "%.0f" % max(a["stopP"] for ck, a in cs)
        crit_same = sum(1 for (ck, a), m in zip(cs, med) if a[("reach", met(ck), "stop")][1] == m)
        num[short + ".crit.same"] = str(crit_same)
        num[short + ".crit.phrase"] = frac(crit_same, len(cs))
        endok = [medp(a[("reach", met(ck), "end")][0]) for ck, a in cs if a.get("endcap", 300) >= 300]
        num[short + ".reachend.n"] = str(sum(1 for m in endok if m is not None and m <= 20))
        num[short + ".reachend.phrase"] = frac(sum(1 for m in endok if m is not None and m <= 20), len(endok))
        crit = [a[("reach", met(ck), "stop")][1] for ck, a in cs]
        okc = [c for c in crit if c is not None]
        if okc:
            num[short + ".reachci.min"], num[short + ".reachci.max"] = str(min(okc)), str(max(okc))
        num[short + ".reachci.nfail"] = str(sum(1 for c in crit if c is None))
        savc = [a["stopP"] / c for (ck, a), c in zip(cs, crit) if c is not None]
        if savc:
            num[short + ".savingci.min"] = ("%.0f" % min(savc)) if min(savc) >= 10 else ("%.1f" % min(savc))
        for f in list(FAMNAME) + ["running"]:
            for T in (2, 5, 10):
                sts = [a.get(("vs", met(ck), f, T)) for ck, a in cs]
                sts = [s for s in sts if s is not None and math.isfinite(s["mean"])]
                if not sts:
                    continue
                key = "%s.vs.%s.%d" % (short, f, T)
                num[key + ".n"] = str(len(sts))
                num[key + ".pos"] = str(sum(1 for s in sts if sig(s) and s["mean"] > 0))
                num[key + ".neg"] = str(sum(1 for s in sts if sig(s) and s["mean"] < 0))
                num[key + ".min"] = fd(min(s["mean"] for s in sts))
                num[key + ".max"] = fd(max(s["mean"] for s in sts))
                num[key + ".amin"] = mag(min(s["mean"] for s in sts))
                num[key + ".amax"] = mag(max(s["mean"] for s in sts))
                num[key + ".posphrase"] = frac(sum(1 for s in sts if sig(s) and s["mean"] > 0), len(sts))
                num[key + ".negphrase"] = frac(sum(1 for s in sts if sig(s) and s["mean"] < 0), len(sts))
        pp = [(ck, a) for ck, a in cs if a["refpp"]]
        if pp:
            mpp = [medp(a[("reachpp", met(ck), "stop")][0]) for ck, a in pp]
            okpp = [m for m in mpp if m is not None and m <= 20]
            num[short + ".reachpp.max"] = str(max(okpp)) if okpp else "n/a"
            num[short + ".reachpp.n2"] = str(sum(1 for m in mpp if m is not None and m <= 2))
            num[short + ".reachpp.n"] = str(len(pp))
            num[short + ".reachpp.phrase"] = frac(sum(1 for m in mpp if m is not None and m <= 2), len(pp))
            for ck, a in pp:
                key = "%s-%d" % (ck[0].replace(":", "-"), ck[1])
                st = a[("pp_vs_rand", met(ck), "stop")]
                num[key + ".ppgain"] = fd(st["mean"], st["se"])
                num[key + ".ppgain.a"] = mag(st["mean"])
    for ck, a in A.items():
        key = "%s-%d" % (ck[0].replace(":", "-"), ck[1])
        for f in list(FAMNAME):
            for T in (2, 5, 10):
                st = a.get(("vs", met(ck), f, T))
                if st is not None and math.isfinite(st["mean"]):
                    num["%s.vs.%s.%d" % (key, f, T)] = fd(st["mean"], st["se"])
                    num["%s.vs.%s.%d.a" % (key, f, T)] = mag(st["mean"])
        per = a[("reach", met(ck), "end")][0]
        num[key + ".reachend"] = showp(medp(per))
        num[key + ".endpass"] = "%.0f" % a["endP"]

    # ---- cheap baseline B and variance-reduced stochastic EM (their budgets are not on the method's grid)
    from final_analysis import paired
    L = [_head(),
         r"\begin{tabular}{lrrrrrr}\toprule",
         r" & & \multicolumn{3}{c}{Baseline B (subsample EM + one full step)} & \multicolumn{2}{c}{sEM-vr (4 passes)}\\\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
         r"Dataset & $K$ & passes & ours at $T$ & ours minus B & ours ($T=3$) minus it & clipped\\\midrule"]
    bstats = {"held-out": [], "development": []}
    for lab in ("held-out", "development"):
        L.append(r"\multicolumn{7}{l}{\emph{%s}}\\" % ("Held-out datasets" if lab == "held-out" else "Development datasets"))
        for ck, a in A.items():
            if CELLS[ck][0] != lab:
                continue
            C_ = cells[ck]
            val = a["val"]
            rs = {s: r for s, r in C_.get("B", {}).items() if "skipped" not in r["result"]}
            cols = ["--", "--", "--"]
            if rs:
                p = float(np.median([r["passes_total"] for r in rs.values()]))
                ours, used = {}, []                  # per seed: the method's largest budget not above B's passes in that seed
                for s, r in rs.items():
                    okT = [t for t in TS if t <= r["passes_total"] and s in val.get(("method", t), {}).get(met(ck), {})]
                    if okT:
                        ours[s] = val[("method", max(okT))][met(ck)][s]
                        used.append(max(okT))
                st = paired(ours, {s: pt(r, "final")[LLKEY[met(ck)]] for s, r in rs.items()})
                bstats[lab].append(st)
                cols = ["%.1f" % p, ("%d" % used[0]) if len(set(used)) == 1 else "%d--%d" % (min(used), max(used)), dnum(st)]
            sv = C_.get("semvr:T=4,bf=100,rho=0.1", {})
            c2 = ["--", "--"]
            if sv and ("method", 3) in val:
                st = paired(val[("method", 3)][met(ck)], {s: pt(r, "final")[LLKEY[met(ck)]] for s, r in sv.items()})
                c2 = [dnum(st), "%.0f" % np.median([r["result"].get("clipped", 0) for r in sv.values()])]
            if rs or sv:
                L.append(r"%s & %d & %s & %s\\" % (nm(ck), ck[1], " & ".join(cols), " & ".join(c2)))
        if lab == "held-out":
            L.append(r"\midrule")
    L += [r"\bottomrule\end{tabular}",
          r"\caption{Two arms whose budgets are not on the method's grid, held-out rows. Baseline B: its passes (median over seeds), the largest budget $T$ of the method not exceeding B's passes in the same seed (a range where seeds differ), and the paired difference. Variance-reduced stochastic EM uses 4 passes and is compared with the method at 3; \emph{clipped} is the median number of component masses that became non-positive and had to be reset (negative variances, which the M-step clamps, are not counted). Bold: paired $t$-test, $p<0.05$, unadjusted. Neither arm was run at $K=4096$ or with ten million rows (reduced arm sets), and B is skipped where its subsample would be the whole training set." + DAGGER + r"}\label{tab:baseb}",
          r"\end{table}"]
    W("baseb.tex", "\n".join(L) + "\n")
    for lab, short in (("held-out", "held"), ("development", "dev")):
        sts = [s for s in bstats[lab] if math.isfinite(s["mean"])]
        if sts:
            num[short + ".vs.B.n"] = str(len(sts))
            num[short + ".vs.B.pos"] = str(sum(1 for s in sts if sig(s) and s["mean"] > 0))
            num[short + ".vs.B.min"] = fd(min(s["mean"] for s in sts))
            num[short + ".vs.B.max"] = fd(max(s["mean"] for s in sts))
            num[short + ".vs.B.amin"] = mag(min(s["mean"] for s in sts))
            num[short + ".vs.B.amax"] = mag(max(s["mean"] for s in sts))
            num[short + ".vs.B.posphrase"] = frac(sum(1 for s in sts if sig(s) and s["mean"] > 0), len(sts))

    # ---- significance summary: headline comparisons, per cell (Holm within the cell) and across datasets
    from final_analysis import across
    comps = [("EM at the conventional stop", lambda T: (lambda m: ("gap", m, "stop", T))), ("e-means + EM steps", lambda T: (lambda m: ("vs", m, "A", T))),
             ("Online EM (tuned)", lambda T: (lambda m: ("vs", m, "oem", T))), ("Size rule", lambda T: (lambda m: ("vs", m, "mass", T)))]
    L = [_head(),
         r"\begin{tabular}{llrrrr}\toprule",
         r"\ours{} against & $T$ & ahead ($t$) & behind ($t$) & ahead / behind (signed-rank) & across datasets\\\midrule"]
    for lab in ("held-out", None):
        L.append(r"\multicolumn{6}{l}{\emph{%s}}\\" % ("Held-out combinations" if lab else "Held-out and development combinations"))
        for name, mk in comps:
            for T in (2, 5, 10):
                if name.startswith("e-means") and T == 10:
                    continue
                row = [name if T == 2 else "", "%d" % T]
                cs = [(ck, a) for ck, a in A.items() if lab is None or CELLS[ck][0] == lab]
                sts = [a.get(mk(T)(met(ck))) for ck, a in cs]
                sts = [s for s in sts if s is not None and math.isfinite(s["mean"])]
                tpos = sum(1 for s in sts if math.isfinite(s.get("pt_holm", float("nan"))) and s["pt_holm"] < 0.05 and s["mean"] > 0)
                tneg = sum(1 for s in sts if math.isfinite(s.get("pt_holm", float("nan"))) and s["pt_holm"] < 0.05 and s["mean"] < 0)
                w = [s for s in sts if math.isfinite(s.get("pw_holm", float("nan")))]
                wpos = sum(1 for s in w if s["pw_holm"] < 0.05 and s["mean"] > 0)
                wneg = sum(1 for s in w if s["pw_holm"] < 0.05 and s["mean"] < 0)
                ac = across(A, lab, mk(T), met)
                pstr = "--" if not math.isfinite(ac["p"]) else ("$%d/%d$, $p=%.3g$" % (ac["pos"], ac["n"], ac["p"]))
                row += ["%d of %d" % (tpos, len(sts)), "%d" % tneg, "%d / %d of %d" % (wpos, wneg, len(w)), pstr]
                short = "held" if lab == "held-out" else "all"
                tag = {"EM at the conventional stop": "em", "e-means + EM steps": "A", "Online EM (tuned)": "oem", "Size rule": "mass"}[name]
                num["%s.sig.%s.%d.across" % (short, tag, T)] = "%d of %d datasets, signed-rank $p=%.3g$" % (ac["pos"], ac["n"], ac["p"]) if math.isfinite(ac["p"]) else "n/a"
                L.append(" & ".join(row) + r"\\")
            L.append(r"\addlinespace")
        if lab:
            L[-1] = r"\midrule"
    L += [r"\bottomrule\end{tabular}",
          r"\caption{Significance of the headline comparisons. \emph{Ahead} and \emph{behind}: number of combinations of dataset and $K$ in which the method is significantly above or below the alternative, at equal passes $T$ or, for exact EM, at its conventional stop (two-sided, $p<0.05$ after Holm adjustment within the family of the combination of up to eleven comparisons), by the paired $t$-test and by the exact Wilcoxon signed-rank test over seeds; the signed-rank test is run only in combinations with at least six seeds. \emph{Across datasets}: one value per dataset, the mean over its combinations of the per-combination mean difference (combinations that share rows are one dataset: several $K$, a PCA projection of the same rows, DEEP with one and with ten million rows); the entry is the number of datasets in which that value is positive and the exact signed-rank test of the values.}\label{tab:sig}",
          r"\end{table}"]
    W("significance.tex", "\n".join(L) + "\n")
    # every headline comparison in full: interval and both p-values, raw and Holm-adjusted
    rows = ["block,dataset,K,rows,comparison,T,seeds,mean,se,ci95_lo,ci95_hi,lower95_one_sided,p_t,p_t_holm,p_signed_rank,p_signed_rank_holm"]
    f6 = lambda x: "" if x is None or not math.isfinite(x) else "%.6g" % x
    for ck, a in A.items():
        for name, mk in comps:
            for T in (2, 5, 10):
                s = a.get(mk(T)(met(ck)))
                if s is None or not math.isfinite(s["mean"]):
                    continue
                rows.append(",".join([CELLS[ck][0], '"%s"' % CELLS[ck][1], str(ck[1]), "training subsample" if met(ck) == "tr" else "held-out",
                                      '"ours minus %s"' % name, str(T), str(s["n"])] +
                                     [f6(s.get(k)) for k in ("mean", "se", "lo", "hi", "lb1", "pt", "pt_holm", "pw", "pw_holm")]))
    open(os.path.join(paper, "tables", "headline_tests.csv"), "w").write("\n".join(rows) + "\n")

    # ---- numbers
    with open(os.path.join(paper, "numbers.tex"), "w") as f:
        f.write("% generated by code/final_paper.py; do not edit\n")
        f.write(r"\newcommand{\res}[1]{\ifcsname res@#1\endcsname\csname res@#1\endcsname\else\tbd{#1}\fi}" + "\n")
        for k in sorted(num):
            f.write(r"\expandafter\def\csname res@%s\endcsname{%s}" % (k, tex(num[k])) + "\n")
    figures(A, cells, paper)
    print("wrote tables, numbers (%d) and figures under %s" % (len(num), paper))


def figures(A, cells, paper):
    plt = _mpl()
    figure_alternatives(A, paper)

    def med_curve(rs, key, pred):
        acc = {}
        for r in rs.values():
            for c in r["curve"]:
                if pred(c["tag"]) and c.get(key) is not None:
                    acc.setdefault(c["tag"], []).append((c["passes"], c[key]))
        return sorted((float(np.median([p for p, _ in v])), float(np.median([y for _, y in v]))) for v in acc.values() if len(v) == len(rs))

    def finals(C_, pat, key):
        out = []
        for T in TS:
            rs = C_.get(pat % T)
            if rs:
                out.append((T, float(np.median([pt(r, "final")[key] for r in rs.values()]))))
        return out

    want = [("glove1m", 1024), ("deep950k", 1024), ("mnist_255:pca50", 100), ("sift950k:dq", 1024), ("covtype_z", 256), ("msd_z", 256)]
    have = [ck for ck in want if ck in A]
    if have:
        ncol = 3 if len(have) > 2 else len(have)
        nrow = int(math.ceil(len(have) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(6.5 if ncol == 3 else 2.2 * ncol, 2.05 * nrow + 0.6), squeeze=False)
        isem = lambda t: t == "final" or (t.startswith("em") and t[2:].isdigit())
        for ax, ck in zip(axes.ravel(), have):
            C_ = cells[ck]
            cap = lambda s: int(s.split("max=")[1].split(",")[0]) if "max=" in s else 300

            def em_curve(pp):
                # all seeds up to the iteration all of them reach; beyond it, the seeds of the longest runs
                specs = sorted([s for s in C_ if s.startswith("em_km") and (("pp=1" in s) == pp)], key=lambda s: -cap(s))
                if not specs:
                    return []
                merged = dict(C_[specs[0]])
                for s in specs[1:]:
                    for sd, r in C_[s].items():
                        merged.setdefault(sd, r)
                head = med_curve(merged, "test_ll", lambda t: t.startswith("em") and t[2:].isdigit())
                return head + [q for q in med_curve(C_[specs[0]], "test_ll", isem) if not head or q[0] > head[-1][0]]
            aspec = next((s for s in C_ if s.startswith("A:")), None)
            series = [("EM from random rows", COL["em"], em_curve(False), None, 1.6),
                      ("EM from k-means++", COL["empp"], em_curve(True), None, 1.2),
                      ("e-means + EM steps", COL["A"], med_curve(C_[aspec], "test_ll", lambda t: t.startswith("em") and t[2:].isdigit()) if aspec else [], None, 1.2),
                      ("Online EM (tuned)", COL["oem"], finals(C_, "oem:T=%d,bf=30,kappa=0.6", "test_ll"), "o", 1.2),
                      ("miniREM, size rule", COL["mass"], finals(C_, "eem:T=%d,rev=1", "test_ll"), "o", 1.2),
                      ("miniREM", COL["method"], finals(C_, "eem:T=%d", "test_ll"), "o", 1.8)]
            for name, col, pts, mk, lw in series:
                if pts:
                    xs, ys = zip(*pts)
                    ax.plot(xs, ys, "-", color=col, lw=lw, marker=mk, ms=3.6, mec=SURFACE, mew=0.7, label=name, zorder=4 if name == "miniREM" else 2)
            a = A[ck]
            stop = float(np.median([r["stopTe"] for r in a["ref"].values()]))
            end = float(np.median([r["endTe"] for r in a["ref"].values() if "endTe" in r]))
            meth = dict(finals(C_, "eem:T=%d", "test_ll"))
            top = max([end, stop] + list(meth.values()))
            low = min(meth.get(2, stop), stop)
            span = max(top - low, 1e-3)
            ax.axhline(stop, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
            ax.set_ylim(low - 0.9 * span, top + 0.25 * span)
            ax.set_xscale("log")
            ax.set_xlim(0.9, 400)
            ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 300])
            ax.set_xticklabels(["1", "2", "5", "10", "20", "", "100", "300"])
            ax.minorticks_off()
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(colors=INK2, length=0, labelsize=7.5)
            ax.set_title("%s, K = %d%s" % (CELLS[ck][1], ck[1], "" if CELLS[ck][0] == "held-out" else " (dev.)"), color=INK, fontsize=8.5, loc="left")
        for ax in axes.ravel()[len(have):]:
            ax.axis("off")
        for ax in axes[-1][ncol // 2:ncol // 2 + 1]:
            ax.set_xlabel("Passes over the training data", color=INK2, fontsize=8)
        for ax in axes[:, 0]:
            ax.set_ylabel("Held-out log-likelihood", color=INK2, fontsize=8)
        h, l = axes[0, 0].get_legend_handles_labels()
        order = sorted(range(len(l)), key=lambda i: (0 if l[i] == "miniREM" else 1, i))
        fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=3, frameon=False, fontsize=7.5, handlelength=1.6, columnspacing=1.5)
        fig.tight_layout(rect=(0, 0.11 if nrow > 1 else 0.17, 1, 1))
        fig.savefig(os.path.join(paper, "figures", "curves.pdf"), metadata=PDFMETA)
        plt.close(fig)

    # dumbbell: EM passes against the method's passes to reach it
    rows = [(ck, a) for ck, a in A.items()]
    if rows:
        fig, ax = plt.subplots(figsize=(6.5, 0.2 * len(rows) + 0.75))
        ylab = []
        for i, (ck, a) in enumerate(reversed(rows)):
            per, crit = a[("reach", met(ck), "stop")]
            m = medp(per)
            x1 = a["stopP"]
            x0 = 30 if (m is None or m > 20) else m
            ax.plot([x0, x1], [i, i], "-", color=GRID, lw=2.2, zorder=1, solid_capstyle="round")
            ax.plot([x1], [i], "o", color=COL["em"], ms=5.5, mec=SURFACE, mew=0.8, zorder=3, label="Exact EM to its stop" if i == 0 else None)
            ax.plot([x0], [i], "o" if (m is not None and m <= 20) else ">", color=COL["method"], ms=5.5, mec=SURFACE, mew=0.8, zorder=3,
                    label="miniREM, passes to reach the same likelihood" if i == 0 else None)
            bys = reach_by_seed(a["val"], a["ref"], met(ck), "stop")
            rat = sorted((a["ref"][s_]["stopP"] / t_) if t_ else 0.0 for s_, t_ in bys.items())
            sv = rat[(len(rat) - 1) // 2] if rat else 0.0
            if sv:
                ax.text(190, i, "%.0f×" % sv, ha="left", va="center", fontsize=7.5, color=INK)
            ylab.append("%s, K=%d%s" % (CELLS[ck][1].replace("Synthetic uneven, overlapping", "Synth. uneven, overlap"), ck[1], "" if CELLS[ck][0] == "held-out" else "  (dev.)"))
        ndev = sum(1 for ck, a in rows if CELLS[ck][0] != "held-out")
        if 0 < ndev < len(rows):
            ax.axhline(ndev - 0.5, color=INK2, lw=0.5, zorder=1)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(ylab, fontsize=7.5, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(0.8, 330)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.text(190, len(rows) - 0.45, "fewer", ha="left", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xticks([1, 2, 3, 5, 10, 20, 50, 100])
        ax.set_xticklabels(["1", "2", "3", "5", "10", "20", "50", "100"])
        ax.minorticks_off()
        ax.grid(True, axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors=INK2, length=0, labelsize=7.5)
        late = any((lambda m: m is None or m > 20)(medp(a[("reach", met(ck), "stop")][0])) for ck, a in rows)
        ax.set_xlabel("Passes over the training data" + (" (triangle: not reached within 20)" if late else ""), color=INK2, fontsize=8)
        ax.legend(loc="lower center", bbox_to_anchor=(0.38, 1.0), ncol=2, frameon=False, fontsize=7.5)
        fig.subplots_adjust(left=0.355, right=0.985, top=0.94, bottom=0.085)
        fig.savefig(os.path.join(paper, "figures", "passes.pdf"), metadata=PDFMETA)
        plt.close(fig)
    figure_teaser(A, cells, paper)
    figure_rule(paper)


# ---- figures drawn at the printed width: the page-1 figure and the diagram of the revival rule
FS = 8.0          # label size in points, at the printed size
TEXTWIDTH = 6.5   # inches


def _saving(a, ck):
    bys = reach_by_seed(a["val"], a["ref"], met(ck), "stop")
    r = sorted((a["ref"][s]["stopP"] / t) if t else 0.0 for s, t in bys.items())
    return r[(len(r) - 1) // 2] if r else 0.0


def _clean(ax, grid="both"):
    ax.minorticks_off()
    ax.grid(True, axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=INK2, length=0, labelsize=FS - 0.5)


def figure_teaser(A, cells, paper, ck=("deep9950k", 1024)):
    """Page-1 figure: one large case against passes, and the pass counts on every held-out combination."""
    need = ("em_km:max=100", "eem:T=2", "oem:T=2,bf=30,kappa=0.6")
    if ck not in A or any(k not in cells[ck] for k in need):
        return None
    plt = _mpl()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 1.98), gridspec_kw=dict(width_ratios=[1.0, 1.12]))
    C_, a = cells[ck], A[ck]

    def med_curve(rs, pred):
        acc = {}
        for r in rs.values():
            for c in r["curve"]:
                if pred(c["tag"]) and c.get("test_ll") is not None:
                    acc.setdefault(c["tag"], []).append((c["passes"], c["test_ll"]))
        return sorted((float(np.median([p for p, _ in v])), float(np.median([y for _, y in v]))) for v in acc.values() if len(v) == len(rs))

    def finals(pat):
        return [(T, float(np.median([pt(r, "final")["test_ll"] for r in C_[pat % T].values()]))) for T in TS if (pat % T) in C_]

    em = med_curve(C_["em_km:max=100"], lambda t: t.startswith("em") and t[2:].isdigit())
    ours = finals("eem:T=%d")
    oem = finals("oem:T=%d,bf=30,kappa=0.6")
    stop = float(np.median([r["stopTe"] for r in a["ref"].values()]))
    stopP = a["stopP"]
    reach = medp(a[("reach", met(ck), "stop")][0])
    lo, hi = stop - 0.75, max(y for _, y in ours) + 0.12
    ax.axhline(stop, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.plot(*zip(*em), "-", color=COL["em"], lw=1.6, zorder=2)
    ax.plot(*zip(*oem), "-o", color=COL["oem"], lw=1.2, ms=3.6, mec=SURFACE, mew=0.7, zorder=3)
    ax.plot(*zip(*ours), "-o", color=COL["method"], lw=1.8, ms=4.2, mec=SURFACE, mew=0.7, zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(0.85, 160)
    ax.set_ylim(lo, hi)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
    _clean(ax)
    ax.set_xlabel("Passes over the training data", color=INK2, fontsize=FS)
    ax.set_ylabel("Held-out log-likelihood", color=INK2, fontsize=FS)
    ax.set_title("10 million embeddings, 1024 components", color=INK, fontsize=FS + 0.5, loc="left")
    yo = dict(ours)
    ax.text(11.5, yo[10] + 0.005, "miniREM", color=COL["method"], fontsize=FS, fontweight="bold", va="center", ha="left")
    ax.text(1.0, oem[0][1] - 0.12, "tuned online EM", color="#c2507c", fontsize=FS, va="center", ha="left")
    ex = [p for p in em if p[1] > lo + 0.25][0]
    ax.text(ex[0] * 1.3, ex[1] - 0.02, "exact EM", color=COL["em"], fontsize=FS, fontweight="bold", va="top", ha="left")
    ax.plot([stopP], [stop], "o", color=COL["em"], ms=5.5, mec=SURFACE, mew=0.8, zorder=5)
    ax.annotate("EM stops:\n%.0f passes" % stopP, (stopP, stop), xytext=(stopP * 0.95, stop - 0.17), fontsize=FS, color=INK, ha="center", va="top", linespacing=1.05,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=1, shrinkB=4))
    ax.annotate("above it after\n%d passes" % reach, (reach, yo[reach]), xytext=(reach * 1.22, stop - 0.13), fontsize=FS, color=INK, ha="left", va="center", linespacing=1.05,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=1, shrinkB=4))

    rows = [(k, v) for k, v in A.items() if CELLS[k][0] == "held-out"]
    n = len(rows)
    for i, (k, v) in enumerate(reversed(rows)):
        m = medp(v[("reach", met(k), "stop")][0])
        x1 = v["stopP"]
        bx.plot([m, x1], [i, i], "-", color=GRID, lw=2.2, zorder=1, solid_capstyle="round")
        bx.plot([x1], [i], "o", color=COL["em"], ms=5, mec=SURFACE, mew=0.8, zorder=3)
        bx.plot([m], [i], "o", color=COL["method"], ms=5, mec=SURFACE, mew=0.8, zorder=3)
        bx.text(160, i, "%.0f×" % _saving(v, k), fontsize=FS - 1, color=INK, ha="left", va="center")
    bx.set_yticks(range(n))
    bx.set_yticklabels(["%s, K=%d" % (CELLS[k][1], k[1]) for k, v in reversed(rows)], fontsize=FS - 1, color=INK)
    bx.set_xscale("log")
    bx.set_xlim(0.8, 330)
    bx.set_ylim(-0.7, n + 0.25)
    bx.set_xticks([1, 2, 5, 10, 20, 50, 100])
    bx.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
    _clean(bx, "x")
    bx.set_xlabel("Passes to reach the likelihood of exact EM", color=INK2, fontsize=FS)
    bx.set_title("All 11 held-out combinations of dataset and K", color=INK, fontsize=FS + 0.5, loc="right")
    bx.text(2, n - 0.45, "miniREM", color=COL["method"], fontsize=FS, fontweight="bold", ha="center", va="bottom")
    bx.text(118, n - 0.45, "exact EM", color=COL["em"], fontsize=FS, fontweight="bold", ha="right", va="bottom")
    bx.text(155, n - 0.45, "fewer", color=INK2, fontsize=FS - 0.5, ha="left", va="bottom")
    fig.tight_layout(w_pad=1.2, pad=0.3)
    fig.savefig(os.path.join(paper, "figures", "teaser.pdf"), metadata=PDFMETA)
    plt.close(fig)
    return dict(stopP=stopP, reach=reach, stop=stop, ours=ours, oem=oem)


def figure_rule(paper, seed=3):
    """What the revival rule prices, on a constructed two-dimensional example. Costs and gains come from the
    project's own E-step and NetGain code (gmm.py), run with full batches (step 1)."""
    import gmm
    from matplotlib.patches import Ellipse
    plt = _mpl()
    rng = np.random.RandomState(seed)
    groups = [((0.0, 0.0), 0.42, 600), ((1.9, 1.5), 0.42, 600),         # two groups under one component: the donor
              ((6.0, 0.5), 0.55, 2500),                                 # one group under two components: redundant
              ((4.9, 4.4), 0.2, 80)]                                    # a rare group with its own component
    X = np.concatenate([np.asarray(c) + s * rng.standard_normal((m, 2)) for c, s, m in groups]).astype(np.float32)
    n, reg = len(X), 1e-6
    mu = np.array([[0.95, 0.75], [5.8, 0.4], [6.2, 0.6], [4.9, 4.4]])
    var = np.array([[1.1, 0.75], [0.3, 0.3], [0.3, 0.3], [0.05, 0.05]])
    names = ["a", "j", "twin", "rare"]
    K, d = mu.shape
    p = gmm.Params(np.full(K, 1.0 / K), mu, var)
    eng = gmm.Engine(threads=1, kernel="numpy")
    ng = gmm.NetGain(K, d, seed=0, min_age=5, min_half=8.0, shrink=16.0)
    for it in range(12):                                    # full-batch EM, so that parameters and statistics agree
        st = eng.estep(X, p, ng=ng.kernel_args(p))
        N, S, Q = st.n.copy(), st.s.copy(), st.q.copy()
        ng.update(st.ng, 1.0)
        p = gmm.mstep(N, S, Q, reg, fallback=p, dead_below=0.0)
    before = p.copy()
    cost = ng.C / ng.w1                                     # corrected removal costs, nats per batch
    u = ng.U / np.sqrt((ng.U ** 2).sum(1, keepdims=True))
    Hn = ng.Hn.reshape(K, 2).copy()
    Hq = ng.H[:, :d].reshape(K, 2, d).copy()
    Hs = ng.H[:, d:].reshape(K, 2, d).copy()
    made = ng.check(N, S, Q, p, reg, 1.0, 11)
    if made != 1:
        print("no move", "cost", cost.round(1), "Hn", Hn.round(1), "w", p.w.round(4), "mu", p.mu.round(2), "var", p.var.round(3), "u", u.round(2), "log", ng.log[-1])
    assert made == 1, made
    j, a, halves = ng.last_splits[0]
    after = gmm.mstep(N, S, Q, reg, fallback=p, dead_below=0.0)
    # the gain of the donor, recomputed from the half statistics with the formula of the paper (must agree with the move)
    def gain(k):
        nh = Hn[k][:, None]
        mh = Hs[k] / nh
        vh = np.maximum(Hq[k] / nh - mh * mh, 0.0) + reg
        nt = Hn[k].sum()
        mt = Hs[k].sum(0) / nt
        vt = np.maximum(Hq[k].sum(0) / nt - mt * mt, 0.0) + reg
        vh = (nh * vh + 16.0 * vt) / (nh + 16.0)
        return float((Hn[k] * (0.5 * (np.log(vt) - np.log(vh)).sum(1) + np.log(Hn[k] / nt))).sum() - (2 * d + 1))
    G = np.array([gain(k) for k in range(K)])
    assert names[a] == "a" and names[j] in ("j", "twin"), (a, j)
    assert G[a] > cost[j] and a == int(np.argmax(G)) and j == int(np.argmin(cost))
    rare = names.index("rare")
    assert cost[rare] > G[a] and before.w[rare] < 0.1 / K        # the size rule would free it; the net-gain rule does not
    twin = [k for k in (1, 2) if k != j][0]
    ACC = COL["method"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.56))

    def ell(ax, m, v, col, lw=1.1, ls="-", z=3):
        ax.add_patch(Ellipse(m, 4 * math.sqrt(v[0]), 4 * math.sqrt(v[1]), fill=False, ec=col, lw=lw, ls=ls, zorder=z))

    for ax in axes:
        ax.plot(X[::2, 0], X[::2, 1], ".", ms=1.6, color="#b9b7b0", zorder=1, rasterized=True)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-1.7, 8.9)
        ax.set_ylim(-2.3, 5.3)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    ax = axes[0]
    for k in range(K):
        ell(ax, before.mu[k], before.var[k], ACC if k in (a, j) else INK2, 1.5 if k in (a, j) else 1.0, (0, (3, 2)) if k == j else "-")
    sd = np.sqrt(before.var[a])
    perp = np.array([-u[a][1] / sd[1], u[a][0] / sd[0]])        # direction of the cutting line in the plane
    perp = perp / np.linalg.norm(perp)
    c0 = before.mu[a]
    ax.plot([c0[0] - 1.05 * perp[0], c0[0] + 1.05 * perp[0]], [c0[1] - 1.05 * perp[1], c0[1] + 1.05 * perp[1]], "-", color=ACC, lw=1.0, zorder=4)
    f = lambda x: ("%.0f" % (round(x / 10) * 10)).replace(",", "")
    lab = dict(fontsize=FS, color=INK, linespacing=1.1, zorder=6)
    ax.text(c0[0] + 0.3, -1.3, "one component on two groups:\nsplitting it gains %s nats" % f(G[a]), ha="center", va="top", **lab)
    ax.text(3.2, before.mu[twin][1] + 1.55, "two components on one group:\nremoving one costs %s nats" % f(cost[j]), ha="left", va="bottom", **lab)
    ax.text(before.mu[rare][0] - 0.6, before.mu[rare][1], "rare group, %.1f%% of the rows:\nremoving its component\ncosts %s nats" % (100 * before.w[rare], f(cost[rare])), ha="right", va="center", **lab)
    ax.set_title("Before a check: what the rule prices", color=INK, fontsize=FS + 0.5, loc="left")
    ax = axes[1]
    for k in range(K):
        ell(ax, after.mu[k], after.var[k], ACC if k in (a, j) else INK2, 1.5 if k in (a, j) else 1.0)
    ax.annotate("", xy=after.mu[j], xytext=before.mu[j],
                arrowprops=dict(arrowstyle="-|>", color=ACC, lw=1.0, shrinkA=22, shrinkB=19, connectionstyle="arc3,rad=-0.12"), zorder=5)
    ax.text(c0[0] + 0.3, -1.3, "the freed component becomes\none half of the split", ha="center", va="top", **lab)
    ax.text(3.2, before.mu[twin][1] + 1.55, "one component is enough here", ha="left", va="bottom", **lab)
    ax.text(before.mu[rare][0] - 0.6, before.mu[rare][1], "kept, although it\nis the smallest", ha="right", va="center", **lab)
    ax.set_title("After the move (gain exceeds cost)", color=INK, fontsize=FS + 0.5, loc="left")
    fig.subplots_adjust(left=0.004, right=0.996, top=0.915, bottom=0.005, wspace=0.03)
    fig.savefig(os.path.join(paper, "figures", "rule.pdf"), dpi=300, metadata=PDFMETA)
    plt.close(fig)
    return dict(G=G.round(1).tolist(), cost=cost.round(1).tolist(), w=before.w.round(4).tolist(), move=(names[j], names[a]), n=n)


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    return plt


HELD, DEV = "#6250d6", "#8f8d86"          # dot colors of the strip charts: held-out cells, development cells
SHORT = {"Synthetic uneven, overlapping": "Synth. uneven, overlap"}


def _strip_axis(ax, lo, hi, lin=0.01, labeled=None):
    """Symmetric-log axis in nats per row: linear within +-lin, logarithmic outside."""
    ax.set_xscale("symlog", linthresh=lin, linscale=0.45)
    ax.set_xlim(lo, hi)
    ticks = [t for t in (-1000, -100, -10, -1, -0.1, 0, 0.1, 1, 10, 100, 1000) if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([("%g" % t).replace("-", "−") if (labeled is None or t in labeled) else "" for t in ticks])
    ax.minorticks_off()
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.axvline(0, color=INK2, lw=0.8, zorder=2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=INK2, length=0, labelsize=7.5)


def _dot(ax, x, y, col, filled, marker="o", ms=3.6):
    ax.plot([x], [y], marker, ms=ms, color=col, mfc=col if filled else SURFACE, mec=col, mew=0.9, zorder=3 if filled else 4, clip_on=True)


ALT_ROWS = [("Exact EM at its stop", lambda m, T: ("gap", m, "stop", T), 0),
            ("Exact EM from k-means++, at its stop", lambda m, T: ("gappp", m, "stop", T), 0),
            ("e-means + EM steps", lambda m, T: ("vs", m, "A", T), 1),
            ("Online EM, tuned", lambda m, T: ("vs", m, "oem", T), 1),
            ("Online EM, published setting", lambda m, T: ("vs", m, "oem_pub", T), 1),
            ("Incremental EM", lambda m, T: ("vs", m, "iem", T), 1),
            ("Online EM + size rule", lambda m, T: ("vs", m, "control", T), 1),
            ("miniREM with the size rule", lambda m, T: ("vs", m, "mass", T), 2),
            ("miniREM without revival", lambda m, T: ("vs", m, "norev", T), 2),
            ("miniREM without the closing step", lambda m, T: ("vs", m, "noclose", T), 2)]


def figure_alternatives(A, paper, Ts=(2, 5, 10)):
    """Strip chart: miniREM at T passes minus each alternative, one dot per dataset-K cell."""
    plt = _mpl()
    from matplotlib.lines import Line2D
    vals = {}
    for i, (name, key, grp) in enumerate(ALT_ROWS):
        for T in Ts:
            for ck, a in A.items():
                st = a.get(key(met(ck), T))
                if st is not None and math.isfinite(st["mean"]):
                    vals.setdefault((i, T), []).append((ck, st["mean"], bool(sig(st))))
    allx = [x for v in vals.values() for _, x, _ in v]
    if not allx:
        return
    lo, hi = min(-3.0, 1.6 * min(allx)), max(300.0, 1.6 * max(allx))
    n = len(ALT_ROWS)
    fig, axes = plt.subplots(1, len(Ts), figsize=(6.5, 0.36 * n + 1.0), sharey=True)
    for ax, T in zip(axes, Ts):
        _strip_axis(ax, lo, hi, labeled=(-1, 0, 1, 100))
        ax.axvspan(lo, 0, color="#f3f2ee", zorder=0, lw=0)
        for i in range(n):
            y0 = n - 1 - i
            pts = vals.get((i, T), [])
            for held in (True, False):
                grp = [(ck, x, s) for ck, x, s in pts if (CELLS[ck][0] == "held-out") == held]
                for j, (ck, x, s) in enumerate(grp):
                    off = (0.2 if held else -0.2) + 0.065 * ((j % 5) - 2)
                    _dot(ax, x, y0 + off, HELD if held else DEV, s, ms=3.2)
            if not pts:
                ax.text(0.5, y0, "not run", transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=7.5, color=INK2)
        for i in range(1, n):
            if ALT_ROWS[i][2] != ALT_ROWS[i - 1][2]:
                ax.axhline(n - i - 0.5, color=INK2, lw=0.5, zorder=1)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_title("%d passes" % T, color=INK, fontsize=8.5, loc="left")
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([r[0] for r in reversed(ALT_ROWS)], fontsize=7.5, color=INK)
    fig.supxlabel("Log-likelihood of miniREM minus that of the alternative, nats per row (right of zero: miniREM ahead)", color=INK2, fontsize=7.5, y=0.012)
    hs = [Line2D([], [], marker="o", ls="", ms=4, color=HELD, label="Held-out combination"), Line2D([], [], marker="o", ls="", ms=4, color=DEV, label="Development combination"),
          Line2D([], [], marker="o", ls="", ms=4, mfc=SURFACE, mec=INK2, color=INK2, label="Hollow: not significant")]
    fig.legend(handles=hs, loc="upper center", ncol=3, frameon=False, fontsize=7.5, handletextpad=0.3, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94), w_pad=0.6)
    fig.savefig(os.path.join(paper, "figures", "equal.pdf"), metadata=PDFMETA)
    plt.close(fig)


ABL_FIG = [("Revival rule", ["debias=0", "freeze=1", "shrink=0", "shrink=64", "minage=1", "minage=20", "minhalf=2", "minhalf=32",
                             "check=1", "check=2", "check=10", "check=20", "freed=merge", "freed=share"]),
           ("Scaling laws", ["batch/4", "batch*4", "alpha/2", "alpha/4", "alpha*2"]),
           ("Start", ["pp=1"])]
ABL_MARK = ["o", "s", "^", "D", "v", "P", "X", "*"]


def figure_ablations(tabs, paper):
    """Strip chart of the constants: variant minus default on the development cells, one panel per budget."""
    plt = _mpl()
    from matplotlib.lines import Line2D
    Ts = sorted(tabs)
    if not Ts:
        return
    names = {opt: name.replace("$\\div", "÷").replace("$\\times", "×").replace("$", "") for name, opt in ABL_ROWS}
    rows = [(g, o) for g, opts in ABL_FIG for o in opts if any((o, ck) in tabs[T][1] for T in Ts for ck in tabs[T][0])]
    cols = [ck for ck in CELLS if any(ck in tabs[T][0] for T in Ts)]
    allx = [st["mean"] for T in Ts for (o, ck), st in tabs[T][1].items() if any(o == r[1] for r in rows) and math.isfinite(st["mean"])]
    lo, hi = 1.6 * min(allx + [-1.0]), 1.6 * max(allx + [1.0])
    n = len(rows)
    fig, axes = plt.subplots(1, len(Ts), figsize=(6.5, 0.235 * n + 1.2), sharey=True, squeeze=False)
    for ax, T in zip(axes[0], Ts):
        _strip_axis(ax, lo, hi)
        ax.axvspan(lo, 0, color="#f3f2ee", zorder=0, lw=0)
        for i, (g, o) in enumerate(rows):
            y0 = n - 1 - i
            xs_ = [tabs[T][1][(o, ck)]["mean"] for ck in cols if (o, ck) in tabs[T][1] and math.isfinite(tabs[T][1][(o, ck)]["mean"])]
            if xs_:
                ax.plot([min(xs_), max(xs_)], [y0, y0], "-", color="#d2d0c8", lw=3.2, solid_capstyle="round", zorder=1)
            for j, ck in enumerate(cols):
                st = tabs[T][1].get((o, ck))
                if st is not None and math.isfinite(st["mean"]):
                    _dot(ax, st["mean"], y0 + 0.11 * (j - (len(cols) - 1) / 2) / 1.2, INK2, bool(sig(st)), ABL_MARK[j % len(ABL_MARK)], 4.2)
            if i and rows[i - 1][0] != g:
                ax.axhline(y0 + 0.5, color=INK2, lw=0.5, zorder=1)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_title("%d passes" % T, color=INK, fontsize=8.5, loc="left")
    axes[0, 0].set_yticks(range(n))
    axes[0, 0].set_yticklabels([names[o] for g, o in reversed(rows)], fontsize=7.5, color=INK)
    fig.supxlabel("Log-likelihood of the variant minus that of the default, nats per row (left of zero: the variant is worse)", color=INK2, fontsize=7.5, y=0.012)
    hs = [Line2D([], [], marker=ABL_MARK[j % len(ABL_MARK)], ls="", ms=4, color=INK2, label="%s, K=%d" % (SHORT.get(CELLS[ck][1], CELLS[ck][1]), ck[1])) for j, ck in enumerate(cols)]
    hs.append(Line2D([], [], marker="o", ls="", ms=4, mfc=SURFACE, mec=INK2, color=INK2, label="Hollow: not significant"))
    fig.legend(handles=hs, loc="upper center", ncol=4, frameon=False, fontsize=7.5, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.925), w_pad=0.8)
    fig.savefig(os.path.join(paper, "figures", "ablations.pdf"), metadata=PDFMETA)
    plt.close(fig)


def figure_seconds(rows, paper):
    """Seconds of exact EM to its stop against seconds of miniREM at 2, 5 and 10 passes (timing run)."""
    plt = _mpl()
    from matplotlib.lines import Line2D
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(5.85, 0.36 * len(rows) + 1.05))
    ylab = []
    for i, (ck, es, ours, reach) in enumerate(reversed(rows)):
        xs = [es] + list(ours.values())
        ax.plot([min(xs), max(xs)], [i, i], "-", color=GRID, lw=2.2, zorder=1, solid_capstyle="round")
        ax.plot([es], [i], "o", color=COL["em"], ms=5.5, mec=SURFACE, mew=0.8, zorder=3)
        best = None
        for T, x in ours.items():
            ok = reach is not None and T >= reach
            ax.plot([x], [i], "o", ms=5.5, color=COL["method"], mfc=COL["method"] if ok else SURFACE, mec=COL["method"] if not ok else SURFACE, mew=0.9, zorder=4)
            ax.text(x, i + 0.3, "%d" % T, ha="center", va="bottom", fontsize=7.5, color=INK2)
            if ok and best is None:
                best = x
        if best is not None:
            r = es / best
            ax.text(max(xs) * 1.18, i, ("%.0f×" % r) if r >= 10 else ("%.1f×" % r), ha="left", va="center", fontsize=7.5, color=INK)
        ylab.append("%s, K=%d%s" % (SHORT.get(CELLS[ck][1], CELLS[ck][1]), ck[1], "" if CELLS[ck][0] == "held-out" else "  (dev.)"))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(ylab, fontsize=7.5, color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=INK2, length=0, labelsize=7.5)
    x0, x1 = ax.get_xlim()
    ticks = [t for t in (0.1, 1, 10, 100, 1000, 10000) if x0 <= t <= x1]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["%g" % t for t in ticks])
    ax.set_xlim(x0, x1 * 1.5)
    ax.set_xlabel("Seconds (8 threads)", color=INK2, fontsize=8)
    hs = [Line2D([], [], marker="o", ls="", ms=5, color=COL["em"], label="Exact EM to its stop"),
          Line2D([], [], marker="o", ls="", ms=5, color=COL["method"], label="miniREM at 2, 5, and 10 passes"),
          Line2D([], [], marker="o", ls="", ms=5, mfc=SURFACE, mec=COL["method"], color=COL["method"], label="Hollow: budget does not reach EM")]
    ax.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=3, frameon=False, fontsize=7.5, handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(paper, "figures", "seconds.pdf"), metadata=PDFMETA)
    plt.close(fig)


ABL_ROWS = [("No warm-up correction", "debias=0"), ("No moves in the last pass", "freeze=1"),
            ("Shrinkage 0 (default 16)", "shrink=0"), ("Shrinkage 64", "shrink=64"),
            ("Minimum age 1 (default 5)", "minage=1"), ("Minimum age 20", "minage=20"),
            ("Minimum half 2 (default 8)", "minhalf=2"), ("Minimum half 32", "minhalf=32"),
            ("Check period 1 (default 5)", "check=1"), ("Check period 2", "check=2"), ("Check period 10", "check=10"),
            ("Check period 20", "check=20"), ("Freed mass merged", "freed=merge"), ("Freed mass shared", "freed=share"),
            ("Batch $\\div4$", "batch/4"), ("Batch $\\times4$", "batch*4"), ("Peak step $\\div2$", "alpha/2"),
            ("Peak step $\\div4$", "alpha/4"), ("Peak step $\\times2$", "alpha*2"),
            ("No closing step", "closing=0"), ("Size rule", "rev=1"), ("No revival", "rev=0"),
            ("k-means++ initialization", "pp=1")]


def ablation_tables(cells, paper, Ts=(2, 10)):
    """Variant minus default, paired by seed, one table per budget; cells = load() of the ablation records."""
    from final_analysis import paired
    order = [ck for ck in CELLS if ck in cells]
    tabs = {}
    for T in Ts:
        base = "eem:T=%d" % T
        cols, table = [], {}
        for ck in order:
            C = cells[ck]
            if base not in C:
                continue
            cols.append(ck)
            metric = LLKEY[met(ck)]
            d0 = {s: pt(r, "final")[metric] for s, r in C[base].items()}
            b0 = next(iter(C[base].values()))["result"]
            for spec, rs in C.items():
                if not spec.startswith(base + ","):
                    continue
                opt = spec[len(base) + 1:]
                if opt.startswith("batch="):
                    ratio = float(opt[6:]) / b0["batch"]
                    opt = "batch/4" if ratio < 1 else "batch*4"
                elif opt.startswith("alpha0="):
                    ratio = float(opt[7:]) / b0["alpha0"]
                    opt = "alpha*2" if ratio > 1.5 else ("alpha/2" if ratio > 0.37 else "alpha/4")
                table[(opt, ck)] = paired({s: pt(r, "final")[metric] for s, r in rs.items()}, d0)
        if not cols:
            continue
        tabs[T] = (cols, table)
        half = (len(cols) + 1) // 2
        panels = [cols[:half], cols[half:]] if len(cols) > 3 else [cols]
        shown = [(name, opt) for name, opt in ABL_ROWS if any(dnum(table.get((opt, ck))) != "--" for ck in cols)]
        L = [_head(sep="7pt"), r"\begin{tabular}{l" + "r" * len(panels[0]) + r"}\toprule"]
        for i, pc in enumerate(panels):
            if i:
                L.append(r"\bottomrule\addlinespace[8pt]\toprule")
            L.append("Variant & " + " & ".join("%s, %d" % (nm(ck), ck[1]) for ck in pc) + r"\\\midrule")
            for name, opt in shown:
                L.append(name + " & " + " & ".join([dnum(table.get((opt, ck))) for ck in pc] + [""] * (len(panels[0]) - len(pc))) + r"\\")
        L += [r"\bottomrule\end{tabular}",
              r"\caption{Ablations at $T=%d$ on development data: variant minus default, held-out rows (training subsample for the dataset marked $\dagger$), nats per row; mean over five seeds, standard error in brackets; bold: paired $t$-test, $p<0.05$, unadjusted. Columns are dataset and $K$, in two panels. A dash marks a variant that was not run: the peak step was divided by four where it is at least $0.5$ and doubled where it is below. The k-means++ initialization costs $2+\lfloor\ln K\rfloor$ additional passes, which are not charged here.}\label{tab:abl%d}" % (T, T),
              r"\end{table}"]
        open(os.path.join(paper, "tables", "ablations_T%d.tex" % T), "w").write("\n".join(L) + "\n")
    figure_ablations(tabs, paper)
    print("wrote ablation tables for", len(order), "cells")


def onehot_table(rows_path, paper):
    """Per-row view of the datasets with one-hot columns: median held-out row and rows below -1000 nats."""
    import json
    acc = {}
    from final_analysis import lines
    for line in lines(rows_path):
        try:
            j = json.loads(line)
        except Exception:
            continue
        if j["dataset"] in ONEHOT:
            tag = "final" if j["tag"] == "final" else "stop"
            acc.setdefault((j["dataset"], j["spec"], tag), {})[j["seed"]] = (j["median"], j["below_m1000"], j["mean"])
    arms = [("EM, conventional stop", "em_km:max=300", "stop"), ("EM from k-means++, stop", "em_km:max=300,pp=1", "stop"),
            ("\\ours{}, $T=2$", "eem:T=2", "final"), ("\\ours{}, $T=5$", "eem:T=5", "final"), ("\\ours{}, $T=10$", "eem:T=10", "final"),
            ("Size rule, $T=2$", "eem:T=2,rev=1", "final"), ("Size rule, $T=10$", "eem:T=10,rev=1", "final")]
    names = {"kdd_z": "KDD Cup 99", "census_z": "US Census 1990", "covtype_z": "Covertype"}
    L = [_head(r"\small", "4pt", "t"),
         r"\begin{tabular}{llrrr}\toprule",
         r"Dataset & Arm & Median row & Mean & Rows below $-1000$, per seed\\\midrule"]
    for ds in ONEHOT:
        first = True
        for label, spec, tag in arms:
            v = {s: x for s, x in acc.get((ds, spec, tag), {}).items() if s < 5}
            if not v:
                continue
            ss = sorted(v)
            med = float(np.median([v[s][0] for s in ss]))
            mean = float(np.median([v[s][2] for s in ss]))
            L.append(r"%s & %s & %.2f & %s & %s\\" % (names[ds] if first else "", label, med,
                                                       ("%.2f" % mean) if abs(mean) < 1e4 else (r"$%.1f\times10^{%d}$" % (mean / 10 ** int(math.floor(math.log10(abs(mean)))), int(math.floor(math.log10(abs(mean)))))),
                                                       "/".join(str(v[s][1]) for s in ss)))
            first = False
        L.append(r"\addlinespace")
    L += [r"\bottomrule\end{tabular}",
          r"\caption{Held-out rows of the three datasets with one-hot columns, seeds 0 to 4: the median over seeds of the median row and of the mean, and the number of the 10{,}000 held-out rows below $-1000$ nats in each seed. On KDD and Covertype, a single such row moves the mean by more than the differences between arms.}\label{tab:onehot}",
          r"\end{table}"]
    open(os.path.join(paper, "tables", "onehot.tex"), "w").write("\n".join(L) + "\n")
    print("wrote the one-hot table")


def timing_table(tcells, A, paper):
    """Clean timing run: one process at a time, 8 threads. Seconds are fit seconds without evaluation, medians over seeds."""
    L = [_head(),
         r"\begin{tabular}{lrrrrrrrrrr}\toprule",
         r" & & \multicolumn{2}{c}{EM to its stop} & \multicolumn{3}{c}{\ours{}, seconds} & Seconds per pass, & \multicolumn{2}{c}{Budget that reaches EM} & Host\\\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){9-10}",
         r"Dataset & $K$ & passes & seconds & $T=2$ & $T=5$ & $T=10$ & ours / EM & $T$ & time saving & load\\\midrule"]
    num = {}
    savings = []
    frows = []
    for ck in CELLS:
        if ck not in tcells:
            continue
        C = tcells[ck]
        em = next((s for s in C if s.startswith("em_km")), None)
        if em is None or "eem:T=10" not in C:
            continue
        stopP, stopS, loads = [], [], []
        for r in C[em].values():
            c = next((c for c in r["curve"] if c.get("stop_1e3")), None) or pt(r, "final")
            stopP.append(c["passes"])
            stopS.append(c["secs_fit"])
            loads.append(r["load_before"])
        es, ep = float(np.median(stopS)), float(np.median(stopP))
        ours = {T: float(np.median([pt(r, "final")["secs_fit"] for r in C["eem:T=%d" % T].values()])) for T in (2, 5, 10)}
        ratio = (ours[10] / 10.0) / (es / ep)
        reach = medp(A[ck][("reach", met(ck), "stop")][0]) if ck in A else None
        Tstar = next((T for T in (2, 5, 10) if reach is not None and T >= reach), None)
        sav = es / ours[Tstar] if Tstar else None
        frows.append((ck, es, ours, reach if (reach is not None and reach <= 20) else None))
        if sav:
            savings.append(sav)
        f = lambda x: ("%.0f" % x) if x >= 10 else ("%.1f" % x if x >= 1 else "%.2f" % x)
        L.append(r"%s & %d & %.0f & %s & %s & %s & %s & %.2f & %s & %s & %.0f\\" % (
            nm(ck), ck[1], ep, f(es), f(ours[2]), f(ours[5]), f(ours[10]), ratio,
            ("%d" % Tstar) if Tstar else r"$>$10", (r"%.1f$\times$" % sav) if sav else "--", float(np.median(loads))))
        key = "%s-%d" % (ck[0].replace(":", "-"), ck[1])
        num[key + ".time.em"] = f(es)
        num[key + ".time.saving"] = ("%.1f" % sav) if sav else "n/a"
        num[key + ".time.ratio"] = "%.2f" % ratio
        for T in (2, 5, 10):
            num[key + ".time.T%d" % T] = f(ours[T])
    L += [r"\bottomrule\end{tabular}",
          r"\caption{Wall-clock time in the timing experiment: one process at a time, 8 threads, medians over three seeds (one for DEEP 10M); fit seconds without evaluation. EM: ten k-means passes and EM iterations to scikit-learn's stopping rule. \emph{Budget that reaches EM}: the smallest timed budget not below the per-seed median of \cref{tab:main}, and EM's seconds divided by the method's at that budget. The ratio of seconds per pass is taken at $T=10$. \emph{Host load}: load average of the shared host when the run started, from other users' jobs (64 cores, 128 hardware threads). The dataset marked $\dagger$ uses the training subsample to decide which budget reaches EM.}\label{tab:time}",
          r"\end{table}"]
    open(os.path.join(paper, "tables", "timing.tex"), "w").write("\n".join(L) + "\n")
    figure_seconds(frows, paper)
    # ---- the alternatives in the same timing run: seconds, and held-out value against EM at its stop
    arms = [("\\shortstack{\\ours{}\\\\$T=2$}", "eem:T=2"), ("\\shortstack{\\ours{}\\\\$T=5$}", "eem:T=5"), ("\\shortstack{Size rule\\\\$T=5$}", "eem:T=5,rev=1"),
            ("\\shortstack{Online EM\\\\5 passes}", "oem:T=5,bf=30,kappa=0.6"), ("\\shortstack{e-means + EM\\\\7 passes}", "A:ep=2,max=5")]
    M = [_head(),
         r"\begin{tabular}{lr r" + " rr" * len(arms) + r"}\toprule",
         r" & & EM & " + " & ".join(r"\multicolumn{2}{c}{%s}" % a for a, _ in arms) + r"\\" + "".join(r"\cmidrule(lr){%d-%d}" % (4 + 2 * i, 5 + 2 * i) for i in range(len(arms))),
         r"Dataset & $K$ & s & " + " & ".join(r"s & vs EM" for _ in arms) + r"\\\midrule"]
    perpass = {s: [] for _, s in arms}
    for ck in CELLS:
        if ck not in tcells:
            continue
        C = tcells[ck]
        em = next((s for s in C if s.startswith("em_km")), None)
        if em is None or any(s not in C for _, s in arms):
            continue
        stop, stopS = {}, []
        for sd, r in C[em].items():
            c = next((c for c in r["curve"] if c.get("stop_1e3")), None) or pt(r, "final")
            stop[sd] = c["test_ll"]
            stopS.append(c["secs_fit"])
        f = lambda x: ("%.0f" % x) if x >= 10 else ("%.1f" % x if x >= 1 else "%.2f" % x)
        cols = []
        for _, s in arms:
            secs = float(np.median([pt(r, "final")["secs_fit"] for r in C[s].values()]))
            d = float(np.mean([pt(r, "final")["test_ll"] - stop[sd] for sd, r in C[s].items() if sd in stop]))
            nd = 3 if abs(d) < 1 else (2 if abs(d) < 10 else 1)
            cols += [f(secs), (("%+." + str(nd) + "f") % d).replace("-", "$-$").replace("+", "$+$")]
            perpass[s].append(float(np.median([r["secs_per_pass"] for r in C[s].values()])) / float(np.median([r["secs_per_pass"] for r in C["eem:T=5"].values()])))
        M.append(r"%s & %d & %s & %s\\" % (CELLS[ck][1], ck[1], f(float(np.median(stopS))), " & ".join(cols)))
    M += [r"\bottomrule\end{tabular}",
          r"\caption{The alternatives in the timing run of \cref{tab:time}: fit seconds (median over seeds) and held-out log-likelihood minus that of EM at its conventional stop in the same seed (mean over seeds; three seeds, one for DEEP 10M, so no test is made). Held-out rows are used for every dataset in this table.}\label{tab:timealt}",
          r"\end{table}"]
    open(os.path.join(paper, "tables", "timing_alt.tex"), "w").write("\n".join(M) + "\n")
    for s, tag in (("eem:T=5,rev=1", "mass"), ("oem:T=5,bf=30,kappa=0.6", "oem"), ("A:ep=2,max=5", "A")):
        if perpass[s]:
            num["time.perpass.%s.min" % tag], num["time.perpass.%s.max" % tag] = "%.2f" % min(perpass[s]), "%.2f" % max(perpass[s])
    if savings:
        num["time.saving.min"], num["time.saving.max"] = "%.1f" % min(savings), "%.0f" % max(savings)
    with open(os.path.join(paper, "numbers.tex"), "a") as fo:
        for k in sorted(num):
            fo.write(r"\expandafter\def\csname res@%s\endcsname{%s}" % (k, tex(num[k])) + "\n")
    print("wrote the timing table (%d cells)" % (len(L) - 6))
