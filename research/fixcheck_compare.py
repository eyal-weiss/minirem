"""Compares the fix-check runs (the frozen engine with code/variants/fix1_*.patch applied) with the frozen
records of the same cell, seed and host: the method at T = 2, 5, 10.

    python fixcheck_compare.py ../results/final ../results/fixcheck_KP [--paper ../paper]

Prints one line per cell and budget; with --paper writes tables/fixcheck.tex and appends numbers to numbers.tex.
"""
import math
import os
import sys

import numpy as np

import final_analysis as fa
from final_paper import met, nm, dnum, tex, LLKEY, SHORT

TSF = (2, 5, 10)


def cell(c):
    """a difference for the table; a plain 0 when every seed is identical"""
    if c is None:
        return "--"
    if c["mean"] == 0 and not (math.isfinite(c["se"]) and c["se"] > 0):
        return "0"
    return dnum(c, star=False)


def main():
    frozen, fixed = fa.load(sys.argv[1]), fa.load(sys.argv[2])
    frozen = frozen[0] if isinstance(frozen, tuple) else frozen
    fixed = fixed[0] if isinstance(fixed, tuple) else fixed
    paper = sys.argv[sys.argv.index("--paper") + 1] if "--paper" in sys.argv else None
    rows, num = [], {}
    tot = ident = flips = flip_n = 0
    worst = (0.0, None)
    outside = []
    hosts = set()
    for ck in fa.ORDER:
        if ck not in fixed or ck not in frozen:
            continue
        m = met(ck)
        ref = fa.references(frozen[ck])
        key = "stop" + ("Te" if m == "te" else "Tr")
        cols, idn, nseed, mv = [], [], 0, []
        for T in TSF:
            spec = "eem:T=%d" % T
            F, X = frozen[ck].get(spec, {}), fixed[ck].get(spec, {})
            ss = sorted(set(F) & set(X))
            if not ss:
                cols.append(None)
                idn.append("--")
                continue
            nseed = max(nseed, len(ss))
            f = {s: fa.pt(F[s], "final")[LLKEY[m]] for s in ss}
            x = {s: fa.pt(X[s], "final")[LLKEY[m]] for s in ss}
            same = sum(1 for s in ss if all(fa.pt(F[s], "final")[k] == fa.pt(X[s], "final")[k] for k in ("test_ll", "trainsub_ll"))
                       and F[s]["result"].get("n_splits") == X[s]["result"].get("n_splits"))
            st = fa.paired(x, f)
            tot += len(ss)
            ident += same
            hosts |= {X[s].get("host") for s in ss}
            for s in ss:
                if s in ref and key in ref[s]:
                    flip_n += 1
                    flips += int((f[s] >= ref[s][key]) != (x[s] >= ref[s][key]))
            if abs(st["mean"]) > abs(worst[0]):
                worst = (st["mean"], (ck, T, st))
            if math.isfinite(st["se"]) and st["se"] > 0 and abs(st["mean"]) > 2 * st["se"] and abs(st["mean"]) > 0.01:
                outside.append((ck, T, st))
            cols.append(st)
            idn.append("%d" % same)
            mv.append((float(np.median([F[s]["result"].get("n_splits", 0) for s in ss])), float(np.median([X[s]["result"].get("n_splits", 0) for s in ss]))))
            print("%-28s K=%-5d T=%-2d seeds %d identical %d  fixed minus frozen %+.4f +- %.4f  moves %.0f -> %.0f" % (
                ck[0], ck[1], T, len(ss), same, st["mean"], st["se"] if math.isfinite(st["se"]) else 0.0, mv[-1][0], mv[-1][1]))
        rows.append((ck, nseed, idn, cols, mv))
    print("runs %d, identical %d, flips of 'at least EM' %d of %d, largest mean difference %+.4f, outside noise and above 0.01: %d" % (
        tot, ident, flips, flip_n, worst[0], len(outside)))
    if not paper or not rows:
        return
    L = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}",
         r"\resizebox{\linewidth}{!}{\begin{tabular}{lrrrrrrr}\toprule",
         r" & & & Identical runs & \multicolumn{3}{c}{Corrected minus frozen} & Moves at $T=5$\\\cmidrule(lr){5-7}",
         r"Dataset & $K$ & Seeds & $T=2$ / 5 / 10 & $T=2$ & $T=5$ & $T=10$ & frozen $\to$ corrected\\\midrule"]
    for lab in ("held-out", "development"):
        L.append(r"\multicolumn{8}{l}{\emph{%s}}\\" % ("Held-out datasets" if lab == "held-out" else "Development datasets"))
        for ck, nseed, idn, cols, mv in rows:
            if fa.CELLS[ck][0] != lab:
                continue
            m5 = mv[1] if len(mv) > 1 else (mv[0] if mv else (0, 0))
            L.append(r"%s & %d & %d & %s & %s & %.0f $\to$ %.0f\\" % (nm(ck), ck[1], nseed, " / ".join(idn),
                                                                  " & ".join(cell(c) for c in cols), m5[0], m5[1]))
        if lab == "held-out":
            L.append(r"\midrule")
    L += [r"\bottomrule\end{tabular}}",
          r"\caption{The two implementation defects: the method rerun with both corrected, against the frozen records of the same seed on the same machine. \emph{Identical runs}: seeds whose likelihoods and number of moves are equal to the last digit. Differences are means over seeds in nats per row, 0 where every seed is identical (held-out rows; training subsample for datasets marked $\dagger$), standard error in brackets. \emph{Moves}: median number of moves in a run.}\label{tab:fixcheck}",
          r"\end{table}"]
    # this table is set in the technical report at full width: full dataset names, standard errors at the usual small size
    body = "\n".join(L).replace(r"{\fontsize{6}{7}\selectfont(", r"{\scriptsize(")
    for full, short in SHORT.items():
        body = body.replace(short, full)
    open(os.path.join(paper, "tables", "fixcheck.tex"), "w").write(body + "\n")
    num["fix.runs"] = str(tot)
    num["fix.identical"] = str(ident)
    num["fix.cells"] = str(len(rows))
    num["fix.flips"] = str(flips)
    num["fix.flipn"] = str(flip_n)
    num["fix.maxabs"] = ("%.3f" % abs(worst[0])) if abs(worst[0]) < 1 else ("%.2f" % abs(worst[0]))
    if worst[1]:
        num["fix.maxabs.where"] = "%s at $K=%d$, $T=%d$" % (fa.CELLS[worst[1][0]][1], worst[1][0][1], worst[1][1])
        num["fix.maxabs.signed"] = fa.fd(worst[1][2]["mean"], worst[1][2]["se"])
    num["fix.outside"] = str(len(outside))
    with open(os.path.join(paper, "numbers.tex"), "a") as fo:
        for k in sorted(num):
            fo.write(r"\expandafter\def\csname res@%s\endcsname{%s}" % (k, tex(num[k])) + "\n")
    print("wrote the fix-check table (%d cells)" % len(rows))


if __name__ == "__main__":
    main()
