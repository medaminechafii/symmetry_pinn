"""Paper-style summary of the MLP0 block: per source and noise level, median over k 0-2 (min-max) of rhs_err, g_err
and nu error for baseline / loop (final model) / oracle / UPINN. Reads results/final_eval_mlp.json only.
Writes notes/final_tables/mlp_summary.md"""
import json, numpy as np
R = "/Users/mohamedaminechafii/research/symmetry-pinn"
d = json.load(open(f"{R}/results/final_eval_mlp.json"))
rows, up = d["chains"], d["upinn"]
SRC = ["g0", "burgers_const", "cubic", "rd_cubic", "cubic_e01"]
ARMS = ["base", "loop", "oracle", "upinn"]
def cell(v, pct=False):
    v = np.array(v) * (100 if pct else 1)
    f = (lambda x: f"{x:.2g}") if pct else (lambda x: f"{x:.1e}")
    return f"{f(np.median(v))} ({f(v.min())}-{f(v.max())})"
out = ["# MLP0 block: summary (median over k 0-2, (min-max)); N 1000, scattered", "",
       "Loop = the chain's final model (the baseline when nothing was accepted or the combined model failed the test).",
       "Oracle = baseline setup + the true generators fixed (= baseline for cubic_e01, which has no non-trivial symmetry).", ""]
for metric, pct, lab in (("rhs_err", False, "rhs_err (whole equation, relative)"), ("g_err", False, "g_err (RMS over the true u values)"),
                         ("nu_err", True, "nu error %")):
    out += [f"## {lab}", "", "| source | noise | baseline | loop | oracle | UPINN | loop < base |", "|---|---|---|---|---|---|---|"]
    for s in SRC:
        for sig in (1, 10):
            ch = sorted([r for r in rows if r["source"] == s and r["sig"] == sig], key=lambda r: r["k"])
            vals = {a: [r[a][metric] for r in ch] for a in ARMS[:3]}
            vals["upinn"] = [up[f"{s}_s{sig}_k{r['k']}"][metric] for r in ch]
            better = sum(r["loop"][metric] < r["base"][metric] * 0.99 for r in ch)
            worse = sum(r["loop"][metric] > r["base"][metric] * 1.01 for r in ch)
            out.append(f"| {s} | {sig} % | " + " | ".join(cell(vals[a], pct) for a in ARMS) + f" | {better}/{len(ch)} (worse {worse}) |")
    out.append("")
open(f"{R}/notes/final_tables/mlp_summary.md", "w").write("\n".join(out))
print("\n".join(out))
