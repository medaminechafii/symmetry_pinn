"""Block C: the comparison methods against our loop on the same 24 data sets (g0, cubic x noise 1/10 % x scattered/
sensors x k 0-2, N 1000). Reads finished results only, never trains. Run AFTER `experiments/final_eval.py A` (our
numbers come from results/final_eval_A.json, i.e. block A's chains on the same data sets).

Methods (results/final_C/<run>/metrics.json, matched to a data set by their config.json):
    pinn_sr_kb   PINN-SR with our known backbone (u_xx, -u u_x known form; library for g)
    pinn_sr      PINN-SR as published (whole RHS from its library; k0 only)
    deepymod_ko  DeePyMoD with the known operator moved to the left;   deepymod  DeePyMoD, whole RHS unknown
    lienlsd      symmetry discovery only (no equation): number of vectors found, true ones within TOL of its span
Wall time per job from logs/final_C/<job>.log ("elapsed <s> s"); ours = chain hours from final_eval_A.json.

    python experiments/final_eval_c.py      -> notes/final_tables/C.md + results/final_eval_C.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from symloop import train as T                                                   # noqa: E402
from symloop.equations import EQUATIONS                                          # noqa: E402

TOL = 0.1
METHODS = ["pinn_sr_kb", "pinn_sr", "deepymod_ko", "deepymod"]
JOB_KIND = {"pinn_sr_kb": "pinn_sr_kb", "pinn_sr": "pinn_sr_pub", "deepymod_ko": "deepymod_ko",
            "deepymod": "deepymod", "lienlsd": "lienlsd"}
DATA = [(s, sig, lay, k) for s in ("g0", "cubic") for sig in (1, 10) for lay in ("scattered", "sensors")
        for k in (0, 1, 2)]


def fmt(x, p=2):
    return "-" if x is None else f"{x:.{p}g}"


def job_hours(kind, s, sig, lay, k):
    log = ROOT / "logs" / "final_C" / f"C.{kind}.{s}.N1000.s{sig}.{lay}.k{k}.poly.log"
    m = re.search(r"elapsed (\d+) s", log.read_text()) if log.exists() else None
    return int(m.group(1)) / 3600 if m else None


def load_methods():
    out = {}
    for m in (T.RESULTS / "final_C").glob("*/metrics.json"):
        c = json.loads((m.parent / "config.json").read_text())
        met = json.loads(m.read_text())
        key = (met["method"], c["source"], c["sig_pct"], c["layout"], c["k"])
        assert key not in out, f"two runs for {key}: copy block C from ONE machine"
        met["hours"] = job_hours(JOB_KIND[met["method"]], *key[1:])
        out[key] = met
    return out


def ours():
    rows = json.loads((T.RESULTS / "final_eval_A.json").read_text())["chains"]
    return {(r["source"], r["sig"], r["layout"], r["k"]): r for r in rows if r["n"] == 1000}


def lienlsd_found(met, source):
    eq = EQUATIONS["burgers"]()
    true = [n for n in eq.true_symmetries(source) if n not in ("d/dx", "d/dt")]
    return sum(met["res"][n] < TOL for n in true), len(true)


def main():
    M, A = load_methods(), ours()
    rows, missing = [], []
    for s, sig, lay, k in DATA:
        a = A.get((s, sig, lay, k))
        r = dict(source=s, sig=sig, layout=lay, k=k)
        if a is None:
            missing.append(f"ours {s} s{sig} {lay} k{k}")
        else:
            r.update(base=a["base"], loop=a["loop"], oracle=a["oracle"], ours_hours=a["hours"],
                     ours_found=a["n_correct"], ours_false=a["n_false"], n_true=len(a["true"]))
        for meth in METHODS + ["lienlsd"]:
            m = M.get((meth, s, sig, lay, k))
            if m is None and not (meth == "pinn_sr" and k > 0):
                missing.append(f"{meth} {s} s{sig} {lay} k{k}")
            r[meth] = m
        rows.append(r)

    L = ["# Final experiments, block C: comparison on the same data sets (experiments/final_eval_c.py)", "",
         "N 1000. ours = block A chains (poly): base = baseline, loop = final model, oracle = true generators fixed.",
         "kb = PINN-SR known backbone, pub = PINN-SR as published (k0 only), dmko = DeePyMoD known operator,",
         "dm = DeePyMoD whole RHS. LieNLSD: true non-trivial symmetries within 0.1 of its span / number of true (d = found).",
         ""]
    if missing:
        L += [f"MISSING ({len(missing)}): " + "; ".join(missing), ""]
    for metric, lab, scale in (("rhs_err", "rhs_err (whole equation, relative)", 1), ("nu_err", "nu error %", 100),
                               ("g_err", "g_err (RMS over the true u values)", 1)):
        L += [f"## {lab}", "", "| source | noise | layout | k | base | loop | oracle | kb | pub | dmko | dm |",
              "|" + "---|" * 11]
        for r in rows:
            get = lambda d: None if d is None else d[metric] * scale
            vals = [get(r.get(x)) for x in ("base", "loop", "oracle")] + [get(r[m]) for m in METHODS]
            L.append(f"| {r['source']} | {r['sig']} % | {r['layout']} | {r['k']} | " + " | ".join(map(fmt, vals)) + " |")
        L.append("")
    L += ["## Discovered terms / symmetries", "",
          "| source | noise | layout | k | ours: true found / false (of n) | kb terms | pub terms | dmko terms | dm terms "
          "| LieNLSD true / d |", "|" + "---|" * 10]
    for r in rows:
        terms = [", ".join(r[m]["terms"]) if r[m] else "-" for m in METHODS]
        li = r["lienlsd"]
        lt = f"{lienlsd_found(li, r['source'])[0]}/{lienlsd_found(li, r['source'])[1]} (d {li['d']})" if li else "-"
        of = f"{r['ours_found']} / {r['ours_false']} (of {r['n_true']})" if "loop" in r else "-"
        L.append(f"| {r['source']} | {r['sig']} % | {r['layout']} | {r['k']} | {of} | " + " | ".join(terms) + f" | {lt} |")
    L += ["", "## Summary per source, noise, layout (median over k; rhs_err; wins = data sets where our loop's rhs_err "
          "is lower than the method's)", "", "| source | noise | layout | loop | kb | pub (k0) | dmko | dm | "
          "loop wins vs kb / pub / dmko / dm | median hours ours / kb / pub / dmko / dm / lienlsd |", "|" + "---|" * 10]
    for s in ("g0", "cubic"):
        for sig in (1, 10):
            for lay in ("scattered", "sensors"):
                R = [r for r in rows if (r["source"], r["sig"], r["layout"]) == (s, sig, lay)]
                med = lambda xs: (float(np.median(xs)) if xs else None)
                col = lambda m: med([r[m]["rhs_err"] for r in R if r[m]])
                wins = []
                for m in METHODS:
                    pair = [(r["loop"]["rhs_err"], r[m]["rhs_err"]) for r in R if r[m] and "loop" in r]
                    wins.append(f"{sum(a < b for a, b in pair)}/{len(pair)}")
                hrs = [med([r["ours_hours"] for r in R if r.get("ours_hours")])] + \
                      [med([r[m]["hours"] for r in R if r[m] and r[m]["hours"]]) for m in METHODS + ["lienlsd"]]
                L.append(f"| {s} | {sig} % | {lay} | {fmt(med([r['loop']['rhs_err'] for r in R if 'loop' in r]))} | "
                         + " | ".join(fmt(col(m)) for m in METHODS) + f" | {' / '.join(wins)} | "
                         + " / ".join(fmt(h) for h in hrs) + " |")
    out = ROOT / "notes" / "final_tables" / "C.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    (T.RESULTS / "final_eval_C.json").write_text(json.dumps(rows, indent=1, default=str))
    print("\n".join(L))
    print("wrote", out)


if __name__ == "__main__":
    main()
