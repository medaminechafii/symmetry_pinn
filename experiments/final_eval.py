"""Evaluation of the final experiments (notes/final_experiments.md). Reads finished results only, never trains.

Per loop chain (results/final_<block>/loop_*):
    accepted vectors and their distance to span{true generators incl. d/dx, d/dt} (sin of the angle, in the chain's
    scaled coordinates as the loop's own res; < TOL = correct)
    rhs_err, g_err, nu_err of the baseline B (better of 2 seeds), the loop's final model and the oracle
    wall time of the chain (first to last log.jsonl time stamp; the oracle afterwards is not included)
Per UPINN run (block mlp): the same metrics, on the same data set.
Ground truth: compare/evaluate.py on the dense exact solution of experiment k.

    python experiments/final_eval.py mlp kdv          -> notes/final_tables/<block>.md + results/final_eval_<block>.json
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import compare.oracle as O                                                       # noqa: E402
from compare import evaluate as E                                                # noqa: E402
from symloop import candidates as C                                              # noqa: E402
from symloop import train as T                                                   # noqa: E402
from symloop.basis import generator_vector                                       # noqa: E402
from symloop.equations import EQUATIONS                                          # noqa: E402

TOL = 0.1          # an accepted vector within sin(angle) 0.1 of the true span counts as a true symmetry


def runs_of(base, exp):
    """(config, metrics) of every finished training on the chain's data set and arm. Found by the saved configs, not
    by recomputing run ids: the oracle's column scales are recomputed from a model and can differ in the last bits
    between machines, which changes the hash."""
    out = []
    for m in (T.RESULTS / exp).glob(f"{base.source}_N{base.n_obs}_s{base.sig_pct}_k{base.k}_{base.arm}_seed*/metrics.json"):
        c = json.loads((m.parent / "config.json").read_text())
        if c["layout"] == base.layout and c["holdout"] == base.holdout:
            out.append((T.Config(**c), json.loads(m.read_text())))
    return out


def baseline_and_oracle(base, exp, true):
    """As compare.oracle: B = better of the base seeds (held-out error); oracle = B's setup + the true generators,
    fixed (learn_gen False). Without non-trivial true generators the oracle is the baseline."""
    runs = runs_of(base, exp)
    bases = [(c, m) for c, m in runs if c.W is None and c.mu == 0]
    assert len(bases) == 2, (base.source, len(bases))
    B = min(bases, key=lambda cm: cm[1]["err_hold"])[0]
    if not true:
        return B, B
    orc = [c for c, m in runs if c.W is not None and not c.learn_gen and c.seed == B.seed and len(c.W) == len(true)]
    assert len(orc) == 1, (base.source, base.k, len(orc))
    return B, orc[0]


def metrics(cfg, exp):
    return E.evaluate(E.ours(cfg, exp), cfg)


def chain_row(folder, exp):
    lc = json.loads((folder / "loop_config.json").read_text())
    base = T.Config(**lc["base"])
    res = json.loads((folder / "result.json").read_text())
    log = [json.loads(line) for line in open(folder / "log.jsonl")]
    eq = EQUATIONS[base.equation]()
    true = list(eq.true_symmetries(base.source))
    nontrivial = [n for n in true if n not in O.TRIVIAL]
    B, orc = baseline_and_oracle(base, exp, nontrivial)
    dists, dists_unscaled, true_dist_unscaled = [], [], {}
    if res["accepted_vectors"]:         # stored in the chain's scaled coordinates (columns / B's RMS scales)
        scale = np.array(next(c.scale for c, m in runs_of(base, exp) if c.scale is not None and c.seed == B.seed))
        span = [generator_vector(eq.GENERATORS[n]) * scale for n in true]
        dists = [C.span_distance(np.asarray(v), span) for v in res["accepted_vectors"]]
        acc_orig = [C.original(np.asarray(v), scale) for v in res["accepted_vectors"]]
        span_unscaled = [generator_vector(eq.GENERATORS[n]) for n in true]
        dists_unscaled = [C.span_distance(v, span_unscaled) for v in acc_orig]
        triv_orig = [generator_vector(eq.GENERATORS[n]) for n in O.TRIVIAL]
        true_dist_unscaled = {n: C.span_distance(generator_vector(eq.GENERATORS[n]), triv_orig + acc_orig) for n in nontrivial}
    else:
        true_dist_unscaled = {n: 1.0 for n in nontrivial}
    final_cfg = T.Config(**json.loads((T.RESULTS / exp / res["final_run"] / "config.json").read_text()))
    mB = metrics(B, exp)
    o = dict(baseline=mB, oracle=mB if orc is B else metrics(orc, exp))
    final = metrics(final_cfg, exp)
    times = [datetime.fromisoformat(e["time"]) for e in log if "time" in e]
    cands = [e for e in log if e["step"] == "candidate"]
    return dict(source=base.source, sig=base.sig_pct, n=base.n_obs, layout=base.layout, k=base.k, arm=base.arm,
                true=nontrivial, n_cand=len(cands), n_acc=len(dists),
                n_correct=sum(d < TOL for d in dists), n_false=sum(d >= TOL for d in dists), dist=dists,
                dist_unscaled=dists_unscaled, true_dist_unscaled=true_dist_unscaled,
                final_model=res["final"], base=o["baseline"], loop=final, oracle=o["oracle"],
                hours=(max(times) - min(times)).total_seconds() / 3600 if times else None)


def upinn_rows(exp):
    rows = {}
    for m in (T.RESULTS / exp).glob("upinn_*/metrics.json"):
        c = json.loads((m.parent / "config.json").read_text())
        rows[(c["source"], c["sig_pct"], c["k"])] = json.loads(m.read_text())
    return rows


def fmt(x, p=3):
    return "-" if x is None else f"{x:.{p}g}"


def table(block, rows, up):
    lines = [f"# Final experiments, block {block} (experiments/final_eval.py; TOL {TOL})", "",
             "decision: accepted vectors as correct/false (distance to the true span); loop = final model of the chain",
             "", "| source | arm | sig | layout | N | k | true | cand | acc (ok/false) | rhs_err base / loop / oracle"
             + (" / UPINN" if up else "") + " | nu_err % base / loop / oracle" + (" / UPINN" if up else "")
             + " | g_err base / loop / oracle | h |", "|" + "---|" * 11]
    for r in rows:
        u = up.get((r["source"], r["sig"], r["k"])) if up else None
        rhs = [r["base"]["rhs_err"], r["loop"]["rhs_err"], r["oracle"]["rhs_err"]] + ([u["rhs_err"] if u else None] if up else [])
        nu = [100 * r["base"]["nu_err"], 100 * r["loop"]["nu_err"], 100 * r["oracle"]["nu_err"]] + (
            [100 * u["nu_err"] if u else None] if up else [])
        g = [r["base"]["g_err"], r["loop"]["g_err"], r["oracle"]["g_err"]]
        lines.append(f"| {r['source']} | {r['arm']} | {r['sig']} | {r['layout']} | {r['n']} | {r['k']} | "
                     f"{', '.join(r['true']) or '-'} | {r['n_cand']} | {r['n_acc']} ({r['n_correct']}/{r['n_false']}) | "
                     f"{' / '.join(fmt(v) for v in rhs)} | {' / '.join(fmt(v, 2) for v in nu)} | "
                     f"{' / '.join(fmt(v) for v in g)} | {fmt(r['hours'], 2)} |")
    # summary per source
    lines += ["", "Summary per source (median over noise levels and k):", "",
              "| source | chains | with a true symmetry found | with a false one accepted | median rhs_err base / loop / oracle"
              + (" / UPINN" if up else "") + " | loop better than base |", "|" + "---|" * 6]
    for s in dict.fromkeys(r["source"] for r in rows):
        R = [r for r in rows if r["source"] == s]
        med = [np.median([r[key]["rhs_err"] for r in R]) for key in ("base", "loop", "oracle")]
        if up:
            us = [up[(r["source"], r["sig"], r["k"])]["rhs_err"] for r in R if (r["source"], r["sig"], r["k"]) in up]
            med.append(np.median(us) if us else None)
        lines.append(f"| {s} | {len(R)} | {sum(r['n_correct'] > 0 for r in R)} | {sum(r['n_false'] > 0 for r in R)} | "
                     f"{' / '.join(fmt(v) for v in med)} | {sum(r['loop']['rhs_err'] < r['base']['rhs_err'] for r in R)}"
                     f"/{len(R)} |")
    return "\n".join(lines) + "\n"


def main():
    out = ROOT / "notes" / "final_tables"
    out.mkdir(exist_ok=True)
    for block in sys.argv[1:]:
        exp = f"final_{block}"
        rows = []
        for folder in sorted((T.RESULTS / exp).glob("loop_*")):
            if (folder / "result.json").exists():
                rows.append(chain_row(folder, exp))
                print(block, folder.name, "done", flush=True)
        rows.sort(key=lambda r: (r["source"], r["n"], r["sig"], r["layout"], r["k"]))
        up = upinn_rows("final_mlp") if block in ("mlp", "mlp_mu01") else None
        (out / f"{block}.md").write_text(table(block, rows, up))
        (T.RESULTS / f"final_eval_{block}.json").write_text(json.dumps(
            dict(chains=rows, upinn={f"{s}_s{g}_k{k}": v for (s, g, k), v in (up or {}).items()}), indent=1))
        print("wrote", out / f"{block}.md")


if __name__ == "__main__":
    main()
