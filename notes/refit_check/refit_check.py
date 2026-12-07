"""Offline check of the frozen-equation refit test (proposal, not in the loop).

For a logged candidate V and the chain's baseline B (the loop always compares with B):
  freeze each law (g_hat, nu_hat), retrain ONLY the solution network on the training points with
  data + lam * PDE loss (no symmetry loss), L-BFGS, same collocation points for both;
  per-point squared errors against the noisy observations (all points, and held-out only);
  one-sided paired t-test of "V's law is worse".
Two starts: "own" (each from its own trained network) and "common" (both from B's network).
Ground truth for judging the test: rhs_err of each law on the dense exact solution (compare/evaluate.py).

    python refit_check.py <experiment> <loop folder> <p.j> [<p.j> ...] --out results.jsonl
"""
import argparse, json, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from scipy import stats

REPO = Path("/Users/mohamedaminechafii/research/symmetry-pinn")
sys.path.insert(0, str(REPO))
from symloop import data as D
from symloop.equations import EQUATIONS
from symloop.jets import jets
from symloop.loop import load_model, collocation
from symloop.train import Config, RESULTS
from compare import evaluate as E

def find_run(exp, base, pred):
    """The run folder in results/<exp>/ with the chain's data settings whose config/metrics satisfy pred."""
    hits = []
    for mp in (RESULTS / exp).glob(f"{base.source}_N{base.n_obs}_s{base.sig_pct}_k{base.k}_{base.arm}_seed*/metrics.json"):
        c = json.loads((mp.parent / "config.json").read_text()); m = json.loads(mp.read_text())
        if c.get("layout", "scattered") != base.layout or c.get("holdout", "late") != base.holdout: continue
        if pred(c, m): hits.append(Config(**c))
    assert len(hits) == 1, (exp, len(hits))
    return hits[0]

def refit(law_cfg, start_cfg, ref_cfg, exp, iters):
    eq = EQUATIONS[law_cfg.equation]()
    net, _, _ = load_model(start_cfg, exp)
    _, g, nu = load_model(law_cfg, exp)
    for p in list(g.parameters()) + list(nu.parameters()):
        p.requires_grad_(False)
    obs = D.load(ref_cfg.source, ref_cfg.n_obs, ref_cfg.sig_pct, ref_cfg.k, ref_cfg.layout)
    hold = D.holdout_mask(obs["t_obs"], ref_cfg.holdout)
    x, t, u, uc = (torch.as_tensor(obs[k]) for k in ("x_obs", "t_obs", "u_obs", "u_clean"))
    tr = torch.as_tensor(~hold)
    xc, tc = collocation(ref_cfg)
    opt = torch.optim.LBFGS(net.parameters(), max_iter=iters, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-14, tolerance_change=1e-12)
    def losses():
        J = jets(net, xc, tc, order=eq.order)
        return torch.mean((net(x[tr], t[tr]) - u[tr]) ** 2), torch.mean(eq.residual(J, xc, tc, g, nu()) ** 2)
    def closure():
        opt.zero_grad(); d, p = losses(); loss = d + ref_cfg.lam * p; loss.backward(); return loss
    opt.step(closure)
    d, p = losses()
    with torch.no_grad():
        pred = net(x, t)
    return dict(e=((pred - u) ** 2).numpy(), ec=((pred - uc) ** 2).numpy(), hold=hold, data=d.item(), pde=p.item())

def paired(eV, eB):
    d = eV - eB
    tval = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return float(stats.t.sf(tval, len(d) - 1)), float(tval)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp"); ap.add_argument("loop"); ap.add_argument("cands", nargs="+")
    ap.add_argument("--iters", type=int, default=1000); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    folder = RESULTS / a.exp / a.loop
    base = Config(**json.loads((folder / "loop_config.json").read_text())["base"])
    log = [json.loads(l) for l in open(folder / "log.jsonl")]
    bl = next(e for e in log if e["step"] == "baseline")
    B = find_run(a.exp, base, lambda c, m: c["W"] is None and c["seed"] == bl["best_seed"])
    rhs_B = E.evaluate(E.ours(B, a.exp), B)["rhs_err"]
    refB = {"own": refit(B, B, B, a.exp, a.iters)}
    refB["common"] = refB["own"]                          # B from B's network: same thing
    for pj in a.cands:
        p, j = map(int, pj.split("."))
        e = next(x for x in log if x["step"] == "candidate" and x["p"] == p and x["j"] == j)
        V = find_run(a.exp, base, lambda c, m: c["W"] is not None and len(c["W"]) == 1 and m["c"] is not None
                     and np.allclose(m["c"], e["c"], atol=1e-12))
        rhs_V = E.evaluate(E.ours(V, a.exp), V)["rhs_err"]
        near = min(e["res"].items(), key=lambda kv: kv[1])
        row = dict(exp=a.exp, source=base.source, sig=base.sig_pct, k=base.k, holdout=base.holdout, cand=pj,
                   loop_decision="accepted" if e["accepted"] else f"rejected: {e['reason']}", R=e["R"],
                   p_loop=e["p_paired"], R_clean=e["R_clean"], nearest=f"{near[0]} {near[1]:.3f}",
                   rhs_B=rhs_B, rhs_V=rhs_V, law_better=rhs_V < rhs_B)
        for start in ("own", "common"):
            t0 = time.time()
            rV = refit(V, V if start == "own" else B, B, a.exp, a.iters)
            rB = refB[start]
            h = rB["hold"]
            row[start] = dict(
                ratio_all=float(rV["e"].mean() / rB["e"].mean()), ratio_hold=float(rV["e"][h].mean() / rB["e"][h].mean()),
                p_all=paired(rV["e"], rB["e"])[0], p_hold=paired(rV["e"][h], rB["e"][h])[0],
                ratio_clean=float(rV["ec"].mean() / rB["ec"].mean()),
                pde_V=rV["pde"], pde_B=rB["pde"], data_V=rV["data"], data_B=rB["data"], sec=time.time() - t0)
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")

if __name__ == "__main__":
    main()
