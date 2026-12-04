"""Oracle: our training with the symmetry loss of the TRUE generators given (generators fixed, not learned) -- the
upper reference for the loop, which has to find the generators itself. Same loss as the loop (data + PDE + mu * L_sym,
substituted criterion). Not the method of Akhound-Sadegh et al. (NeurIPS 2023): they use the UNSUBSTITUTED criterion,
which contains the PDE residual (pr v(Delta) = Q Delta for exact symmetries), and drop the PDE loss.
    baseline B = best of the base seeds (held-out error), as in the loop; column scales from B
    oracle     = B's setup + mu * L_sym(true non-trivial generators), generators fixed (not learned)
Translations are left out: they give L_sym = 0 for every g_hat (as noted in the paper for forward problems).
Differences from the paper: inverse problem (they solve forward problems with the equation fully known); our network,
training and mu = 1 (as in the loop) instead of their tuned weights and PI-DeepONet.

    python -m compare.oracle --source cubic --sig 1 --k 0 --experiment compare
"""
import argparse
import json
from dataclasses import replace

from compare import evaluate as E
from symloop import data as D
from symloop.basis import Basis, generator_vector
from symloop.equations import EQUATIONS
from symloop.loop import matrix
from symloop.sym_loss import rms_scale
from symloop.train import RESULTS, Config, run, run_id

TRIVIAL = ("d/dx", "d/dt")


def oracle(base, experiment="compare", seeds=(0, 1), mu=1.0):
    """Train the baselines and the oracle run; return the common metrics of both."""
    eq = EQUATIONS[base.equation]()
    base_cfgs = [replace(base, seed=s, mu=0.0, W=None, scale=None, learn_gen=False) for s in seeds]
    errs = [run(c, experiment, verbose=False)["err_hold"] for c in base_cfgs]
    B_cfg = base_cfgs[errs.index(min(errs))]
    true = [name for name in eq.true_symmetries(base.source) if name not in TRIVIAL]
    out = dict(method="oracle", generators=true, baseline=E.evaluate(E.ours(B_cfg, experiment), B_cfg),
               baseline_run=run_id(B_cfg))
    if not true:                                   # nothing to enforce: the oracle is the baseline
        out.update(oracle=out["baseline"], oracle_run=out["baseline_run"])
        return out
    scale = rms_scale(matrix(B_cfg, experiment, Basis(eq)))
    W = [generator_vector(eq.GENERATORS[name]).tolist() for name in true]
    O_cfg = replace(B_cfg, mu=mu, W=W, scale=scale.tolist(), learn_gen=False)
    run(O_cfg, experiment, verbose=False)
    out.update(oracle=E.evaluate(E.ours(O_cfg, experiment), O_cfg), oracle_run=run_id(O_cfg))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="oracle (true generators given) on one data set")
    ap.add_argument("--source", default="cubic")
    ap.add_argument("--n-obs", type=int, default=1000)
    ap.add_argument("--sig", type=int, default=1)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--arm", default="poly")
    ap.add_argument("--experiment", default="compare")
    a = ap.parse_args()
    base = Config(equation=D.SOURCES[a.source][0], source=a.source, n_obs=a.n_obs, sig_pct=a.sig, k=a.k, arm=a.arm)
    res = oracle(base, a.experiment)
    folder = RESULTS / a.experiment / f"oracle_{run_id(base)}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))