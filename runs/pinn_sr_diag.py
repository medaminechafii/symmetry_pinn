"""Diagnostic run of compare/pinn_sr.py (the file itself is NOT changed: logging is added from outside).

Why: compare_test's PINN-SR run crashed at the first STRidge after 7 h of pretraining, because a library column was
exactly zero at every collocation point (division by a zero column norm). This run shows when and how that happens.
    - pretraining: every 200 loss evaluations: log-loss, |Lambda|_1, smallest library column norm (and which column),
      std(u) and mean |u_x| at the collocation points (a collapsing network shows std(u) and |u_x| -> 0)
    - parameters saved right after pretraining (results/pinn_sr_diag/<tag>/pretrained.pt)
    - before each STRidge: column norms; if a column is exactly zero, a report and a clean stop instead of a crash
    - after each STRidge: the terms kept and the tolerance

    python runs/pinn_sr_diag.py --n-colloc 50000 --tag c50k        (cubic, N 1000, noise 1 %, k 0, seed 0)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import compare.pinn_sr as S                                    # noqa: E402
from symloop import data as D                                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--source", default="cubic")
ap.add_argument("--n-colloc", type=int, default=50000)
ap.add_argument("--pre-iter", type=int, default=10000)
ap.add_argument("--ado-adam", type=int, default=1000)
ap.add_argument("--tag", required=True)
a = ap.parse_args()
out = ROOT / "results" / "pinn_sr_diag" / a.tag
out.mkdir(parents=True, exist_ok=True)
t0, count, last = time.time(), {"evals": 0}, {}


def report(where, loss, lam):
    Phi = last["Phi"].detach().numpy()
    n = np.linalg.norm(Phi, axis=0)
    i = int(np.argmin(n))
    print(f"{where} {time.time() - t0:7.0f}s eval {count['evals']:6d}  log-loss {loss:9.4f}  |Lambda|_1 "
          f"{lam.abs().sum().item():.3e}  min column norm {n[i]:.2e} ({S.NAMES[i]})  std(u) {Phi[:, 1].std():.3e}  "
          f"mean|u_x| {np.abs(Phi[:, 4]).mean():.3e}", flush=True)


orig_library = S.library
def library(J):                                                # remembers the last library built during training
    Phi = orig_library(J)
    if torch.is_tensor(Phi):
        last["Phi"] = Phi
    return Phi
S.library = library

orig_lbfgs = S.scipy_lbfgs
def scipy_lbfgs(params, loss_fn, maxiter):
    def logged():
        loss = loss_fn()
        count["evals"] += 1
        if count["evals"] % 200 == 1:
            report("pretrain", loss.item(), params[-1])
        return loss
    res = orig_lbfgs(params, logged, maxiter)
    report("pretrain END", float(res.fun), params[-1])
    print(f"pretraining stopped: {res.message} (iterations {res.nit}, evaluations {res.nfev})", flush=True)
    torch.save(torch.nn.utils.parameters_to_vector(params).detach(), out / "pretrained.pt")
    return res
S.scipy_lbfgs = scipy_lbfgs

orig_ts = S.train_stridge
def train_stridge(R0, Ut, w_inherit, state, cfg, first):
    n = np.linalg.norm(R0, axis=0)
    zero = [S.NAMES[i] for i in np.where(n == 0)[0]]
    print(f"STRidge {time.time() - t0:7.0f}s  column norms min {n.min():.2e}  zero columns {zero}  "
          f"Lambda before {dict((S.NAMES[i], round(float(c), 4)) for i, c in enumerate(w_inherit) if c != 0)}", flush=True)
    if zero:
        np.save(out / "library_at_crash.npy", R0)
        print("STOP: library columns exactly zero; library saved to", out / "library_at_crash.npy", flush=True)
        sys.exit(1)
    new = orig_ts(R0, Ut, w_inherit, state, cfg, first)
    print(f"  -> terms {dict((S.NAMES[i], round(float(c), 4)) for i, c in enumerate(new) if c != 0)}  "
          f"tol {state['tol']:.3g}", flush=True)
    return new
S.train_stridge = train_stridge

cfg = S.SRConfig(equation=D.SOURCES[a.source][0], source=a.source, n_colloc=a.n_colloc, pre_iter=a.pre_iter,
                 ado_adam=a.ado_adam)
m = S.run(cfg, "pinn_sr_diag")
print(json.dumps(m, indent=1))
print(f"elapsed {time.time() - t0:.0f} s")
