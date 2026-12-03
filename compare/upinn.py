"""UPINN (Podina, Eastman, Kohandel, ICML 2023) on our data: a PINN whose unknown term is a second network.

    u_t = N_K[u] + F(u):  N_K = the known part of our equation (Burgers: -u u_x + nu u_xx; RD: nu u_xx), nu learned;
                          F(u; theta_F) = a network for the unknown source g(u) (input u only: the same prior as ours).
    loss = L_M (data) + L_B (known periodic boundary) + L_P (PDE residual), all weights 1           (paper, Sec. 3)
    U and F: 8 hidden layers x 20, sigmoid; U has an input scaling layer; n_P = 1e4, n_B = 1e2,
    Latin hypercube                                                                         (paper, Burgers, Sec. 4.2)
    Not in the paper (our choice, as in symloop/train.py): Adam 4000 steps lr 1e-3, then L-BFGS 2000 (strong Wolfe).
    The paper then runs symbolic regression (AI Feynman) on F; we use the common SINDy step (compare/evaluate.py).

    python -m compare.upinn --source cubic --sig 1 --k 0 --seed 0 --experiment compare
"""
import argparse
import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import torch
from scipy.stats import qmc

from compare import evaluate as E
from symloop import data as D
from symloop.equations import EQUATIONS
from symloop.jets import as_inputs, jets
from symloop.model import PositiveParam
from symloop.train import RESULTS


@dataclass
class UConfig:
    equation: str = "burgers"
    source: str = "cubic"
    n_obs: int = 1000
    sig_pct: int = 1
    layout: str = "scattered"
    k: int = 0
    holdout: str = "late"
    seed: int = 0
    nu0: float = 0.05
    width: int = 20
    depth: int = 8
    n_colloc: int = 10000
    n_bound: int = 100
    adam_steps: int = 4000
    lbfgs_iter: int = 2000


def run_id(cfg):
    h = hashlib.sha1(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:8]
    return f"upinn_{cfg.source}_N{cfg.n_obs}_s{cfg.sig_pct}_k{cfg.k}_seed{cfg.seed}_{h}"


def mlp(n_in, width, depth):
    """n_in -> depth sigmoid layers of the given width -> 1 (linear output)."""
    layers = []
    for _ in range(depth):
        layers += [torch.nn.Linear(n_in, width), torch.nn.Sigmoid()]
        n_in = width
    return torch.nn.Sequential(*layers, torch.nn.Linear(n_in, 1))


class UNet(torch.nn.Module):
    """U(x, t): scaling layer (x, t) -> [-1, 1]^2, then the MLP. Not periodic by construction (the paper's network);
    periodicity enters only through the boundary loss."""

    def __init__(self, width, depth):
        super().__init__()
        self.net = mlp(2, width, depth)

    def forward(self, x, t):
        z = torch.stack([2 * x / D.L - 1, 2 * t / D.T - 1], dim=-1)
        return self.net(z).squeeze(-1)


class FNet(torch.nn.Module):
    """F(u): the hidden term (our source g); a free network, no F(0) = 0 constraint."""

    def __init__(self, width, depth):
        super().__init__()
        self.net = mlp(1, width, depth)

    def forward(self, u):
        return self.net(u.unsqueeze(-1)).squeeze(-1)


def train(cfg, xo, to, uo):
    eq = EQUATIONS[cfg.equation]()
    torch.manual_seed(cfg.seed)
    U, F, nu = UNet(cfg.width, cfg.depth), FNet(cfg.width, cfg.depth), PositiveParam(cfg.nu0)
    P = qmc.LatinHypercube(d=2, seed=cfg.seed).random(cfg.n_colloc)
    xc, tc = as_inputs(P[:, 0] * D.L, P[:, 1] * D.T)
    tb = qmc.LatinHypercube(d=1, seed=cfg.seed + 1).random(cfg.n_bound)[:, 0] * D.T
    x0, t0 = as_inputs(np.zeros_like(tb), tb)
    xL, tL = as_inputs(np.full_like(tb, D.L), tb)
    params = list(U.parameters()) + list(F.parameters()) + list(nu.parameters())

    def losses():
        J = jets(U, xc, tc, order=2)
        L_M = torch.mean((U(xo, to) - uo) ** 2)
        L_P = torch.mean(eq.residual(J, xc, tc, F, nu()) ** 2)
        B0, BL = jets(U, x0, t0, order=1, with_t=False), jets(U, xL, tL, order=1, with_t=False)
        L_B = torch.mean((B0["u"] - BL["u"]) ** 2) + torch.mean((B0["u_x"] - BL["u_x"]) ** 2)
        return L_M, L_B, L_P

    def total():
        return sum(losses())

    opt = torch.optim.Adam(params, lr=1e-3)
    for _ in range(cfg.adam_steps):
        loss = total()
        opt.zero_grad()
        loss.backward()
        opt.step()
    opt = torch.optim.LBFGS(params, max_iter=cfg.lbfgs_iter, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-14, tolerance_change=1e-12)

    def closure():
        opt.zero_grad()
        loss = total()
        loss.backward()
        return loss

    opt.step(closure)
    final = dict(zip(("data", "boundary", "pde"), (v.item() for v in losses())))
    return U, F, nu, final


def as_method(cfg, U, F, nu):
    """The common interface of compare/evaluate.py: F_hat(J), g_hat(u), predict(x, t), nu."""
    eq = EQUATIONS[cfg.equation]()
    nu_v = float(nu().detach())

    def g_hat(u):
        with torch.no_grad():
            return F(torch.as_tensor(u)).numpy()

    def F_hat(J):
        return eq.F(None, None, J["u"], J["u_x"], J["u_xx"], g_hat(J["u"]), nu_v)

    def predict(x, t):
        with torch.no_grad():
            return U(torch.as_tensor(x), torch.as_tensor(t)).numpy()

    return dict(F_hat=F_hat, g_hat=g_hat, predict=predict, nu=nu_v)


def run(cfg, experiment="compare"):
    """Train (unless already done) and save to results/<experiment>/<run_id>/. Returns the metrics."""
    assert D.SOURCES[cfg.source][0] == cfg.equation, f"data set {cfg.source!r} is not {cfg.equation!r}"
    folder = RESULTS / experiment / run_id(cfg)
    if (folder / "metrics.json").exists():
        return json.loads((folder / "metrics.json").read_text())
    (xo, to, uo), _ = E.observations(cfg)
    U, F, nu, final = train(cfg, *(torch.as_tensor(a) for a in (xo, to, uo)))
    metrics = E.evaluate(as_method(cfg, U, F, nu), cfg, sindy=True)
    metrics.update(method="upinn", nu_hat=float(nu().detach()), final=final)
    folder.mkdir(parents=True, exist_ok=True)
    for name, obj in (("U", U), ("F", F), ("nu", nu)):
        torch.save(obj.state_dict(), folder / f"{name}.pt")
    (folder / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=1))       # written LAST: marks a finished run
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="UPINN on one data set")
    ap.add_argument("--source", default="cubic")
    ap.add_argument("--n-obs", type=int, default=1000)
    ap.add_argument("--sig", type=int, default=1)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--experiment", default="compare")
    a = ap.parse_args()
    cfg = UConfig(equation=D.SOURCES[a.source][0], source=a.source, n_obs=a.n_obs, sig_pct=a.sig, k=a.k, seed=a.seed)
    print(json.dumps(run(cfg, a.experiment), indent=1))