"""PINN-SR (Chen, Liu, Sun, Nature Comm. 2021) on our data, following the authors' Burgers script
(github.com/isds-neu/EQDiscovery, Examples/Discovery with Single Dataset/Burgers/BurgersEq_UniformSetting.py).

    u_t = Phi(u) Lambda,  Phi = 16 terms [1, u, u^2, u^3] x [1, u_x, u_xx, u_xxx],  Lambda sparse (starts at 0)
    loss = log(L_data + alpha L_phys + 1e-7 ||Lambda||_1)
    1. pretraining: L-BFGS-B (scipy; maxiter = maxfun = 10000, maxcor 50, maxls 50, ftol eps) on network AND Lambda,
       alpha 1
    2. ADO, 6 times: STRidge on Lambda (network fixed), then 1000 Adam steps (lr 1e-4, betas 0.9 / 0.999) on the
       network only (Lambda fixed), alpha 2; then one last STRidge
    network: 8 x 20 tanh, inputs scaled to [-1, 1], truncated-normal Xavier init, zero biases;
    collocation: 50000 Latin hypercube points + the training points.
Differences from their script (ours): our observations and noise instead of their 10 sensors (no 80/20 validation split:
their validation loss is only printed); float64 instead of float32; scipy's qmc Latin hypercube instead of pyDOE;
ADO Adam uses standard betas (0.9, 0.999) and lr 1e-4 (inside the paper's stated 1e-5..1e-3 range, Methods p. 11) instead
of their script's unstable (lr 1e-3, betas 0.99/0.9) which collapsed the tightly pretrained 1%-noise network to zero;
zero-norm columns in STRidge are guarded instead of dividing by 0.
known_backbone=True (--known-backbone): matches Chen et al. p. 8 (cell migration) and our grey-box prior -- fixes the
known non-g/non-nu part of eq.F (-u u_x for Burgers, 0 for RD), keeps u_xx (nu) always active in STRidge, and applies
ADO + STRidge to the degree-5 polynomial library [1, u, ..., u^5] for g(u) (2nd-order autograd only).

    python -m compare.pinn_sr --source cubic --sig 1 --k 0 --seed 0 --experiment compare
    python -m compare.pinn_sr --source cubic --known-backbone --experiment compare
"""
import argparse
import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import qmc

from compare import evaluate as E
from symloop import data as D
from symloop.equations import EQUATIONS
from symloop.jets import as_inputs, jets
from symloop.train import RESULTS

NAMES = ["1", "u", "u^2", "u^3", "u_x", "u u_x", "u^2 u_x", "u^3 u_x", "u_xx", "u u_xx", "u^2 u_xx", "u^3 u_xx",
         "u_xxx", "u u_xxx", "u^2 u_xxx", "u^3 u_xxx"]
KB_NAMES = ["u_xx", "1", "u", "u^2", "u^3", "u^4", "u^5"]   # known_backbone=True: nu u_xx (always kept) + poly g(u)
I_ADV, I_NU = 5, 8          # u u_x (true coefficient -1 for Burgers, 0 for RD) and u_xx (true coefficient nu)


@dataclass
class SRConfig:
    equation: str = "burgers"
    source: str = "cubic"
    n_obs: int = 1000
    sig_pct: int = 1
    layout: str = "scattered"
    k: int = 0
    holdout: str = "late"
    seed: int = 0
    width: int = 20
    depth: int = 8
    n_colloc: int = 50000
    pre_iter: int = 10000
    ado_iter: int = 6
    ado_adam: int = 1000
    ado_lr: float = 1e-4
    ado_betas: tuple = (0.9, 0.999)
    gamma: float = 1e-7
    alpha_ado: float = 2.0
    str_lam: float = 1e-5
    str_dtol: float = 1.0
    str_maxit: int = 100
    str_iters: int = 10
    str_split: float = 0.8
    known_backbone: bool = False


def run_id(cfg):
    d = asdict(cfg)
    if not d.get("known_backbone", False):
        d.pop("known_backbone", None)             # keep hash identical to existing default runs
    h = hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]
    tag = "_kb" if cfg.known_backbone else ""
    return f"pinnsr{tag}_{cfg.source}_N{cfg.n_obs}_s{cfg.sig_pct}_k{cfg.k}_seed{cfg.seed}_{h}"


def library(J, known_backbone=False):
    """Candidate columns for torch tensors or numpy arrays: 16 full-PDE terms, or 7 terms [u_xx, 1, u..u^5]."""
    u = J["u"]
    if known_backbone:
        cols = [J["u_xx"]] + [u ** p for p in range(6)]
    else:
        powers = [u ** 0, u, u ** 2, u ** 3]
        cols = [p * d for d in (1, J["u_x"], J["u_xx"], J["u_xxx"]) for p in powers]
    return torch.stack(cols, dim=-1) if torch.is_tensor(u) else np.stack(cols, axis=-1)


class SRNet(torch.nn.Module):
    """Their neural_net: inputs scaled to [-1, 1] by the grid bounds, tanh layers, linear output."""

    def __init__(self, width, depth):
        super().__init__()
        sizes = [2] + [width] * depth + [1]
        self.layers = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        for layer in self.layers:              # their xavier_init: truncated normal, std sqrt(2 / (in + out))
            std = np.sqrt(2 / (layer.in_features + layer.out_features))
            torch.nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
            torch.nn.init.zeros_(layer.bias)

    def forward(self, x, t):
        h = torch.stack([2 * x / D.x[-1] - 1, 2 * t / D.T - 1], dim=-1)
        for layer in self.layers[:-1]:
            h = torch.tanh(layer(h))
        return self.layers[-1](h).squeeze(-1)


def stridge(X, y, lam, maxit, tol, w0, keep_idx=()):
    """Their STRidge (from PDE-FIND, Rudy et al. 2017), columns already normalised: start from w0, cut |w| < tol
    (except keep_idx), ridge on the rest, until the number of terms stops changing; then least squares on kept terms."""
    d = X.shape[1]
    w = w0.copy()
    biginds = np.union1d(np.where(np.abs(w) > tol)[0], keep_idx).astype(int)
    num_relevant = d
    for j in range(maxit):
        smallinds = np.setdiff1d(np.where(np.abs(w) < tol)[0], keep_idx)
        new_biginds = np.setdiff1d(np.arange(d), smallinds)
        if num_relevant == len(new_biginds):
            break
        num_relevant = len(new_biginds)
        if len(new_biginds) == 0:
            if j == 0:
                return w
            break
        biginds = new_biginds
        w[smallinds] = 0
        Xb = X[:, biginds]
        w[biginds] = np.linalg.lstsq(Xb.T @ Xb + lam * np.eye(len(biginds)), Xb.T @ y, rcond=None)[0]
    if len(biginds) > 0:
        w[biginds] = np.linalg.lstsq(X[:, biginds], y, rcond=None)[0]
    return w


def train_stridge(R0, Ut, w_inherit, state, cfg, first, keep_idx=()):
    """Their TrainSTRidge: columns scaled to unit L2 norm, 80/20 split of the rows (seed 0), tolerance search scored by
    held-out MSE + l0 * (number of terms). l0 (set in the first call) and the tolerance carry over between calls."""
    norms = np.linalg.norm(R0, axis=0)
    nz = norms > 0
    Mreg = np.where(nz, 1.0 / np.where(nz, norms, 1.0), 0.0)
    R = R0 * Mreg
    n = R.shape[0]
    train = np.random.RandomState(0).choice(n, int(n * cfg.str_split), replace=False)
    test = np.setdiff1d(np.arange(n), train)
    d_tol = cfg.str_dtol
    if first:
        state["tol"] = d_tol
    w_init = np.where(nz, w_inherit * norms, 0.0)
    w_best = w_init.copy()
    err_f = np.mean((Ut[test] - R[test] @ w_best) ** 2)
    if first:
        state["l0"] = err_f
    err_best = err_f + state["l0"] * np.count_nonzero(w_best)
    for _ in range(cfg.str_maxit):
        w = stridge(R[train], Ut[train], cfg.str_lam, cfg.str_iters, state["tol"], w_init, keep_idx=keep_idx)
        err = np.mean((Ut[test] - R[test] @ w) ** 2) + state["l0"] * np.count_nonzero(w)
        if err <= err_best:
            err_best, w_best = err, w
            state["tol"] += d_tol
        else:
            state["tol"] = max(0.0, state["tol"] - 2 * d_tol)
            d_tol /= 1.618
            state["tol"] += d_tol
    return Mreg * w_best


def scipy_lbfgs(params, loss_fn, maxiter):
    """scipy's L-BFGS-B on torch parameters, with the options of their ScipyOptimizerInterface."""
    def fun(v):
        torch.nn.utils.vector_to_parameters(torch.as_tensor(v), params)
        for p in params:
            p.grad = None
        loss = loss_fn()
        loss.backward()
        return loss.item(), torch.nn.utils.parameters_to_vector([p.grad for p in params]).numpy().copy()

    v0 = torch.nn.utils.parameters_to_vector(params).detach().numpy().copy()
    res = minimize(fun, v0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, maxfun=maxiter, maxcor=50, maxls=50, ftol=np.finfo(float).eps))
    torch.nn.utils.vector_to_parameters(torch.as_tensor(res.x), params)
    return res


def train(cfg, xo, to, uo):
    eq = EQUATIONS[cfg.equation]()
    kb = cfg.known_backbone
    names = KB_NAMES if kb else NAMES
    keep_idx = (0,) if kb else ()
    torch.manual_seed(cfg.seed)
    net = SRNet(cfg.width, cfg.depth)
    lam = torch.zeros(len(names), requires_grad=True)
    P = qmc.LatinHypercube(d=2, seed=cfg.seed).random(cfg.n_colloc)
    xc, tc = as_inputs(np.concatenate([P[:, 0] * D.x[-1], xo.numpy()]), np.concatenate([P[:, 1] * D.T, to.numpy()]))
    alpha = [1.0]

    def parts():
        J = jets(net, xc, tc, order=2 if kb else 3)
        Phi = library(J, known_backbone=kb)
        target = J["u_t"] - eq.F(None, None, J["u"], J["u_x"], 0 * J["u_xx"], 0 * J["u"], 0.0) if kb else J["u_t"]
        L_u = torch.mean((net(xo, to) - uo) ** 2)
        L_f = torch.mean((Phi @ lam - target) ** 2)
        return L_u, L_f, Phi, target

    def loss():
        L_u, L_f, _, _ = parts()
        l1 = lam[1:].abs().sum() if kb else lam.abs().sum()
        return torch.log(L_u + alpha[0] * L_f + cfg.gamma * l1)

    scipy_lbfgs(list(net.parameters()) + [lam], loss, cfg.pre_iter)          # 1. pretraining
    lam.requires_grad_(False)
    alpha[0] = cfg.alpha_ado
    state = {}

    def stridge_step(first):
        _, _, Phi, target = parts()
        new = train_stridge(Phi.detach().numpy(), target.detach().numpy(), lam.numpy(), state, cfg, first,
                            keep_idx=keep_idx)
        lam.copy_(torch.as_tensor(new))

    opt = torch.optim.Adam(net.parameters(), lr=cfg.ado_lr, betas=tuple(cfg.ado_betas), eps=1e-8)
    for it in range(cfg.ado_iter):                                            # 2. ADO
        stridge_step(first=(it == 0))
        for _ in range(cfg.ado_adam):
            l = loss()
            opt.zero_grad()
            l.backward()
            opt.step()
    stridge_step(first=False)
    L_u, L_f, _, _ = parts()
    return net, lam.numpy().copy(), dict(data=L_u.item(), pde=L_f.item())


def as_method(net, lam, cfg=None):
    """The common interface of compare/evaluate.py."""
    kb = cfg is not None and cfg.known_backbone
    eq = EQUATIONS[cfg.equation]() if kb else None

    def g_hat(u):
        if kb:
            return sum(lam[1 + p] * u ** p for p in range(6))
        return lam[0] + lam[1] * u + lam[2] * u ** 2 + lam[3] * u ** 3

    def F_hat(J):
        if kb:
            return eq.F(None, None, J["u"], J["u_x"], J["u_xx"], g_hat(J["u"]), float(lam[0]))
        return library(J) @ lam

    def predict(x, t):
        with torch.no_grad():
            return net(torch.as_tensor(x), torch.as_tensor(t)).numpy()

    return dict(F_hat=F_hat, g_hat=g_hat, predict=predict, nu=float(lam[0] if kb else lam[I_NU]))


def run(cfg, experiment="compare"):
    """Train (unless already done) and save to results/<experiment>/<run_id>/. Returns the metrics."""
    assert D.SOURCES[cfg.source][0] == cfg.equation, f"data set {cfg.source!r} is not {cfg.equation!r}"
    folder = RESULTS / experiment / run_id(cfg)
    if (folder / "metrics.json").exists():
        return json.loads((folder / "metrics.json").read_text())
    (xo, to, uo), _ = E.observations(cfg)
    net, lam, final = train(cfg, *(torch.as_tensor(a) for a in (xo, to, uo)))
    names = KB_NAMES if cfg.known_backbone else NAMES
    metrics = E.evaluate(as_method(net, lam, cfg), cfg)
    adv = (-1.0 if cfg.equation == "burgers" else 0.0) if cfg.known_backbone else float(lam[I_ADV])
    metrics.update(method="pinn_sr_kb" if cfg.known_backbone else "pinn_sr", known_backbone=cfg.known_backbone,
                   Lambda=dict(zip(names, lam.tolist())), terms=[n for n, c in zip(names, lam) if c != 0],
                   adv=adv, final=final)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), folder / "net.pt")
    np.save(folder / "lambda.npy", lam)
    (folder / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=1))       # written LAST: marks a finished run
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PINN-SR on one data set")
    ap.add_argument("--source", default="cubic")
    ap.add_argument("--n-obs", type=int, default=1000)
    ap.add_argument("--sig", type=int, default=1)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--known-backbone", action="store_true")
    ap.add_argument("--experiment", default="compare")
    a = ap.parse_args()
    cfg = SRConfig(equation=D.SOURCES[a.source][0], source=a.source, n_obs=a.n_obs, sig_pct=a.sig, k=a.k, seed=a.seed,
                   known_backbone=a.known_backbone)
    print(json.dumps(run(cfg, a.experiment), indent=1))