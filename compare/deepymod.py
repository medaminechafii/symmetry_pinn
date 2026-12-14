"""DeePyMoD (Both et al., J. Comput. Phys. 2021; training scheme of Both, Vermarien, Kusters, arXiv 2011.04336) on our
data, following the official code (github.com/PhIMaL/DeePyMoD, master: model/*.py, training/*.py) and its Burgers example.

    network u(t, x): NN(2, [30, 30, 30, 30], 1), tanh, PyTorch default init, inputs (t, x) unscaled
    library at the DATA points (no collocation points): [1, u, ..., u^p] x [1, u_x, u_xx, u_xxx], derivative index
        fastest: [1, u_x, u_xx, u_xxx, u, u u_x, ...]; target u_t; all by autograd
    constraint (LeastSquares): xi = least-squares solution of u_t = Theta[:, mask] xi at every step (QR, with gradients)
    loss = mean (u_hat - u)^2 + mean (u_t - Theta xi)^2           (no L1 term)
    every 25 epochs: test MSE (data only) -> sparsity scheduler TrainTestPeriodic(periodicity 50, patience 200,
        delta 1e-5); on an update the mask comes from Threshold(0.1): LassoCV(cv=5) on the normalised library (columns
        / L2 norm, u_t / L2 norm), |c| < 0.1 -> 0, mask = c != 0 (computed from the full library: terms may come back)
    convergence: L1 norm of the scaled masked coefficients changes < 1e-3 over 200 epochs; at most 100000 epochs
    optimizer: Adam(lr 1e-3, betas (0.99, 0.99), amsgrad)

Differences (ours): polynomial order 3 instead of 2 (our sources need u^3); float64; full batch (as their example); our
training observations, split 80/20 into DeePyMoD's train / test sets; checkpoints kept in memory instead of on disk.
Option known_op (ours, not in their code): the same knowledge as our method. The known part of the operator
(the equation's F with g = 0 and nu = 0, e.g. -u u_x for Burgers) is moved to the left: target u_t - N_K[u];
library [1, u, ..., u^p, u_xx] (default p = 5 to match PolyG and pinn_sr --known-backbone; u_xx pinned active in mask;
2nd-order autograd only). Default False = their method (whole right-hand side unknown, p = 3).

their_logic (default True) = their train() loop; False = our 3 changes of 65e213a (library recomputed after the
checkpoint reload, convergence only checked after the first mask update, convergence counter reset on a mask change).

    python -m compare.deepymod --source cubic --sig 1 --k 0 --seed 0 --experiment compare
    python -m compare.deepymod --source cubic --known-op --experiment compare
"""
import argparse
import copy
import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import torch
from sklearn.linear_model import LassoCV

from compare import evaluate as E
from symloop import data as D
from symloop.train import RESULTS
from symloop.equations import EQUATIONS

@dataclass
class DConfig:
    equation: str = "burgers"
    source: str = "cubic"
    n_obs: int = 1000
    sig_pct: int = 1
    layout: str = "scattered"
    k: int = 0
    holdout: str = "late"
    seed: int = 0
    known_op: bool = False           # True: the known-operator variant (see the module docstring)
    their_logic: bool = True         # True: their train() loop exactly; False: our 3 changes (see train)
    hidden: tuple = (30, 30, 30, 30)
    poly_order: int = None           # None -> 5 if known_op else 3
    diff_order: int = 3
    split: float = 0.8
    write_iter: int = 25
    periodicity: int = 50
    patience: int = 200
    delta: float = 1e-5
    threshold: float = 0.1
    conv_patience: int = 200
    conv_delta: float = 1e-3
    max_iter: int = 100000
    

    def __post_init__(self):
        if self.poly_order is None:
            self.poly_order = 5 if self.known_op else 3


def run_id(cfg):
    h = hashlib.sha1(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:8]
    tag = "_ko" if cfg.known_op else ""
    return f"deepymod{tag}_{cfg.source}_N{cfg.n_obs}_s{cfg.sig_pct}_k{cfg.k}_seed{cfg.seed}_{h}"


def names(cfg):
    """Term names in the library order (their order: derivative index fastest; known_op: powers of u, then u_xx)."""
    P = ["1"] + ["u" if p == 1 else f"u^{p}" for p in range(1, cfg.poly_order + 1)]
    if cfg.known_op:
        return P + ["u_xx"]
    Dn = [""] + ["u_" + "x" * d for d in range(1, cfg.diff_order + 1)]
    return [p if d == "" else (d if p == "1" else f"{p} {d}") for p in P for d in Dn]


def make_net(hidden):
    """Their NN: Linear + tanh layers, linear output, PyTorch default initialisation."""
    layers, n_in = [], 2
    for h in hidden:
        layers += [torch.nn.Linear(n_in, h), torch.nn.Tanh()]
        n_in = h
    return torch.nn.Sequential(*layers, torch.nn.Linear(n_in, 1))


def library(net, X, poly_order, diff_order, known=None):
    """Their library_deriv / library_poly / Library1D: u_hat, u_t and Theta at the points X = (t, x).
    known (an Equation): the known-operator variant, target u_t - F(g = 0, nu = 0), library [1, u, ..., u^p, u_xx]."""
    d_ord = 2 if known is not None else diff_order
    X = X.clone().detach().requires_grad_(True)
    u = net(X)
    dy = torch.autograd.grad(u.sum(), X, create_graph=True)[0]
    u_t = dy[:, 0:1]
    du = [torch.ones_like(u_t), dy[:, 1:2]]
    for _ in range(d_ord - 1):
        du.append(torch.autograd.grad(du[-1].sum(), X, create_graph=True)[0][:, 1:2])
    du = torch.cat(du, dim=1)
    poly = torch.cat([u ** p for p in range(poly_order + 1)], dim=1)
    if known is not None:
        target = u_t - known.F(None, None, u, du[:, 1:2], du[:, 2:3], 0.0 * u, 0.0)
        return u, target, torch.cat([poly, du[:, 2:3]], dim=1)
    theta = (poly[:, :, None] * du[:, None, :]).reshape(len(X), -1)
    return u, u_t, theta


def least_squares(theta, u_t, mask):
    """Their LeastSquares constraint: QR solution on the active columns, zeros elsewhere (keeps the gradient)."""
    if not mask.any():
        return torch.zeros(theta.shape[1], 1, dtype=theta.dtype)
    Q, R = torch.linalg.qr(theta[:, mask])
    coeff = torch.linalg.solve_triangular(R, Q.T @ u_t, upper=True)
    return torch.zeros(theta.shape[1], 1, dtype=theta.dtype).masked_scatter(mask[:, None], coeff)


def threshold_mask(theta, u_t, threshold, keep_idx=()):
    """Their Estimator.forward + Threshold: LassoCV(cv=5) on the normalised library, |c| < threshold -> 0."""
    col_norms = torch.norm(theta, dim=0, keepdim=True)
    u_norm = torch.norm(u_t)
    X = torch.where(col_norms > 0, theta / col_norms.clamp_min(1e-12), torch.zeros_like(theta)).detach().numpy()
    y = (u_t / u_norm.clamp_min(1e-12)).detach().numpy().ravel() if u_norm > 0 else np.zeros(len(u_t))
    c = LassoCV(cv=5, fit_intercept=False).fit(X, y).coef_
    c[np.abs(c) < threshold] = 0.0
    mask = torch.as_tensor(c != 0.0, dtype=torch.bool)
    for idx in keep_idx:
        mask[idx] = True
    return mask


class TrainTestPeriodic:
    """Their sparsity scheduler. Phase 1: wait until the test MSE has not improved by delta for patience epochs, reload
    the best checkpoint, update the mask. Phase 2: update the mask every periodicity epochs."""

    def __init__(self, periodicity, patience, delta):
        self.periodicity, self.patience, self.delta = periodicity, patience, delta
        self.best_iteration, self.best_loss, self.periodic, self.ckpt = None, None, False, None

    def __call__(self, iteration, loss, net, opt):
        apply = False
        if self.periodic:
            if (iteration - self.best_iteration) % self.periodicity == 0:
                apply = True
        elif self.best_loss is None:
            self.best_loss, self.best_iteration = loss, iteration
            self.ckpt = (copy.deepcopy(net.state_dict()), copy.deepcopy(opt.state_dict()))
        elif (self.best_loss - loss) < self.delta:
            if iteration - self.best_iteration >= self.patience:
                net.load_state_dict(self.ckpt[0])
                opt.load_state_dict(self.ckpt[1])
                self.periodic, self.best_iteration, apply = True, iteration, True
        else:
            self.best_loss, self.best_iteration = loss, iteration
            self.ckpt = (copy.deepcopy(net.state_dict()), copy.deepcopy(opt.state_dict()))
        return apply


class Convergence:
    """Their convergence check: the L1 norm changed by less than delta over patience epochs."""

    def __init__(self, patience, delta):
        self.patience, self.delta, self.start_iteration, self.start_l1 = patience, delta, None, None

    def reset(self):
        self.start_iteration, self.start_l1 = None, None

    def __call__(self, iteration, l1):
        if self.start_l1 is None:
            self.start_l1, self.start_iteration = l1, iteration
        elif abs(self.start_l1 - l1) < self.delta:
            if iteration - self.start_iteration >= self.patience:
                return True
        else:
            self.start_l1, self.start_iteration = l1, iteration
        return False


def train(cfg, X, y):
    """Their train(): full batch, Adam, scheduler and convergence checked every write_iter epochs."""
    torch.manual_seed(cfg.seed)
    net = make_net(cfg.hidden)
    known = EQUATIONS[cfg.equation]() if cfg.known_op else None
    perm = np.random.default_rng(cfg.seed).permutation(len(X))
    n_tr = int(cfg.split * len(X))
    Xtr, ytr, Xte, yte = X[perm[:n_tr]], y[perm[:n_tr]], X[perm[n_tr:]], y[perm[n_tr:]]
    n_terms = len(names(cfg))
    keep_idx = (n_terms - 1,) if cfg.known_op else ()        # keep u_xx (nu) active in known_op
    mask = torch.ones(n_terms, dtype=torch.bool)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, betas=(0.99, 0.99), amsgrad=True)
    sched = TrainTestPeriodic(cfg.periodicity, cfg.patience, cfg.delta)
    conv = Convergence(cfg.conv_patience, cfg.conv_delta)
    it = 0
    for it in range(cfg.max_iter):
        u, u_t, theta = library(net, Xtr, cfg.poly_order, cfg.diff_order, known)
        xi = least_squares(theta, u_t, mask)
        loss = torch.mean((u - ytr) ** 2) + torch.mean((u_t - theta @ xi) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % cfg.write_iter == 0:
            with torch.no_grad():
                mse_test = torch.mean((net(Xte) - yte) ** 2).item()
            update = sched(it, mse_test, net, opt)
            if cfg.their_logic:
                # their train(): the mask comes from this epoch's library (computed before the step and before any
                # checkpoint reload); convergence is checked at every write from the start, on this epoch's
                # coefficients, and its counter is never reset
                if update:
                    mask = threshold_mask(theta, u_t, cfg.threshold, keep_idx=keep_idx)
                norms = (torch.norm(u_t) / torch.norm(theta, dim=0).clamp_min(1e-12)).detach()
                l1 = float((xi.detach().squeeze() / norms.clamp_min(1e-12)).abs().sum())
                if conv(it, l1):
                    break
                continue
            if update:
                # Recompute library on the (possibly checkpoint-reloaded) net before thresholding
                _, u_t, theta = library(net, Xtr, cfg.poly_order, cfg.diff_order, known)
                new_mask = threshold_mask(theta, u_t, cfg.threshold, keep_idx=keep_idx)
                if not torch.equal(new_mask, mask):
                    mask = new_mask
                    conv.reset()
                xi = least_squares(theta, u_t, mask)
            if sched.periodic:
                norms = (torch.norm(u_t) / torch.norm(theta, dim=0).clamp_min(1e-12)).detach()
                l1 = float((xi.detach().squeeze() / norms.clamp_min(1e-12) * mask).abs().sum())
                if conv(it, l1):
                    break
    u, u_t, theta = library(net, Xtr, cfg.poly_order, cfg.diff_order, known)
    xi = least_squares(theta, u_t, mask).detach().squeeze().numpy()
    final = dict(iterations=it + 1, data=float(torch.mean((u - ytr) ** 2).detach()),
                 reg=float(torch.mean((u_t[:, 0] - theta.detach() @ torch.as_tensor(xi)) ** 2).detach()))
    return net, xi, final


def as_method(net, xi, cfg):
    """The common interface of compare/evaluate.py."""
    Dn = cfg.diff_order + 1
    P = cfg.poly_order + 1

    def g_hat(u):
        step = 1 if cfg.known_op else Dn
        return sum(xi[p * step] * u ** p for p in range(P))

    nu = float(xi[-1]) if cfg.known_op else float(xi[2])

    def F_hat(J):
        u = J["u"]
        if cfg.known_op:
            return EQUATIONS[cfg.equation]().F(None, None, u, J["u_x"], J["u_xx"], g_hat(u), nu)
        du = [np.ones_like(u), J["u_x"], J["u_xx"], J["u_xxx"]][:Dn]
        return np.stack([u ** p * d for p in range(P) for d in du], axis=-1) @ xi

    def predict(x, t):
        with torch.no_grad():
            return net(torch.as_tensor(np.stack([t, x], axis=1))).numpy()[:, 0]

    return dict(F_hat=F_hat, g_hat=g_hat, predict=predict, nu=nu)

def run(cfg, experiment="compare"):
    """Train (unless already done) and save to results/<experiment>/<run_id>/. Returns the metrics."""
    assert D.SOURCES[cfg.source][0] == cfg.equation, f"data set {cfg.source!r} is not {cfg.equation!r}"
    folder = RESULTS / experiment / run_id(cfg)
    if (folder / "metrics.json").exists():
        return json.loads((folder / "metrics.json").read_text())
    (xo, to, uo), _ = E.observations(cfg)
    X, y = torch.as_tensor(np.stack([to, xo], axis=1)), torch.as_tensor(uo)[:, None]
    net, xi, final = train(cfg, X, y)
    N = names(cfg)
    metrics = E.evaluate(as_method(net, xi, cfg), cfg)
    metrics.update(method="deepymod_ko" if cfg.known_op else "deepymod", known_op=cfg.known_op,
                   Lambda=dict(zip(N, xi.tolist())), terms=[n for n, c in zip(N, xi) if c != 0],
                   adv=None if cfg.known_op else float(xi[cfg.diff_order + 2]), final=final)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), folder / "net.pt")
    np.save(folder / "xi.npy", xi)
    (folder / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=1))       # written LAST: marks a finished run
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="DeePyMoD on one data set")
    ap.add_argument("--source", default="cubic")
    ap.add_argument("--n-obs", type=int, default=1000)
    ap.add_argument("--sig", type=int, default=1)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--poly-order", type=int, default=None)
    ap.add_argument("--known-op", action="store_true", help="known-operator variant (same knowledge as ours)")
    ap.add_argument("--experiment", default="compare")
    a = ap.parse_args()
    cfg = DConfig(equation=D.SOURCES[a.source][0], source=a.source, n_obs=a.n_obs, sig_pct=a.sig, k=a.k, seed=a.seed,
                  known_op=a.known_op, poly_order=a.poly_order)
    print(json.dumps(run(cfg, a.experiment), indent=1))