"""LieNLSD (Hu, Li, Lin, ICML 2025; github.com/hulx2002/LieNLSD) in our data regime.

Their pipeline for 1-D PDEs (tasks "burger", "heat"):
    1. derivatives u_x, u_xx, u_t, u_tx by finite differences on a dense noise-free grid
    2. a network f(u, u_x, u_xx) -> u_t (3 x 200, sigmoid; Adan, lr 1e-3, batch 256, 200 epochs)
    3. at 100 random points: C_i = [J_f, -1] Theta_n (prolongation of the 30 generator coefficients, NOT substituted);
       C^T C = sum C_i^T C_i; S = sqrt(eigenvalues); generators = right singular vectors with S < threshold
       (absolute: 0.2 for their Burgers, 0.1 for heat)
    4. sparsification: min ||Q R||_1 with R^T R = I, by LADMAP (epsilon1 = epsilon2 = 1e-4)
Derivative source (cfg.deriv):
    "data"  our regime (default): a network fitted to the training observations WITHOUT physics (train.run, lam = 0),
            autograd derivatives at n_points random points of the domain
    "pinn"  the same with our physics-informed baseline (lam = 1): separates derivative quality from the criterion
    "fd"    their regime: finite differences on our dense noise-free grid (all experiments), as their compute_derivative
    Other differences: Adam instead of Adan (same lr); float64; the last epoch is used; a safety stop in LADMAP.
Their library order (t, x, u; W rows d_t, d_x, d_u) is converted to ours (xi, tau, phi; x, t, u) at the end.

    python -m compare.lienlsd --source cubic --sig 1 --k 0 --seed 0 --experiment compare
"""
import argparse
import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import torch

from symloop import candidates as C
from symloop import data as D
from symloop.basis import generator_vector
from symloop.equations import EQUATIONS
from symloop.jets import as_inputs, d, jets
from symloop.loop import load_model
from symloop.train import RESULTS, Config
from symloop.train import run as train_run

THRESHOLD = {"burgers": 0.2, "reaction_diffusion": 0.1}      # their README values: Burgers task, heat task
THEIR_MONO = [0, 2, 1, 3, 5, 4, 6, 7, 9, 8]    # their monomial i (1,t,x,u,t2,x2,u2,tx,tu,xu) -> ours (1,x,t,u,x2,t2,u2,xt,xu,tu)


@dataclass
class LConfig:
    equation: str = "burgers"
    source: str = "cubic"
    n_obs: int = 1000
    sig_pct: int = 1
    layout: str = "scattered"
    k: int = 0
    holdout: str = "late"
    seed: int = 0
    deriv: str = "data"              # "data", "pinn" or "fd" (see the module docstring)
    n_points: int = 20000
    hidden: int = 200
    n_layers: int = 3
    epochs: int = 200
    batch: int = 256
    lr: float = 1e-3
    n_disc: int = 100
    threshold: float = None          # None: their value for this kind of equation (THRESHOLD)
    eps1: float = 1e-4
    eps2: float = 1e-4


def run_id(cfg):
    h = hashlib.sha1(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:8]
    return f"lienlsd_{cfg.source}_N{cfg.n_obs}_s{cfg.sig_pct}_k{cfg.k}_seed{cfg.seed}_{h}"


def fit_config(cfg):
    """The data-only fit (no PDE loss) that replaces their finite differences."""
    return Config(equation=cfg.equation, source=cfg.source, n_obs=cfg.n_obs, sig_pct=cfg.sig_pct, layout=cfg.layout,
                   holdout=cfg.holdout, seed=cfg.seed,k=cfg.k, lam=0.0 if cfg.deriv == "data" else 1.0)


def derivatives(cfg, experiment):
    """t, x, u, u_x, u_xx, u_t, u_tx of the data-only fit at n_points random points of the domain."""
    fit = fit_config(cfg)
    train_run(fit, experiment, verbose=False)
    net, _, _ = load_model(fit, experiment)
    rng = np.random.default_rng(cfg.seed)
    t_max = 1.5 if (cfg.deriv == "data" and cfg.holdout == "late") else D.T
    x, t = as_inputs(rng.uniform(0.0, D.L, cfg.n_points), rng.uniform(0.0, t_max, cfg.n_points))
    J = jets(net, x, t, order=2)
    J["u_tx"] = d(J["u_t"], x)
    P = {key: v.detach().numpy() for key, v in J.items()}
    P["x"], P["t"] = x.detach().numpy(), t.detach().numpy()
    return P

def derivatives_fd(cfg):
    """Their step 1 on OUR dense, noise-free grid (all experiments): central differences, periodic in x (np.roll);
    u_t and u_tx by central differences in t; first and last grid line in t and x dropped, as in their code."""
    s = np.load(D.DATA / f"dense_{cfg.source}.npz")
    t, U = s["t"], s["U"]                                          # U: (experiments, n_t, N_X)
    dx, dt = D.x[1] - D.x[0], t[1] - t[0]
    ddx = lambda A: (np.roll(A, -1, axis=-1) - np.roll(A, 1, axis=-1)) / (2 * dx)
    u_x = ddx(U)
    u_xx = (np.roll(U, -1, axis=-1) - 2 * U + np.roll(U, 1, axis=-1)) / dx ** 2
    u_t = (U[:, 2:] - U[:, :-2]) / (2 * dt)
    u_tx = ddx(u_t)
    T, X = np.meshgrid(t[1:-1], D.x, indexing="ij")
    P = dict(u=U[:, 1:-1], u_x=u_x[:, 1:-1], u_xx=u_xx[:, 1:-1], u_t=u_t, u_tx=u_tx,
             t=np.broadcast_to(T, u_t.shape), x=np.broadcast_to(X, u_t.shape))
    return {key: np.ascontiguousarray(v[:, :, 1:-1]).ravel() for key, v in P.items()}

def mlp(n_in, hidden, n_layers):
    """Their MLP: n_layers blocks of Linear + Sigmoid, then a linear output."""
    layers = [torch.nn.Linear(n_in, hidden), torch.nn.Sigmoid()]
    for _ in range(n_layers - 1):
        layers += [torch.nn.Linear(hidden, hidden), torch.nn.Sigmoid()]
    return torch.nn.Sequential(*layers, torch.nn.Linear(hidden, 1))


def train_f(cfg, P):
    """Step 2: f(u, u_x, u_xx) -> u_t by mean squared error, mini-batches, Adam."""
    torch.manual_seed(cfg.seed)
    f = mlp(3, cfg.hidden, cfg.n_layers)
    X = torch.as_tensor(np.stack([P["u"], P["u_x"], P["u_xx"]], axis=1))
    y = torch.as_tensor(P["u_t"])[:, None]
    opt = torch.optim.Adam(f.parameters(), lr=cfg.lr)
    gen = torch.Generator().manual_seed(cfg.seed)
    for _ in range(cfg.epochs):
        for idx in torch.randperm(len(X), generator=gen).split(cfg.batch):
            loss = torch.mean((f(X[idx]) - y[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return f, float(torch.mean((f(X) - y) ** 2))


def theta_n(P):
    """Their compute_theta_n (tasks heat / burger) for all points at once: (n, 4, 30). Rows: prolongation components for
    u, u_x, u_xx, u_t; columns: W_t (0:10), W_x (10:20), W_u (20:30) on [1, t, x, u, t^2, x^2, u^2, tx, tu, xu]."""
    t, x, u, ux, uxx, ut, utx = (P[key] for key in ("t", "x", "u", "u_x", "u_xx", "u_t", "u_tx"))
    z, o = np.zeros_like(u), np.ones_like(u)
    th = np.stack([o, t, x, u, t ** 2, x ** 2, u ** 2, t * x, t * u, x * u], axis=-1)
    dth_dx = np.stack([z, z, o, ux, z, 2 * x, 2 * u * ux, t, t * ux, u + x * ux], axis=-1)
    dth_dxdx = np.stack([z, z, z, uxx, z, 2 * o, 2 * ux ** 2 + 2 * u * uxx, z, t * uxx, 2 * ux + x * uxx], axis=-1)
    dth_dt = np.stack([z, o, z, ut, 2 * t, z, 2 * u * ut, x, u + t * ut, x * ut], axis=-1)
    ut, ux, uxx, utx = ut[:, None], ux[:, None], uxx[:, None], utx[:, None]
    T = np.zeros((len(u), 4, 30))
    T[:, 0, 20:] = th
    T[:, 1, :10], T[:, 1, 10:20], T[:, 1, 20:] = -ut * dth_dx, -ux * dth_dx, dth_dx
    T[:, 2, :10] = -(ut * dth_dxdx + 2 * utx * dth_dx)
    T[:, 2, 10:20] = -(ux * dth_dxdx + 2 * uxx * dth_dx)
    T[:, 2, 20:] = dth_dxdx
    T[:, 3, :10], T[:, 3, 10:20], T[:, 3, 20:] = -ut * dth_dt, -ux * dth_dt, dth_dt
    return T


def discover(cfg, f, P):
    """Step 3: C^T C over n_disc random points, singular values S, the vectors with S < threshold (their order)."""
    idx = np.random.default_rng(cfg.seed + 1).choice(len(P["u"]), cfg.n_disc, replace=False)
    Q = {key: v[idx] for key, v in P.items()}
    feat = torch.as_tensor(np.stack([Q["u"], Q["u_x"], Q["u_xx"]], axis=1)).requires_grad_(True)
    Jf = torch.autograd.grad(f(feat).sum(), feat)[0].numpy()             # (n, 3): df/du, df/du_x, df/du_xx
    df = np.concatenate([Jf, -np.ones((len(Jf), 1))], axis=1)            # and -1 for u_t
    Cm = np.einsum("nr,nrc->nc", df, theta_n(Q))                         # the rows C_i, (n, 30)
    _, S2, Vh = np.linalg.svd(Cm.T @ Cm)
    S = np.sqrt(S2)
    thr = cfg.threshold if cfg.threshold is not None else THRESHOLD[cfg.equation]
    return S, Vh[S < thr]


def sparsify(Q, eps1, eps2, max_iter=100000):
    """Step 4, their basis_sparsification: min ||Q R||_1 s.t. R^T R = I by LADMAP; returns Q R. Their first tempR
    line, which is overwritten at once, is left out; max_iter is a safety stop (not in their code)."""
    def soft(x, e):
        return np.sign(x) * np.maximum(np.abs(x) - e, 0.0)

    inf_norm = lambda M: np.abs(M).sum(axis=1).max()              # = torch.linalg.norm(M, ord=inf) for matrices
    n, dim = Q.shape
    beta, beta_max, rho0 = min(n, dim), 1e10, 1.9
    etaA, etaB = 1.02 * np.linalg.norm(Q, 2) ** 2, 1.02
    R, Z, Lam = np.eye(dim), Q.copy(), np.zeros_like(Q)
    for _ in range(max_iter):
        R_pre, Z_pre = R.copy(), Z.copy()
        U, _, Vh = np.linalg.svd(Q.T @ Z / etaA - Q.T @ Lam / (beta * etaA))
        R = U @ Vh
        Z = soft(Z + (Lam + beta * (Q @ R - Z)) / (beta * etaB), 1.0 / (beta * etaB))
        Lam = Lam + beta * (Q @ R - Z)
        cond = beta * max(np.sqrt(etaA) * inf_norm(R - R_pre), np.sqrt(etaB) * inf_norm(Z - Z_pre))
        beta = min(beta_max, (rho0 if cond < eps2 else 1.0) * beta)
        if inf_norm(Q @ R - Z) < eps1 and cond <= eps2:
            break
    return Q @ R


def to_ours(v):
    """Their vec(W) = [tau | xi | phi] on their monomials -> our [xi | tau | phi] on ours."""
    w = np.zeros(30)
    for theirs, ours in ((0, 10), (1, 0), (2, 20)):
        for i, j in enumerate(THEIR_MONO):
            w[ours + j] = v[10 * theirs + i]
    return w


def run(cfg, experiment="compare"):
    """Fit, learn f, discover, sparsify; save to results/<experiment>/<run_id>/. Returns the metrics."""
    assert D.SOURCES[cfg.source][0] == cfg.equation, f"data set {cfg.source!r} is not {cfg.equation!r}"
    folder = RESULTS / experiment / run_id(cfg)
    if (folder / "metrics.json").exists():
        return json.loads((folder / "metrics.json").read_text())
    P = derivatives_fd(cfg) if cfg.deriv == "fd" else derivatives(cfg, experiment)
    f, f_loss = train_f(cfg, P)
    S, Vh = discover(cfg, f, P)
    V = sparsify(Vh.T, cfg.eps1, cfg.eps2).T if len(Vh) else Vh
    found = [to_ours(v) for v in V]
    eq = EQUATIONS[cfg.equation]()
    res = {name: C.span_distance(generator_vector(gen), found) if found else 1.0 for name, gen in eq.GENERATORS.items()}
    metrics = dict(method="lienlsd", d=len(found), true=list(eq.true_symmetries(cfg.source)), res=res,
                   S=S.tolist(), f_loss=f_loss, found=[v.tolist() for v in found])
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(f.state_dict(), folder / "f.pt")
    (folder / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=1))       # written LAST: marks a finished run
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="LieNLSD on one data set")
    ap.add_argument("--source", default="cubic")
    ap.add_argument("--n-obs", type=int, default=1000)
    ap.add_argument("--sig", type=int, default=1)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deriv", default="data", choices=["data", "pinn", "fd"])
    ap.add_argument("--experiment", default="compare")
    a = ap.parse_args()
    cfg = LConfig(equation=D.SOURCES[a.source][0], source=a.source, n_obs=a.n_obs, sig_pct=a.sig, k=a.k, seed=a.seed,deriv=a.deriv)
    print(json.dumps(run(cfg, a.experiment), indent=1))