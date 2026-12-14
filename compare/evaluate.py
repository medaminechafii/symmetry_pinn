"""Common evaluation for every method (ours, UPINN, PINN-SR, LieNLSD): only what all of them produce.

    rhs_err   whole equation: RMS(F_hat - F) / RMS(F) on the TRUE dense solution of experiment k
    g_err     RMS(g_hat - g) over the u values of the true solution (absolute: g may be 0)
    hold_err  mean squared error against the noisy held-out observations (same split as the loop)
    sindy     sparse regression of a learned g_hat on [1, u, ..., u^5] (STLSQ, pysindy defaults) -> terms
A method hands over F_hat(J), g_hat(u) and predict(x, t) as numpy functions; J = dict of u, u_x, u_xx, u_xxx.
"""
import numpy as np
import torch

from symloop import data as D
from symloop.equations import EQUATIONS

LIB_NAMES = ["1", "u", "u^2", "u^3", "u^4", "u^5"]


def d_xxx(u):
    return np.fft.ifft((1j * D.KX) ** 3 * np.fft.fft(u)).real


def true_jets(source, k):
    """Exact u and its x-derivatives (spectral, periodic) on the dense grid of experiment k, flattened."""
    U = np.load(D.DATA / f"dense_{source}.npz")["U"][k]          # (n_t, N_X)
    J = {"u": U, "u_x": D.d_x(U), "u_xx": D.d_xx(U), "u_xxx": d_xxx(U)}
    return {key: v.ravel() for key, v in J.items()}


def true_rhs(J, source):
    eq_name, g, _ = D.SOURCES[source]
    eq = EQUATIONS[eq_name]()
    return eq.F(None, None, J["u"], J["u_x"], J["u_xx"], g(J["u"]), eq.nu_true, u_xxx=J["u_xxx"])



def rhs_err(F_hat, source, k):
    J = true_jets(source, k)
    F = true_rhs(J, source)
    return float(np.sqrt(np.mean((F_hat(J) - F) ** 2) / np.mean(F ** 2)))


def g_err(g_hat, source, k):
    u = true_jets(source, k)["u"]
    g = D.SOURCES[source][1](u)
    return float(np.sqrt(np.mean((g_hat(u) - g) ** 2)))


def observations(cfg):
    """(x, t, u) of the training and of the held-out observations of a run's data set."""
    obs = D.load(cfg.source, cfg.n_obs, cfg.sig_pct, cfg.k, cfg.layout)
    hold = D.holdout_mask(obs["t_obs"], cfg.holdout)
    pick = lambda m: (obs["x_obs"][m], obs["t_obs"][m], obs["u_obs"][m])
    return pick(~hold), pick(hold)


def hold_err(predict, cfg):
    _, (x, t, u) = observations(cfg)
    return float(np.mean((predict(x, t) - u) ** 2))


def hold_err_clean(predict, cfg):
    """Mean squared error against the NOISELESS solution at the held-out observation points."""
    obs = D.load(cfg.source, cfg.n_obs, cfg.sig_pct, cfg.k, cfg.layout)
    hold = D.holdout_mask(obs["t_obs"], cfg.holdout)
    return float(np.mean((predict(obs["x_obs"][hold], obs["t_obs"][hold]) - obs["u_clean"][hold]) ** 2))


def u_err_clean(predict, source, k):
    """Relative RMS solution error on the full dense NOISELESS grid of experiment k."""
    s = np.load(D.DATA / f"dense_{source}.npz")
    U = s["U"][k]                                                    # (n_t, N_X)
    T, X = np.meshgrid(s["t"], s["x"], indexing="ij")
    pred = predict(X.ravel(), T.ravel())
    return float(np.sqrt(np.mean((pred - U.ravel()) ** 2) / np.mean(U ** 2)))


def stlsq(X, y, threshold=0.1, alpha=0.05, max_iter=20):
    """Sequentially thresholded ridge regression as pysindy's STLSQ with its defaults: ridge fit, drop |w| < threshold,
    refit on the rest until the support stops changing; then an unregularised least-squares refit on the support."""
    n = X.shape[1]
    keep = np.ones(n, dtype=bool)
    for _ in range(max_iter):
        Xk = X[:, keep]
        w = np.zeros(n)
        w[keep] = np.linalg.solve(Xk.T @ Xk + alpha * np.eye(keep.sum()), Xk.T @ y)
        new = np.abs(w) >= threshold
        if not new.any():
            return np.zeros(n)
        if (new == keep).all():
            break
        keep = new
    w = np.zeros(n)
    w[keep] = np.linalg.lstsq(X[:, keep], y, rcond=None)[0]
    return w

def sindy_g(g_hat, cfg, n=200, threshold=0.05, **kw):
    """Terms of a learned g_hat: STLSQ on n points evenly spaced over the range of the TRAINING observations of u
    (the only range where g_hat is determined; no true solution is used).
    As pysindy STLSQ(normalize_columns=True, threshold=0.05): columns scaled to unit L2 norm, coefficients scaled back.
    This is the pysindy setting that recovers every exact g of our data sets (checked 2026-12-03, before any learned
    g_hat was looked at; the defaults fail on cubic_e01, cubic_e003, fisher). Keep n = 200: with L2-normalised
    columns the threshold depends on n."""
    (_, _, u_obs), _ = observations(cfg)
    u = np.linspace(u_obs.min(), u_obs.max(), n)
    X = np.stack([u ** p for p in range(len(LIB_NAMES))], axis=1)
    norms = np.linalg.norm(X, axis=0)
    return stlsq(X / norms, g_hat(u), threshold=threshold, **kw) / norms


def ours(cfg, experiment):
    """F_hat, g_hat, predict and nu_hat of a finished train.run (baseline, candidate or combined run)."""
    from symloop.loop import load_model
    net, g, nu = load_model(cfg, experiment)
    eq = EQUATIONS[cfg.equation]()
    nu_v = float(nu().detach())

    def g_hat(u):
        with torch.no_grad():
            return g(torch.as_tensor(u)).numpy()

    def F_hat(J):
        return eq.F(None, None, J["u"], J["u_x"], J["u_xx"], g_hat(J["u"]), nu_v, u_xxx=J["u_xxx"])

    def predict(x, t):
        with torch.no_grad():
            return net(torch.as_tensor(x), torch.as_tensor(t)).numpy()

    return dict(F_hat=F_hat, g_hat=g_hat, predict=predict, nu=nu_v)


def evaluate(m, cfg, sindy=False):
    """All common numbers for one method result m (dict with F_hat, g_hat, predict, nu)."""
    nu_true = EQUATIONS[cfg.equation]().nu_true
    out = dict(rhs_err=rhs_err(m["F_hat"], cfg.source, cfg.k), g_err=g_err(m["g_hat"], cfg.source, cfg.k),
               hold_err=hold_err(m["predict"], cfg), hold_err_clean=hold_err_clean(m["predict"], cfg),
               u_err_clean=u_err_clean(m["predict"], cfg.source, cfg.k),
               nu_err=abs(m["nu"] - nu_true) / nu_true)
    if sindy:
        w = sindy_g(m["g_hat"], cfg)
        out["sindy"] = {name: float(c) for name, c in zip(LIB_NAMES, w) if abs(c) > 1e-10}
    return out