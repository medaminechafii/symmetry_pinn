"""Data for the symmetry loop: dense reference solutions and sparse noisy observations.

Each data set (SOURCES) names its equation (symloop/equations), its source term g and its initial condition;
the solver uses the equation's own F as right-hand side:
    u_t = F(u, u_x, u_xx; g, nu),    x in [0, 2pi) periodic,  t in [0, T]
dense solution (spectral in x, RK4 in t) -> N random grid points per experiment + Gaussian noise
-> training / held-out split. Same grid, time step, seeds and order of random draws as the prototype.

    python -m symloop.data          # all data sets, N 50/200/1000, noise 0/1/3 %
"""
from pathlib import Path
import numpy as np
from symloop.equations import EQUATIONS

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
N_X, L, T = 256, 2*np.pi, 2.0
NU = 0.1
SAVE_EVERY = 10
N_EXP = 3
SOURCES = {  # data set -> (equation, g, initial condition); the equation's F (equations/) is the solver's right-hand side
    "g0":           ("burgers",            lambda u: 0*u,            "sin"),
    "cubic":        ("burgers",            lambda u: -u**3,          "sin"),
    "cubic_e01":    ("burgers",            lambda u: -u**3 + 0.1*u,  "sin"),
    "cubic_e003":   ("burgers",            lambda u: -u**3 + 0.03*u, "sin"),
    "rd_cubic":     ("reaction_diffusion", lambda u: -u**3,          "sin"),
    "rd_cubic_e01": ("reaction_diffusion", lambda u: -u**3 + 0.1*u,  "sin"),
    "fisher":       ("reaction_diffusion", lambda u: u*(1 - u),      "positive"),
    "rd_u2":        ("reaction_diffusion", lambda u: -u**2,          "positive"),
    "rd_u5":        ("reaction_diffusion", lambda u: -u**5,          "sin"),
    "rd_exp":       ("reaction_diffusion", lambda u: -np.exp(u),     "sin"),
    "burgers_u2":   ("burgers",            lambda u: -u**2,          "positive"),
    "burgers_const":("burgers",            lambda u: 0*u + 0.5,      "sin"),       # g(0) != 0: arms poly0 / MLP0
    "burgers_lin":  ("burgers",            lambda u: -u,             "sin"),
    "rd_lin":       ("reaction_diffusion", lambda u: -u,             "sin"),
    "heat":         ("reaction_diffusion", lambda u: 0*u,            "sin"),
    "kdv_g0":       ("kdv",                lambda u: 0*u,            "sin"),
    "kdv_const":    ("kdv",                lambda u: 0*u + 0.5,      "sin"),       # g(0) != 0: arm poly0
    "kdv_cubic":    ("kdv",                lambda u: -u**3,          "sin"),       # control: translations only
}
SENSORS = {1000:(10,100), 200:(5,40), 50: (5,10)}
x = np.linspace(0,L,N_X,endpoint=False)
KX = np.fft.fftfreq(N_X,L/N_X)*2*np.pi

def d_x(u):
    return np.fft.ifft(1j*KX*np.fft.fft(u)).real

def d_xx(u):
    return np.fft.ifft(-KX**2 * np.fft.fft(u)).real

def d_xxx(u):
    return np.fft.ifft((1j * KX) ** 3 * np.fft.fft(u)).real

def rhs(u, eq, g, nu):
    """u_t as a function of u: the equation's own F with spectral derivatives (autonomous: F must not use t)."""
    u_xxx = d_xxx(u) if eq.order >= 3 else 0
    return eq.F(x, None, u, d_x(u), d_xx(u), g(u), nu, u_xxx=u_xxx)

def n_steps(eq, nu):
    """Number of RK4 steps: half the RK4 stability limit of the stiffest mode of the linear term."""
    dt_max = 2.785 / eq.stiffness(nu, N_X / 2)
    return int(np.ceil(T / (0.5 * dt_max)))

def rk4_step(u, dt, eq, g, nu):
    k1 = rhs(u, eq, g, nu)
    k2 = rhs(u + 0.5 * dt * k1, eq, g, nu)
    k3 = rhs(u + 0.5 * dt * k2, eq, g, nu)
    k4 = rhs(u + dt * k3, eq, g, nu)
    return u + dt / 6 * (k1 + k2 * 2 + k3 * 2 + k4)

def solve(u0, eq, g, nu):
    """Solve from u0 to T; return the saved times t (n_t,) and solutions U (n_t, N_X)."""
    steps = n_steps(eq, nu)
    dt = T / steps
    u, U = u0.copy(), [u0.copy()]
    for n in range(1, steps + 1):
        u = rk4_step(u, dt, eq, g, nu)
        if n % SAVE_EVERY == 0:
            U.append(u.copy())
    t = np.linspace(0, T, steps + 1)[::SAVE_EVERY]
    return t, np.array(U)

def random_ic(rng, kind="sin"):
    """sin: u0 = s = sum_{j=1..3} A_j sin(j x + phi_j), A_j ~ U(-0.5, 0.5), phi_j ~ U(0, 2pi)   (|u0| <= 1.5)
    positive: u0 = 0.5 + s / 3, in [0, 1]  (Fisher-KPP blows up for u < 0). Same random draws for both kinds."""
    A = rng.uniform(-0.5, 0.5, size=3)
    phi = rng.uniform(0, 2 * np.pi, size=3)
    s = sum(A[j] * np.sin((j + 1) * x + phi[j]) for j in range(3))
    if kind == "sin":
        return s
    if kind == "positive":
        return 0.5 + s / 3
    raise ValueError(f"unknown initial condition {kind!r}")

def make_dense(name):
    """All N_EXP experiments of one data set: t (n_t,), U (N_EXP, n_t, N_X)."""
    eq_name, g, ic = SOURCES[name]
    eq = EQUATIONS[eq_name]()
    U = []
    for i in range(N_EXP):
        u0 = random_ic(np.random.default_rng(i), ic)      # experiment i: always the same draws
        t, Ui = solve(u0, eq, g, eq.nu_true)
        U.append(Ui)
    return t, np.array(U)

def sample(t, Uk, n_obs, sigma, rng):
    """n_obs different grid points of one experiment Uk (n_t, N_X), plus noise of std sigma * std(Uk)."""
    n_t, n_x = Uk.shape
    flat = rng.choice(n_t * n_x, size=n_obs, replace=False)
    it, ix = np.divmod(flat, n_x)
    # flat index -> (time index, space index)
    u_clean = Uk[it, ix]
    u_obs = u_clean + rng.normal(0.0,sigma * np.std(Uk), size = n_obs)
    return x[ix], t[it], u_clean, u_obs
def sample_sensors(t, Uk, n_sensors, n_times, sigma, rng):
    """Sensor layout: n_sensors fixed x positions (evenly spaced, random shift), each recorded at n_times evenly spaced times;same noise model as sample()"""
    n_t, n_x = Uk.shape
    ix = (np.round(np.arange(n_sensors) * n_x / n_sensors).astype(int) + rng.integers(n_x)) % n_x
    it = np.round(np.linspace(0,n_t-1,n_times)).astype(int)
    IT, IX = np.meshgrid(it, ix,indexing="ij")   #every sensor at every time
    it, ix = IT.ravel(),IX.ravel()
    u_clean = Uk[it, ix]
    u_obs = u_clean + rng.normal(0.0, sigma * np.std(Uk), size=len(u_clean))
    return x[ix], t[it], u_clean, u_obs
def make_sparse(t, U, n_obs, sig_pct,layout="scattered"):
    """Observations of all experiments for one (N, noise %) setting, joined into flat arrays."""
    rng = np.random.default_rng(n_obs + sig_pct)
    sigma = sig_pct / 100 # one fixed seed per setting
    if layout == "scattered":
        parts = [sample(t, U[e], n_obs, sigma, rng) for e in range(len(U))]
    elif layout == "sensors":
        n_s, n_t = SENSORS[n_obs]
        parts = [sample_sensors(t, U[e], n_s, n_t, sigma, rng) for e in range(len(U))]
    else:
        raise ValueError(f"unknown layout{layout!r}")
    return dict(x_obs=np.concatenate([p[0] for p in parts]),
                t_obs = np.concatenate([p[1] for p in parts]),
                u_clean=np.concatenate([p[2] for p in parts]), 
                u_obs=np.concatenate([p[3] for p in parts]),
                exp_id=np.repeat(np.arange(len(U)),[len(p[0]) for p in parts])
                )

def holdout_mask(t_obs, mode="late",t_cut=1.5, frac=0.26, seed=0):
    """True = held out (not trained on, used to test candidates).
    late: the time window t > t_cut (prototype rule; ~26% of the points)
    random: a random franction frac of the points (for the split pilot)"""
    if mode=="late":
        return t_obs > t_cut
    if mode == "random":
        return np.random.default_rng(seed).random(len(t_obs)) < frac
    raise ValueError(f"unknown hold-out mode {mode!r}")

def sparse_path(name, n_obs, sig_pct, layout="scattered",out=DATA):
    tag = "" if layout == "scattered" else "_sens" # scattered keeps the prototype's names
    return out / f"sparse_{name}_N{n_obs}_s{sig_pct}{tag}.npz"
def save_all(names=tuple(SOURCES), n_list=(50, 200, 1000), sig_list=(0,1,3),layouts=("scattered","sensors"), out=DATA):
    out.mkdir(exist_ok=True)
    for name in names:
        t, U = make_dense(name)
        nu_true = EQUATIONS[SOURCES[name][0]]().nu_true
        np.savez(out / f"dense_{name}.npz", x=x, t=t, U=U, nu=nu_true)
        for layout in layouts:
            for n_obs in n_list:
                for sig in sig_list:
                    np.savez(sparse_path(name, n_obs, sig, layout, out), **make_sparse(t, U, n_obs, sig,layout), nu=nu_true)
        print("wrote", name)

def load(name, n_obs, sig_pct, k,layout="scattered", out=DATA):
    """Observations of experiment k: dict with x_obs, t_obs, u_obs (noisy), u_clean."""
    s = np.load(sparse_path(name,n_obs, sig_pct, layout, out))
    m = s["exp_id"] == k
    return {key: s[key][m] for key in ("x_obs", "t_obs", "u_obs", "u_clean")}

if __name__ == "__main__":
    save_all()
