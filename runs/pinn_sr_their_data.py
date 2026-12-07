"""Check of our PINN-SR port on THEIR Burgers data (github.com/isds-neu/EQDiscovery, Examples/Discovery with Single
Dataset/Burgers/burgers.mat): u_t = -u u_x + 0.1 u_xx, x in [-8, 8), t in [0, 10]. Paper (Fig. 2a, 10 % noise):
u_t = -1.009 u u_x + 0.099 u_xx.

Their data pipeline, rebuilt with their seed (np.random.seed(1234) and the same order of random draws as their script,
including the draws of pyDOE's lhs, so the sensors, the train/validation split and the noise are theirs):
10 random sensors x all 101 times -> 1010 measurements; 80 % (808) for training; noise 0.1 * std(u_train) * N(0, 1).
Our pinn_sr.train is called unchanged. Only the domain differs from our data: x is shifted by +8 to [0, 16) (Burgers is
translation invariant, so the equation is unchanged), and pinn_sr's module `D` is replaced by a stub with this grid and
T = 10, which gives exactly their input scaling 2 (X - lb) / (ub - lb) - 1 and their collocation range lb + (ub - lb) lhs.
Our collocation points come from scipy's Latin hypercube (as in all our PINN-SR runs), not from pyDOE.

    python runs/pinn_sr_their_data.py --adam published      (their ADO Adam: lr 1e-3, betas 0.99 / 0.9)
    python runs/pinn_sr_their_data.py --adam adjusted       (our default: lr 1e-4, betas 0.9 / 0.999)
    python runs/pinn_sr_their_data.py --adam adjusted --known-backbone
        (the mode used in our comparison: -u u_x fixed, library [u_xx, 1, u, ..., u^5]; pass = u_xx ~ 0.1 and g = 0,
         i.e. no g term kept)
Data: data/external/burgers.mat (downloaded on first use if missing; 376 KB). Results: results/pinn_sr_their_data/.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.io as sio
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import compare.pinn_sr as S                                                     # noqa: E402

URL = ("https://raw.githubusercontent.com/isds-neu/EQDiscovery/master/Examples/"
       "Discovery%20with%20Single%20Dataset/Burgers/burgers.mat")
TRUE = {"u u_x": -1.0, "u_xx": 0.1}
TRUE_KB = {"u_xx": 0.1}                                  # their Burgers has g = 0: every g term should be dropped


def their_data(path, noise=0.1):
    """Their measurement design with their seed and draw order (BurgersEq_UniformSetting.py, __main__)."""
    d = sio.loadmat(path)
    t, x, Exact = np.real(d["t"]).ravel(), np.real(d["x"]).ravel(), np.real(d["usol"]).T          # Exact: (n_t, n_x)
    X, T = np.meshgrid(x, t)
    rs = np.random.RandomState(1234)
    idx_s = rs.choice(x.shape[0], 10, replace=False)
    X0, T0, E0 = X[:, idx_s], T[:, idx_s], Exact[:, idx_s]
    idx_t = rs.choice(t.shape[0], t.shape[0], replace=False)
    X0, T0, E0 = X0[idx_t, :], T0[idx_t, :], E0[idx_t, :]
    XT = np.hstack((X0.flatten()[:, None], T0.flatten()[:, None]))
    u_meas = E0.flatten()[:, None]
    idx_train = rs.choice(XT.shape[0], int(XT.shape[0] * 0.8), replace=False)
    X_tr, u_tr = XT[idx_train], u_meas[idx_train]
    rs.rand(50000, 2)                                   # pyDOE lhs(2, 50000): uniform draws, then one permutation per column
    rs.permutation(50000)
    rs.permutation(50000)
    u_tr = u_tr + noise * np.std(u_tr) * rs.randn(*u_tr.shape)
    return x, t, X_tr[:, 0], X_tr[:, 1], u_tr[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adam", choices=["published", "adjusted"], default="published")
    ap.add_argument("--known-backbone", action="store_true")
    ap.add_argument("--n-colloc", type=int, default=50000)
    ap.add_argument("--pre-iter", type=int, default=10000)
    ap.add_argument("--ado-adam", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "results" / "pinn_sr_their_data"))
    a = ap.parse_args()
    path = ROOT / "data" / "external" / "burgers.mat"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sL", "-o", str(path), URL], check=True)
    x, t, xo, to, uo = their_data(path)
    shift = -x[0]                                                               # x -> x + 8, domain [0, 16)
    S.D = SimpleNamespace(x=x + shift, T=float(t[-1]))
    adam = dict(ado_lr=1e-3, ado_betas=(0.99, 0.9)) if a.adam == "published" else {}
    cfg = S.SRConfig(n_colloc=a.n_colloc, pre_iter=a.pre_iter, ado_adam=a.ado_adam,
                     known_backbone=a.known_backbone, **adam)
    t0 = time.time()
    net, lam, final = S.train(cfg, *(torch.as_tensor(v) for v in (xo + shift, to, uo)))
    kb = a.known_backbone
    true = TRUE_KB if kb else TRUE
    found = {n: float(c) for n, c in zip(S.KB_NAMES if kb else S.NAMES, lam) if c != 0}
    errs = {n: abs(found.get(n, 0.0) - v) / abs(v) for n, v in true.items()}
    res = dict(adam=a.adam, known_backbone=kb, n_colloc=a.n_colloc, terms=found, correct_terms=set(found) == set(true),
               rel_err=errs, mean_rel_err=float(np.mean(list(errs.values()))), final=final,
               hours=(time.time() - t0) / 3600, paper="u_t = -1.009 u u_x + 0.099 u_xx (mean error 0.88 %)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.adam}{'_kb' if kb else ''}_nf{a.n_colloc}.json").write_text(json.dumps(res, indent=1, default=list))
    print(json.dumps(res, indent=1, default=list))


if __name__ == "__main__":
    main()
