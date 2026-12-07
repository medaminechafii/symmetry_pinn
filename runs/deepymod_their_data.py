"""Check of our DeePyMoD port on THEIR Burgers example (github.com/PhIMaL/DeePyMoD, master, examples/PDE_Burgers.ipynb
and examples/PDE_Burgers_noise.ipynb): u_t = 0.1 u_xx - u u_x, delta-peak initial condition (A = 1), exact solution.
Their published results (float32, GPU):
     5 % noise, Threshold(0.1):  u_t = 0.0951 u_xx - 1.0045 u u_x
   100 % noise, Threshold(0.3):  u_t = 0.0676 u_xx - 1.0867 u u_x

Their data pipeline, rebuilt with their seeds and draw order (np.random.seed(42), torch.manual_seed(0)):
grid x = linspace(-3, 4, 100), t = linspace(0.5, 5, 50) (float32); noise noise_level * std(u) * N(0, 1) drawn with
default_rng(42) on the full grid; torch.randperm -> 2000 random samples; np.random.permutation shuffle.
Their settings: NN(2, [50, 50, 50, 50], 1); Library1D(poly_order 2, diff_order 3); TrainTestPeriodic(50, 200, 1e-5);
Adam(lr 1e-3, betas 0.99 / 0.99, amsgrad); train(write_iterations 25, max_iterations 100000, delta 1e-4, patience 200).
Our compare.deepymod.train is called with these settings. Differences that remain: float64 on the CPU; the 80/20
train/test split and the network initialisation use our seeds (train() draws them), not their np.random.shuffle.

    python runs/deepymod_their_data.py --noise 0.05 --logic theirs     (their train() loop)
    python runs/deepymod_their_data.py --noise 0.05 --logic ours       (our 3 changes of 65e213a)
    python runs/deepymod_their_data.py --noise 1.0 --logic theirs      (threshold 0.3, as their noisy notebook)
Results: results/deepymod_their_data/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from numpy.random import default_rng

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import compare.deepymod as M                                                     # noqa: E402

THEIRS = {0.05: {"u_xx": 0.0951, "u u_x": -1.0045}, 1.0: {"u_xx": 0.0676, "u u_x": -1.0867}}
TRUE = {"u_xx": 0.1, "u u_x": -1.0}


def burgers_delta(x, t, v, A):
    """Their deepymod.data.burgers.burgers_delta: exact solution for u(x, 0) = A delta(x); coords (t, x)."""
    x, t = torch.meshgrid(x, t, indexing="ij")
    R = torch.tensor(A / (2 * v))
    z = x / torch.sqrt(4 * v * t)
    u = torch.sqrt(v / (np.pi * t)) * ((torch.exp(R) - 1) * torch.exp(-(z ** 2))) / (1 + (torch.exp(R) - 1) / 2 * torch.erfc(z))
    return torch.cat((t.reshape(-1, 1), x.reshape(-1, 1)), dim=1), u.view(-1, 1)


def their_data(noise_level, n_samples=2000):
    """Their Dataset(burgers_delta, preprocess noise, Subsample_random, shuffle) with their seeds and draw order."""
    np.random.seed(42)
    torch.manual_seed(0)
    coords, u = burgers_delta(torch.linspace(-3, 4, 100), torch.linspace(0.5, 5.0, 50), 0.1, 1.0)
    u = u + torch.tensor(default_rng(42).normal(0.0, noise_level * torch.std(u).item(), size=u.shape), dtype=torch.float32)
    idx = torch.randperm(coords.shape[0])[:n_samples]
    coords, u = coords[idx], u[idx]
    perm = np.random.permutation(np.arange(len(u)))
    return coords[perm].double(), u[perm].double()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", type=float, choices=[0.05, 1.0], default=0.05)
    ap.add_argument("--logic", choices=["theirs", "ours"], default="theirs")
    ap.add_argument("--max-iter", type=int, default=100000)
    ap.add_argument("--out", default=str(ROOT / "results" / "deepymod_their_data"))
    a = ap.parse_args()
    X, y = their_data(a.noise)
    cfg = M.DConfig(hidden=(50, 50, 50, 50), poly_order=2, diff_order=3, threshold=0.1 if a.noise == 0.05 else 0.3,
                    conv_delta=1e-4, conv_patience=200, max_iter=a.max_iter, their_logic=a.logic == "theirs")
    t0 = time.time()
    net, xi, final = M.train(cfg, X, y)
    found = {n: float(c) for n, c in zip(M.names(cfg), xi) if c != 0}
    errs = {n: abs(found.get(n, 0.0) - v) / abs(v) for n, v in TRUE.items()}
    res = dict(noise=a.noise, logic=a.logic, threshold=cfg.threshold, terms=found, correct_terms=set(found) == set(TRUE),
               rel_err=errs, mean_rel_err=float(np.mean(list(errs.values()))), theirs=THEIRS[a.noise], final=final,
               hours=(time.time() - t0) / 3600)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"noise{a.noise:g}_{a.logic}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
