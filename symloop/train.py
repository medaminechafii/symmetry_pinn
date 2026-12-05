"""One training run: data loss + lam * PDE loss (+ mu * symmetry loss), Adam then L-BFGS.

    cfg = Config(source="cubic", n_obs=1000, sig_pct=1, k=0, arm="poly", seed=0)
    metrics = run(cfg, experiment="baseline")        # -> results/baseline/<label>_<hash>/

    python -m symloop.train configs/some_run.json --experiment baseline

Same seeds, steps and order of operations as the prototype's pinn_oracle.train_pinn.
"""
import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import torch

from symloop import data as D
from symloop.basis import Basis
from symloop.equations import EQUATIONS
from symloop.jets import as_inputs, detach, jets
from symloop.model import PositiveParam, SolutionNet, make_g
from symloop.sym_loss import LearnableGen, sym_loss, unit

RESULTS = D.ROOT / "results"
@dataclass
class Config:
    """Everything that defines a run. Two runs with equal configs are the same run."""
    #data
    equation: str = "burgers"
    source: str = "cubic"
    n_obs: int = 1000
    sig_pct: int = 1
    layout: str = "scattered"
    k: int = 0
    holdout: str = "late"
    #model and training
    arm: str = "poly"
    seed: int = 0
    nu0: float = 0.05 # starting guess for nu
    lam: float = 1.0  # weight of PDE loss in total loss
    n_colloc: int = 2000
    adam_steps: int = 4000
    lbfgs_iter: int = 2000
    #symmetry loss: on when W is given and mu > 0
    mu: float = 0.0    # weight of symmetry loss in total loss
    W: list = None  # candidate generators, original coefficients (m lists of 30)
    scale: list = None  # RMS of each column of A, computed ONCE from the baseline model and then fixed
    learn_gen:bool = False

    @property
    def use_sym(self):
        return self.W is not None and self.mu > 0
    
def run_id(cfg):
    """Readable label + short hash of the whole config: equal configs -> same folder, different -> never collide."""
    h = hashlib.sha1(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:8]
    return f"{cfg.source}_N{cfg.n_obs}_s{cfg.sig_pct}_k{cfg.k}_{cfg.arm}_seed{cfg.seed}_{h}"

def train(cfg,xo,to,uo,verbose=False):
    """Train on observations (xo, to, uo). Returns net, g, nu, gen (or None), history (n, 4) and the final losses."""
    eq = EQUATIONS[cfg.equation]()
    torch.manual_seed(cfg.seed)
    g = make_g(cfg.arm)
    torch.manual_seed(cfg.seed)
    net = SolutionNet()
    nu = PositiveParam(cfg.nu0)
    rng = np.random.default_rng(cfg.seed)
    xc,tc = as_inputs(rng.uniform(0.0,D.L,cfg.n_colloc),rng.uniform(0.0,D.T,cfg.n_colloc))
    basis,gen,V = None,None,None
    if cfg.use_sym:
        basis = Basis(eq)
        V = unit(np.array(cfg.W),np.array(cfg.scale))
        if cfg.learn_gen:
            gen = LearnableGen(V)
    params = list(net.parameters()) + list(nu.parameters()) + list(g.parameters()) + list(gen.parameters() if gen is not None else [])
    history = []
    def losses():
        J = jets(net, xc, tc, order=2 * eq.order - 1 if cfg.use_sym else eq.order)
        data = torch.mean((net(xo,to) - uo)**2)
        pde = torch.mean(eq.residual(J,xc,tc,g,nu())**2)
        sym = None
        if cfg.use_sym:
            A = basis.matrix(xc,tc,detach(J),g,nu())
            sym = sym_loss(A,gen() if gen is not None else V,cfg.scale)
        return data,pde,sym
    def total():
        data,pde,sym = losses()
        loss = data + cfg.lam * pde
        if sym is not None:
            loss = loss + cfg.mu * sym
        history.append((loss.item(), data.item(), pde.item(), sym.item() if sym is not None else np.nan))
        return loss
    opt = torch.optim.Adam(params, lr=1e-3)
    for step in range(cfg.adam_steps):
        loss = total()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if verbose and step % 500 == 0:
            print(f"  {step:5d}  loss {history[-1][0]:.3e}  data {history[-1][1]:.3e}  pde {history[-1][2]:.3e}")
    opt = torch.optim.LBFGS(params, max_iter=cfg.lbfgs_iter, line_search_fn="strong_wolfe",tolerance_grad = 1e-14,tolerance_change=1e-12)
    def closure():
        opt.zero_grad()
        loss = total()
        loss.backward()
        return loss
    opt.step(closure)
    data,pde,sym = losses()
    final = {"data": data.item(), "pde": pde.item(), "sym": sym.item() if sym is not None else None}
    return net, g, nu, gen, np.array(history), final

def run(cfg, experiment="default", verbose=True):
    """Train (unless already done) and save to results/<experiment>/<run_id>/. Returns the metrics."""
    assert D.SOURCES[cfg.source][0] == cfg.equation, f"data set {cfg.source!r} is {D.SOURCES[cfg.source][0]!r}, not {cfg.equation!r}"
    folder = RESULTS / experiment / run_id(cfg)
    if (folder / "metrics.json").exists():
        return json.loads((folder / "metrics.json").read_text())

    obs = D.load(cfg.source, cfg.n_obs, cfg.sig_pct, cfg.k, cfg.layout)
    hold = torch.as_tensor(D.holdout_mask(obs["t_obs"], cfg.holdout))
    x, t, u, uc = (torch.as_tensor(obs[key]) for key in ("x_obs", "t_obs", "u_obs", "u_clean"))
    if verbose:
        print(f"{folder.name}: {int((~hold).sum())} training points, {int(hold.sum())} held out")
    net, g, nu, gen, history, final = train(cfg, x[~hold], t[~hold], u[~hold], verbose)

    with torch.no_grad():
        pred = net(x, t)
    mse = lambda m, ref: float(torch.mean((pred[m] - ref[m]) ** 2))
    nu_hat = nu().item()
    metrics = {
        "run": folder.name, "experiment": experiment,
        "nu_hat": nu_hat, 
        "nu_err": abs(nu_hat - EQUATIONS[cfg.equation]().nu_true) / EQUATIONS[cfg.equation]().nu_true,
        "c": g.c.tolist() if hasattr(g, "c") else None,
        "data_final": final["data"], "pde_final": final["pde"], "sym_final": final["sym"],
        "noise_var": float(torch.mean((u - uc)[~hold] ** 2)),
        "n_train": int((~hold).sum()), "n_hold": int(hold.sum()),
        "err_hold": mse(hold, u),             # vs noisy observations: what the loop may use
        "err_hold_clean": mse(hold, uc),      # vs clean u: analysis only
        "lbfgs_evals": len(history) - cfg.adam_steps,
        "gen_final": gen().detach().tolist() if gen is not None else None,
    }

    folder.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), folder / "net.pt")
    torch.save(g.state_dict(), folder / "g.pt")
    torch.save(nu.state_dict(), folder / "nu.pt")
    if gen is not None:
        torch.save(gen.state_dict(), folder / "gen.pt")
    np.save(folder / "history.npy", history)
    (folder / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=1))     # written LAST: marks a finished run
    return metrics


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="one training run from a JSON config")
    ap.add_argument("config", help="JSON file with Config fields (missing fields take the defaults)")
    ap.add_argument("--experiment", default="default")
    a = ap.parse_args()
    cfg = Config(**json.loads(open(a.config).read()))
    print(json.dumps(run(cfg, a.experiment), indent=1))

