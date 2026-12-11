"""Oracle objective (data + lam pde + mu sym, with the oracle's generators and scales) evaluated at the oracle's own
trained model and at the BASELINE's trained model. If the baseline scores lower, the oracle training is stuck."""
import sys, json, numpy as np, torch
sys.path.insert(0, "/Users/mohamedaminechafii/research/symmetry-pinn"); sys.path.insert(0, "/Users/mohamedaminechafii/research/symmetry-pinn/experiments")
import final_eval as FE
from symloop import train as T, data as D
from symloop.basis import Basis
from symloop.equations import EQUATIONS
from symloop.jets import as_inputs, jets, detach
from symloop.loop import load_model
from symloop.sym_loss import sym_loss, unit

def objective(O, model, exp="final_mlp"):
    eq = EQUATIONS[O.equation]()
    net, g, nu = model
    rng = np.random.default_rng(O.seed)
    xc, tc = as_inputs(rng.uniform(0.0, D.L, O.n_colloc), rng.uniform(0.0, D.T, O.n_colloc))
    obs = D.load(O.source, O.n_obs, O.sig_pct, O.k, O.layout)
    tr = torch.as_tensor(~D.holdout_mask(obs["t_obs"], O.holdout))
    x, t, u = (torch.as_tensor(obs[k])[tr] for k in ("x_obs", "t_obs", "u_obs"))
    J = jets(net, xc, tc, order=2 * eq.order - 1)
    data = torch.mean((net(x, t) - u) ** 2).item()
    pde = torch.mean(eq.residual(J, xc, tc, g, nu()) ** 2).item()
    A = Basis(eq).matrix(xc, tc, detach(J), g, nu())
    sym = sym_loss(A, unit(np.array(O.W), np.array(O.scale)), O.scale).item()
    return data + O.lam * pde + O.mu * sym, data, pde, sym

for src in ("cubic", "rd_cubic", "g0"):
    for sig in (1, 10):
        for k in (0, 1, 2):
            base = T.Config(equation=D.SOURCES[src][0], source=src, sig_pct=sig, k=k, arm="MLP0")
            true = [n for n in EQUATIONS[base.equation]().true_symmetries(src) if n not in ("d/dx", "d/dt")]
            B, O = FE.baseline_and_oracle(base, "final_mlp", true)
            LO = objective(O, load_model(O, "final_mlp"))
            LB = objective(O, load_model(B, "final_mlp"))
            print(f"{src:8s} s{sig:<2d} k{k} | oracle objective at ORACLE model {LO[0]:.3e} (sym {LO[3]:.1e}) | at BASELINE model {LB[0]:.3e} (sym {LB[3]:.1e}) | {'STUCK' if LB[0] < LO[0] else 'ok'}")

print("\n--- oracle objective at: ORACLE model | BASELINE net + EXACT law (g = true g, nu = 0.1) ---")
class Exact(torch.nn.Module):
    def __init__(self, f): super().__init__(); self.f = f
    def forward(self, u): return self.f(u)
class Const(torch.nn.Module):
    def __init__(self, v): super().__init__(); self.v = torch.tensor(v, dtype=torch.float64)
    def forward(self): return self.v
for src in ("cubic", "rd_cubic", "g0"):
    gtrue = {"cubic": lambda u: -u ** 3, "rd_cubic": lambda u: -u ** 3, "g0": lambda u: 0 * u}[src]
    for sig in (1, 10):
        for k in (0, 1, 2):
            base = T.Config(equation=D.SOURCES[src][0], source=src, sig_pct=sig, k=k, arm="MLP0")
            true = [n for n in EQUATIONS[base.equation]().true_symmetries(src) if n not in ("d/dx", "d/dt")]
            B, O = FE.baseline_and_oracle(base, "final_mlp", true)
            LO = objective(O, load_model(O, "final_mlp"))
            netB = load_model(B, "final_mlp")[0]
            LX = objective(O, (netB, Exact(gtrue), Const(EQUATIONS[base.equation]().nu_true)))
            print(f"{src:8s} s{sig:<2d} k{k} | ORACLE {LO[0]:.3e} (data {LO[1]:.1e} pde {LO[2]:.1e} sym {LO[3]:.1e}) | B net + exact law {LX[0]:.3e} (data {LX[1]:.1e} pde {LX[2]:.1e} sym {LX[3]:.1e}) | {'oracle STUCK' if LX[0] < LO[0] else 'oracle at least as low'}")
