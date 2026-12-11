"""Exact law fixed (g true, nu 0.1), baseline network refitted to data + lam pde (sym is 0 for the exact law at any
network) -> a point of the oracle objective. Lower than the oracle's final value = oracle training stuck."""
import sys, numpy as np, torch
sys.path.insert(0, "/Users/mohamedaminechafii/research/symmetry-pinn/notes/mlp_oracle_check")
exec(open("/Users/mohamedaminechafii/research/symmetry-pinn/notes/mlp_oracle_check/objective.py").read().split("for src in")[0])
from compare import evaluate as E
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
            eq = EQUATIONS[base.equation]()
            true = [n for n in eq.true_symmetries(src) if n not in ("d/dx", "d/dt")]
            B, O = FE.baseline_and_oracle(base, "final_mlp", true)
            LO = objective(O, load_model(O, "final_mlp"))
            net = load_model(B, "final_mlp")[0]; g, nu = Exact(gtrue), Const(eq.nu_true)
            rng = np.random.default_rng(O.seed)
            xc, tc = as_inputs(rng.uniform(0.0, D.L, O.n_colloc), rng.uniform(0.0, D.T, O.n_colloc))
            obs = D.load(O.source, O.n_obs, O.sig_pct, O.k, O.layout)
            tr = torch.as_tensor(~D.holdout_mask(obs["t_obs"], O.holdout))
            x, t, u = (torch.as_tensor(obs[kk])[tr] for kk in ("x_obs", "t_obs", "u_obs"))
            opt = torch.optim.LBFGS(net.parameters(), max_iter=500, line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-12)
            def closure():
                opt.zero_grad()
                J = jets(net, xc, tc, order=eq.order)
                l = torch.mean((net(x, t) - u) ** 2) + O.lam * torch.mean(eq.residual(J, xc, tc, g, nu()) ** 2)
                l.backward(); return l
            opt.step(closure)
            LX = objective(O, (net, g, nu))
            mO = E.evaluate(E.ours(O, "final_mlp"), O)
            print(f"{src:8s} s{sig:<2d} k{k} | oracle objective: ORACLE {LO[0]:.3e} | exact law + refitted net {LX[0]:.3e} | {'STUCK' if LX[0] < LO[0] else 'not shown'} | oracle rhs_err {mO['rhs_err']:.3g}, nu_err {100*mO['nu_err']:.1f} %", flush=True)
