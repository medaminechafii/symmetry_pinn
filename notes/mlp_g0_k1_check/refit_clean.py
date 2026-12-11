"""g0, N 1000, noise 1 %, k1, MLP0: the combined model (3 true symmetries) failed the refit test (p 0.026).
Repeat both refits (same code path as symloop.loop.refit_sq_err) and compare the refitted networks against the NOISY
observations (what the test sees) and against the CLEAN solution at the same points (what we want)."""
import sys, json, numpy as np, torch
R = "/Users/mohamedaminechafii/research/symmetry-pinn"
sys.path.insert(0, R); sys.path.insert(0, R + "/experiments")
import final_eval as FE
from symloop import train as T, data as D
from symloop import loop as L
from symloop.equations import EQUATIONS
from compare import evaluate as E
exp = "final_mlp"
folder = next((T.RESULTS / exp).glob("loop_g0_N1000_s1_k1_MLP0_*"))
base = T.Config(**json.loads((folder / "loop_config.json").read_text())["base"])
log = [json.loads(l) for l in open(folder / "log.jsonl")]
B = T.Config(**{**base.__dict__, "seed": [e for e in log if e["step"] == "baseline"][0]["best_seed"]})
runs = FE.runs_of(base, exp)
comb = [c for c, m in runs if c.W is not None and len(c.W) == 3 and c.seed == B.seed]
print("combined runs found:", len(comb))
C = comb[0]
obs = D.load(base.source, base.n_obs, base.sig_pct, base.k, base.layout)
# capture the refitted networks' predictions: wrap net forward after refit by re-running refit and reading net
def refit(cfg):
    eq = EQUATIONS[cfg.equation](); net, g, nu = L.load_model(cfg, exp)
    for q in list(g.parameters()) + list(nu.parameters()): q.requires_grad_(False)
    train = torch.as_tensor(~D.holdout_mask(obs["t_obs"], cfg.holdout))
    x, t, u = (torch.as_tensor(obs[k]) for k in ("x_obs", "t_obs", "u_obs"))
    xc, tc = L.collocation(cfg)
    opt = torch.optim.LBFGS(net.parameters(), max_iter=2000, line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-12)
    def closure():
        opt.zero_grad(); J = L.jets(net, xc, tc, order=eq.order)
        loss = torch.mean((net(x[train], t[train]) - u[train]) ** 2) + cfg.lam * torch.mean(eq.residual(J, xc, tc, g, nu()) ** 2)
        loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        return net(x, t).numpy(), train.numpy()
out = {}
for name, cfg in (("baseline", B), ("combined", C)):
    pred, tr = refit(cfg)
    m = E.evaluate(E.ours(cfg, exp), cfg)
    out[name] = dict(noisy=float(np.mean((pred - obs["u_obs"]) ** 2)), noisy_train=float(np.mean((pred - obs["u_obs"])[tr] ** 2)),
                     noisy_hold=float(np.mean((pred - obs["u_obs"])[~tr] ** 2)), clean=float(np.mean((pred - obs["u_clean"]) ** 2)),
                     clean_hold=float(np.mean((pred - obs["u_clean"])[~tr] ** 2)), rhs_err=m["rhs_err"], nu_err=m["nu_err"])
    out[name]["e"] = (pred - obs["u_obs"]) ** 2
noise_var = float(np.mean((obs["u_obs"] - obs["u_clean"]) ** 2))
p, tstat = L.paired_test(out["combined"]["e"], out["baseline"]["e"])
print(f"noise variance {noise_var:.3e};  paired test combined vs baseline: p {p:.4f}, t {tstat:.2f}")
for k in ("baseline", "combined"):
    o = out[k]
    print(f"{k:9s} vs noisy: all {o['noisy']:.3e} train {o['noisy_train']:.3e} held-out {o['noisy_hold']:.3e} | vs CLEAN: all {o['clean']:.3e} held-out {o['clean_hold']:.3e} | rhs_err {o['rhs_err']:.2e} nu_err {100*o['nu_err']:.2f} %")
