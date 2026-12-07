"""The symmetry loop for one data set (design notes section 9; acceptance rule section 17, old rule section 15.5).
    lc = LoopConfig(base=Config(source="cubic", n_obs=1000, sig_pct=1, k=0, arm="poly"))
    result = run_loop(lc, experiment="loop_n1000")          # -> results/loop_n1000/loop_<label>_<hash>/

    python -m symloop.loop configs/some_loop.json --experiment loop_n1000

1. baseline B: the base config with each of base_seeds; keep the smaller held-out error E_B.
   Column scales from B, fixed for the whole chain.
2. pass p: SVD of the current model M, orthogonal to d/dx, d/dt and the accepted directions -> candidates, prepared
   (clean / sparse / none). Each candidate v ALONE: B's setup + mu L_sym(v), then the acceptance rule (decide).
   The pass stops after max_rej rejections or max_cand candidates.
   Acceptance test "refit" (default): freeze the law (g_hat, nu_hat) of the candidate run and of B, retrain only the
   network for each (refit_sq_err), and compare their errors at ALL observations with the paired test.
   "heldout" (old rule): R = E_v / E_B <= 1 + delta and the paired test on the held-out points.
3. nothing new accepted -> stop. Otherwise COMBINED training with all accepted -> new M if it passes the same test.
Every training is a normal train.run (cached by its config hash); every step is appended to log.jsonl.
The true generators are used ONLY in the log, for evaluation (keys res / true_found); no decision reads them.
"""
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import torch
from scipy import stats

from symloop import candidates as C
from symloop import data as D
from symloop.basis import Basis, generator_vector
from symloop.equations import EQUATIONS
from symloop.jets import as_inputs, detach, jets
from symloop.model import PositiveParam, SolutionNet, make_g
from symloop.sym_loss import rms_scale
from symloop.train import RESULTS, Config, run, run_id

@dataclass
class LoopConfig:
    """Everything that defines a chain. Defaults: design section 9 + the rule of section 15.5."""
    base: Config = field(default_factory=Config) #data set + model + training(seed, mu, W are set by the loop)
    base_seeds: list = field(default_factory=lambda: [0,1])
    max_passes: int = 2
    max_cand: int = 5
    max_rej: int = 2
    mu: float = 1.0
    prep: str = "clean"
    thr: float = 0.1 #cleaning threshold, relative to the largest original coefficient
    learn: bool = True # train the candidate's non-zero components with the model
    test: str = "refit" # acceptance test: "refit" (section 17) or "heldout" (R and paired test, section 15.5)
    refit_iter: int = 2000 # L-BFGS iterations of each refit (test "refit")
    delta: float = 0.1 #accept only if R = E_v / E_B <= 1 + delta
    paired: bool = True # ... and the paired t-test does not find the candidate significantly worse
    alpha: float = 0.05
    max_drift: float = None # degrees; None = no drift limit (section 15.2). The logged prototype rule used 10.
    dup: float = 0.05 # a candidate closer than this to the known span is a duplicate
def loop_id(lc):
    h = hashlib.sha1(json.dumps(asdict(lc),sort_keys=True).encode()).hexdigest()[:8]
    b = lc.base
    return f"loop_{b.source}_N{b.n_obs}_s{b.sig_pct}_k{b.k}_{b.arm}_{h}"

def load_model(cfg,experiment):
    """The saved network, g_hat and nu_hat of a finished train.run."""
    folder = RESULTS / experiment / run_id(cfg)
    net = SolutionNet()
    net.load_state_dict(torch.load(folder / "net.pt"))
    g = make_g(cfg.arm)
    g.load_state_dict(torch.load(folder / "g.pt"))
    nu = PositiveParam(cfg.nu0)
    nu.load_state_dict(torch.load(folder / "nu.pt"))
    return net, g, nu
def collocation(cfg):
    """The run's collocation points: same rng and order as in the train.train."""
    rng = np.random.default_rng(cfg.seed)
    return as_inputs(rng.uniform(0.0, D.L,cfg.n_colloc), rng.uniform(0.0, D.T,cfg.n_colloc))

def matrix(cfg, experiment, basis):
    """A (n x 30) of a trained run at its own collocation points, as na numpy array."""
    net, g, nu = load_model(cfg,experiment)
    x, t = collocation(cfg)
    J = detach(jets(net, x, t, order=2 * basis.eq.order - 1, with_t=False))
    return basis.matrix(x, t, J, g,nu()).detach().numpy()

def held_out_sq_err(cfg, experiment):
    """Squared error against the NOIST observations at each held-out point (one number per point)."""
    net,_,_ = load_model(cfg, experiment)
    obs = D.load(cfg.source, cfg.n_obs, cfg.sig_pct, cfg.k, cfg.layout)
    hold = D.holdout_mask(obs["t_obs"], cfg.holdout)
    with torch.no_grad():
        pred = net(torch.as_tensor(obs["x_obs"][hold]),torch.as_tensor(obs["t_obs"][hold])).numpy()
    return (pred - obs["u_obs"][hold])**2

def refit_sq_err(cfg, experiment, iters):
    """Freeze the law (g_hat, nu_hat) of a finished run and retrain ONLY its network, from its trained weights, on the
    training points: data + lam * PDE loss, no symmetry loss, L-BFGS, the run's collocation points.
    Returns the squared error against the NOISY observations at ALL points (training and held-out): fair between two
    refits, because both have the same freedom (the network) and differ only in the law."""
    eq = EQUATIONS[cfg.equation]()
    net, g, nu = load_model(cfg, experiment)
    for q in list(g.parameters()) + list(nu.parameters()):
        q.requires_grad_(False)
    obs = D.load(cfg.source, cfg.n_obs, cfg.sig_pct, cfg.k, cfg.layout)
    train = torch.as_tensor(~D.holdout_mask(obs["t_obs"], cfg.holdout))
    x, t, u = (torch.as_tensor(obs[key]) for key in ("x_obs", "t_obs", "u_obs"))
    xc, tc = collocation(cfg)
    opt = torch.optim.LBFGS(net.parameters(), max_iter=iters, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-14, tolerance_change=1e-12)
    def closure():
        opt.zero_grad()
        J = jets(net, xc, tc, order=eq.order)
        loss = torch.mean((net(x[train], t[train]) - u[train]) ** 2) + cfg.lam * torch.mean(eq.residual(J, xc, tc, g, nu()) ** 2)
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return ((net(x, t) - u) ** 2).numpy()
    
def paired_test(e_v, e_B):
    """One-sided paired t-test of "the candidate is worse": d_i = e_v,i - e_B,i at the same held-out points.
    Returns (p, t); small p = significantly worse.  The noise variance cancels in mean(d)."""
    d = e_v - e_B
    sd = d.std(ddof=1)
    if sd == 0:
        return 0.5, 0.0
    t = d.mean() / (sd / np.sqrt(len(d)))
    return float(stats.t.sf(t, len(d) - 1)), float(t)


def decide(lc, R, p, drift, dup_after):
    """None = accept, else the reason for rejection (in this order). p: the paired test of the chosen test."""
    if lc.test == "refit":
        if p < lc.alpha:
            return "refit"
    else:
        if R > 1 + lc.delta:
            return "R"
        if lc.paired and p < lc.alpha:
            return "paired"
    if lc.max_drift is not None and drift > lc.max_drift:
        return "drift"
    if dup_after < lc.dup:
        return "duplicate after training"
    return None

def prepare(lc, V, A_n, scale):
    """Tidy the raw SVD candidates (section 2.3 / 15.1): clean, sparse (rotate the first 3, then clean), or none."""
    if lc.prep == "clean":
        return np.array([C.clean(v, scale, lc.thr) for v in V])
    if lc.prep == "sparse":
        n_rot = min(3, len(V))
        Vr = np.array([C.clean(v, scale, lc.thr) for v in C.sparse_rotate(V[:n_rot], scale)])
        Vr = Vr[np.argsort(np.linalg.norm(A_n @ Vr.T, axis=0))]          # best satisfied first
        return np.vstack([Vr] + [C.clean(v, scale, lc.thr)[None] for v in V[n_rot:]])
    return V

def run_loop(lc, experiment="loop", verbose=True):
    eq = EQUATIONS[lc.base.equation]()
    basis = Basis(eq)
    folder = RESULTS / experiment / loop_id(lc)
    folder.mkdir(parents=True, exist_ok = True)
    (folder / "loop_config.json").write_text(json.dumps(asdict(lc), indent=1))
    log_path = folder / "log.jsonl"
    log_path.unlink(missing_ok = True)
    def log(**entry):
        entry["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        if verbose:
            print(" ", {k: v for k, v in entry.items() if k not in ("v", "v_final", "accepted_vectors", "time")}, flush=True)

    def train_with(V,seed):
        """B's setup + mu L_sym(rows of V, scaled coordinates); returns (config, metrics)."""
        cfg = replace(lc.base, seed=seed,mu=lc.mu, W=C.original(V,scale).tolist(),scale=scale.tolist(),learn_gen=lc.learn)
        return cfg, run(cfg, experiment, verbose=False)
    
    def errors(cfg):
        """Per-point errors the paired test compares: refit errors at all points, or held-out errors."""
        if lc.test == "refit":
            return refit_sq_err(cfg, experiment, lc.refit_iter)
        return held_out_sq_err(cfg, experiment)

    trivial = [np.eye(30)[i] for i in C.TRIVIAL]
    named = [gn for gn in eq.GENERATORS if gn not in ("d/dx", "d/dt")]
    def res(vecs):
        """EVALUATION ONLY: distance of each non-trivial true generator from span{d/dx, d/dt, vecs}."""
        return {gn: C.span_distance(generator_vector(eq.GENERATORS[gn]) * scale, trivial + list(vecs)) for gn in named}
    base_cfgs = [replace(lc.base, seed=s, mu=0.0, W=None, scale=None,learn_gen=False) for s in lc.base_seeds]
    base = [run(c, experiment,verbose=False) for c in base_cfgs]
    best = int(np.argmin([m["err_hold"] for m in base]))
    B_cfg, B = base_cfgs[best], base[best]
    E_B, seed = B["err_hold"], B_cfg.seed
    e_B = errors(B_cfg)
    scale = rms_scale(matrix(B_cfg, experiment, basis))
    log(step="baseline", test = lc.test, E=[m["err_hold"] for m in base], seeds=list(lc.base_seeds), best_seed=seed, E_B=E_B,
        nu_hat=B["nu_hat"], c=B["c"])
    accepted, acc_runs = [], []
    M_cfg, M = B_cfg, B
    for p in range(1,lc.max_passes + 1):
        A_n = matrix(M_cfg, experiment, basis) / scale
        V_raw, sv = C.svd_candidates(A_n,trivial + accepted, lc.max_cand)
        V = prepare(lc,  V_raw, A_n, scale)
        log(step="svd", p=p,model="baseline" if M_cfg is B_cfg else "combined", sing_values=sv.tolist())
        new, n_rej = [], 0
        for j, v in enumerate(V, start=1):
            dup = C.span_distance(v,trivial + accepted + new)
            if dup < lc.dup:
                log(step="duplicate", p=p,j=j,dist=dup)
                continue
            cfg, m = train_with(v, seed)
            v_fin = np.array(m["gen_final"][0]) if lc.learn else v
            R = m["err_hold"] / E_B
            p_val, t_val = paired_test(errors(cfg), e_B)
            drift = C.angle_deg(v, v_fin)
            dup_after = C.span_distance(v_fin, trivial + accepted + new)
            reason = decide(lc, R, p_val, drift, dup_after)
            log(step="candidate", p=p, j=j, accepted=reason is None, reason=reason, R=R,
                R_clean=m["err_hold_clean"] / B["err_hold_clean"], p_paired=p_val, t_paired=t_val,
                drift_deg=drift, dup_after=dup_after, nu_hat=m["nu_hat"], c=m["c"],
                v=v.tolist(), v_final=v_fin.tolist(), res=res([v_fin]))
            if reason is None:
                new.append(v_fin)
                acc_runs.append((cfg,m))
            elif reason != "duplicate after training":
                n_rej += 1
                if n_rej >= lc.max_rej:
                    break
        if not new:
            log(step="stop", p=p, reason="nothing new accepted")
            break
        accepted += new
        if len(accepted) == 1:
            comb_cfg, comb = acc_runs[0]                  # the single accepted run already is "B + all accepted"
        else:
            comb_cfg, comb = train_with(np.array(accepted), seed)
        R_c = comb["err_hold"] / E_B
        p_c = paired_test(errors(comb_cfg), e_B)[0]
        ok = p_c >= lc.alpha if lc.test == "refit" else R_c <= 1 + lc.delta
        log(step="combined", p=p, n_accepted=len(accepted), R=R_c, p_paired=p_c, ok=ok, nu_hat=comb["nu_hat"], c=comb["c"])
        if ok:
            M_cfg, M = comb_cfg, comb
        if p == lc.max_passes:
            log(step="stop", p=p, reason="max_passes reached")
    # result (true generators: evaluation only)
    true = [gn for gn in eq.true_symmetries(lc.base.source) if gn not in ("d/dx", "d/dt")]
    dist = res(accepted)
    result = dict(step="result", n_accepted=len(accepted), final="baseline" if M_cfg is B_cfg else "combined",
                  final_run=run_id(M_cfg), nu_err=abs(M["nu_hat"] - eq.nu_true) / eq.nu_true,
                  nu_err_base=abs(B["nu_hat"] - eq.nu_true) / eq.nu_true, c=M["c"], c_base=B["c"],
                  res=dist, true_found={gn: dist[gn] < 0.1 for gn in true},
                  accepted_vectors=[a.tolist() for a in accepted])
    log(**result)
    (folder / "result.json").write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="one loop chain from a JSON config")
    ap.add_argument("config", help='JSON: {"base": {Config fields}, other LoopConfig fields}; missing = defaults')
    ap.add_argument("--experiment", default="loop")
    a = ap.parse_args()
    d = json.loads(open(a.config).read())
    lc = LoopConfig(base=Config(**d.pop("base", {})), **d)
    print(json.dumps(run_loop(lc, a.experiment), indent=1))