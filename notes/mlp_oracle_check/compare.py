import sys, json, numpy as np
sys.path.insert(0, "/Users/mohamedaminechafii/research/symmetry-pinn"); sys.path.insert(0, "/Users/mohamedaminechafii/research/symmetry-pinn/experiments")
import final_eval as FE
from compare import evaluate as E
from symloop import train as T, data as D
for src in ("cubic", "rd_cubic", "g0"):
    for sig in (1, 10):
        for k in (0, 1, 2):
            base = T.Config(equation=D.SOURCES[src][0], source=src, sig_pct=sig, k=k, arm="MLP0")
            true = [n for n in FE.EQUATIONS[base.equation]().true_symmetries(src) if n not in FE.O.TRIVIAL]
            B, O = FE.baseline_and_oracle(base, "final_mlp", true)
            mB, mO = (json.loads((T.RESULTS / "final_mlp" / T.run_id(c) / "metrics.json").read_text()) if False else None for c in (B, O))
            rows = {}
            for name, c in (("B", B), ("O", O)):
                m = [json.loads(p.read_text()) for p in (T.RESULTS / "final_mlp").glob(f"{src}_N1000_s{sig}_k{k}_MLP0_seed{c.seed}_*/metrics.json")
                     if json.loads((p.parent / "config.json").read_text()) == {**json.loads((p.parent / "config.json").read_text()), "W": c.W, "mu": c.mu, "learn_gen": c.learn_gen}]
                m = m[0]
                me = E.ours(c, "final_mlp")
                J = E.true_jets(src, k); u = J["u"]
                gh = me["g_hat"](u); gt = D.SOURCES[src][1](u)
                c3 = float(np.dot(gh, u**3) / np.dot(u**3, u**3))
                resid3 = float(np.sqrt(np.mean((gh - c3 * u**3) ** 2)) / np.sqrt(np.mean(gh ** 2) + 1e-30))
                g0v = float(me["g_hat"](np.array([0.0]))[0])
                rows[name] = dict(data=m["data_final"], pde=m["pde_final"], sym=m.get("sym_final"), noise=m["noise_var"],
                                  hold=m["err_hold"], nu=m["nu_hat"], c3=c3, not_cubic=resid3, g0=g0v,
                                  urange=(float(u.min()), float(u.max())))
            b, o = rows["B"], rows["O"]
            print(f"{src} s{sig} k{k} | data/noise B {b['data']/b['noise']:.2f} O {o['data']/o['noise']:.2f} | pde B {b['pde']:.1e} O {o['pde']:.1e} | sym O {o['sym']:.1e}"
                  f" | nu B {b['nu']:.4f} O {o['nu']:.4f} | c3 B {b['c3']:.3f} O {o['c3']:.3f} | non-cubic B {b['not_cubic']:.2f} O {o['not_cubic']:.2f} | g(0) B {b['g0']:.3f} O {o['g0']:.3f} | u {o['urange'][0]:.2f}..{o['urange'][1]:.2f}")
