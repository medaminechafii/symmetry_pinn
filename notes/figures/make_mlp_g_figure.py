"""Learned source g_hat(u) of the MLP0 block (no polynomial assumption): baseline, loop (final model), oracle, UPINN
against the true g, experiment k0, noise 1 % and 10 %. Read-only: stored models of results/final_mlp.
u range = range of the training observations (the only range where g_hat is determined).
Output: notes/figures/mlp_g_hat.pdf / .png"""
import sys, json, numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/Users/mohamedaminechafii/research/symmetry-pinn"
sys.path.insert(0, R); sys.path.insert(0, R + "/experiments")
import final_eval as FE
from compare import evaluate as E, upinn as U
from symloop import train as T, data as D
from symloop.equations import EQUATIONS
exp, K = "final_mlp", int(sys.argv[1]) if len(sys.argv) > 1 else 0
SOURCES = [("g0", "g = 0"), ("burgers_const", "g = 0.5"), ("cubic", "g = -u³"), ("rd_cubic", "RD, g = -u³"),
           ("cubic_e01", "g = -u³ - 0.1u² (control)")]
SERIES = [("baseline", "#257de0", "-"), ("loop", "#f47230", "-"), ("oracle", "#00b894", "--"), ("UPINN", "#f2a600", ":")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
fig, axes = plt.subplots(2, len(SOURCES), figsize=(11, 4.6), sharex=False)
for col, (src, title) in enumerate(SOURCES):
    for row, sig in enumerate((1, 10)):
        ax = axes[row, col]
        folder = next((T.RESULTS / exp).glob(f"loop_{src}_N1000_s{sig}_k{K}_MLP0_*"))
        base = T.Config(**json.loads((folder / "loop_config.json").read_text())["base"])
        eq = EQUATIONS[base.equation]()
        true = [n for n in eq.true_symmetries(src) if n not in ("d/dx", "d/dt")]
        B, orc = FE.baseline_and_oracle(base, exp, true)
        res = json.loads((folder / "result.json").read_text())
        final = T.Config(**json.loads((T.RESULTS / exp / res["final_run"] / "config.json").read_text()))
        (_, _, u_obs), _ = E.observations(B)
        u = np.linspace(u_obs.min(), u_obs.max(), 300)
        up = next((T.RESULTS / exp).glob(f"upinn_{src}_N1000_s{sig}_k{K}_seed0_*"))
        ucfg = U.UConfig(**json.loads((up / "config.json").read_text()))
        Un, Fn, nun = U.UNet(ucfg.width, ucfg.depth), U.FNet(ucfg.width, ucfg.depth), U.PositiveParam(ucfg.nu0)
        for net, name in ((Un, "U"), (Fn, "F"), (nun, "nu")):
            net.load_state_dict(torch.load(up / f"{name}.pt")); net.double() if hasattr(net, "double") else None
        g = dict(baseline=E.ours(B, exp)["g_hat"], loop=E.ours(final, exp)["g_hat"],
                 oracle=E.ours(orc, exp)["g_hat"] if orc is not B else None, UPINN=U.as_method(ucfg, Un, Fn, nun)["g_hat"])
        gt = D.SOURCES[src][1](u) * np.ones_like(u)
        ax.plot(u, gt, color="#3a3a3a", lw=2.6, alpha=0.35, label="true g", zorder=1)
        for name, c, ls in SERIES:
            if g[name] is None or (name == "loop" and res["final"] == "baseline"):
                continue
            ax.plot(u, g[name](u), color=c, ls=ls, lw=1.4, label=name, zorder=2)
        span = max(np.ptp(gt), 0.2)
        ax.set_ylim(gt.min() - 0.6 * span, gt.max() + 0.6 * span)
        if res["final"] == "baseline":
            ax.text(0.03, 0.04, "loop final = baseline", transform=ax.transAxes, fontsize=7, color="#6b6b6b")
        if row == 0: ax.set_title(title, fontsize=9)
        if col == 0: ax.set_ylabel(f"noise {sig} %\n$\\hat g(u)$")
        if row == 1: ax.set_xlabel("u")
h, l = axes[0, 2].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.95))
for ext in ("pdf", "png"):
    fig.savefig(f"{R}/notes/figures/mlp_g_hat_k{K}.{ext}", dpi=200, bbox_inches="tight")
print("written")
