import sys, numpy as np, torch
exec(open("/Users/mohamedaminechafii/research/symmetry-pinn/notes/mlp_oracle_check/objective.py").read().split("for src in")[0])
class Scaled(torch.nn.Module):
    def __init__(self, g, a): super().__init__(); self.g, self.a = g, a
    def forward(self, u): return self.a * self.g(u)
for src, sig, k in (("cubic", 1, 2), ("rd_cubic", 1, 1), ("cubic", 1, 0)):
    base = T.Config(equation=D.SOURCES[src][0], source=src, sig_pct=sig, k=k, arm="MLP0")
    true = [n for n in EQUATIONS[base.equation]().true_symmetries(src) if n not in ("d/dx", "d/dt")]
    B, O = FE.baseline_and_oracle(base, "final_mlp", true)
    net, g, nu = load_model(B, "final_mlp")
    print(src, sig, k, "baseline g_hat scaled by a: sym =", {a: f"{objective(O, (net, Scaled(g, a), nu))[3]:.2e}" for a in (1.0, 0.5, 0.25, 0.0)})
