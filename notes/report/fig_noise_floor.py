"""Figure for the acceptance report: why R = E_v / E_B loses its sharpness when the noise dominates.

With E = sigma^2 + a (noise variance + model error, held-out mean of squared errors):
    R = (sigma^2 + a_v) / (sigma^2 + a_B)       a_v / a_B = R_clean (the ratio measured against the clean values)
    python notes/report/fig_noise_floor.py   -> notes/report/fig_noise_floor.png
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
s = np.logspace(-2, 2.3, 400)                      # sigma^2 / a_B
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for rc, col in [(10, "#A32D2D"), (3, "#8A5A00"), (1.5, "#2F5F98")]:
    ax.plot(s, (s + rc) / (s + 1), color=col, lw=2, label=f"model really {rc:g}x worse (R_clean = {rc:g})")
ax.axhline(1.1, color="#333333", ls="--", lw=1.2)
ax.text(0.012, 1.17, "accept if R ≤ 1.1", fontsize=9, color="#333333")
# the failing chain: R 1.094 with R_clean 3.0  ->  sigma^2 / a_B = (3 - 1.094) / 0.094
x0 = (3 - 1.094) / 0.094
ax.plot([x0], [1.094], "o", color="#8A5A00", ms=7, zorder=5)
ax.annotate("eps 0.03, N 200, noise 3 %, k0:\nR 1.094 although R_clean 3.0\n(noise variance ≈ 20 × model error)",
            xy=(x0, 1.094), xytext=(0.012, 4.4), fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#555555"))
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("noise variance / baseline model error   (σ² / a_B)")
ax.set_ylabel("R = E_v / E_B")
ax.set_ylim(0.95, 12)
ax.legend(fontsize=8.5, frameon=False, loc="upper right")
ax.grid(alpha=0.25, which="both")
fig.tight_layout()
fig.savefig(HERE / "fig_noise_floor.png", dpi=220)
print("wrote", HERE / "fig_noise_floor.png")
