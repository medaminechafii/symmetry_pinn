"""Figures for the 2026-11-30 presentation, English and Japanese labels.
All numbers are copied from the notes (week6_learned_g_stage1.md sections 8, 10; symmetry_loop_design.md sections 11, 12).

    .venv/bin/python notes/presentation/2026-11-30/make_figures.py   -> fig/*_en.png, fig/*_jp.png
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "fig"
OUT.mkdir(exist_ok=True)
INK, TEAL, CORAL, AMBER, GREY = "#1F4E5F", "#2E8B8B", "#C06030", "#D9A441", "#9095A6"  # weekly-report palette

T = {
    "en": dict(
        font="Hiragino Sans",
        visited="range visited by the solution", true_g=r"true: $-u^3$", other=r"$-1.2u^3+0.8u^5$",
        eps_x=r"breaking $\varepsilon$ in $g=-u^3+\varepsilon u$", gap_y="gap (decades)",
        exact="exact equation: gap 14", band="learned ĝ: ε_eff 0.02–0.09",
        gap3="SVD gap at count 3", epseff="ε_eff of the learned ĝ",
        cubic="cubic\n(true)", e003="ε = 0.03\n(false)", e01="ε = 0.1\n(false)",
        res_x="distance of candidate from scaling (sin angle)", R_y="R = E_cand / E_base",
        accept=r"accept if $R \leq 1.1$", tru="cubic: scaling TRUE", fal="ε data: scaling FALSE",
        before="fixed candidate", after="learnable coefficients",
        c_true="cubic (true)", c_false="ε = 0.1 (false)",
    ),
    "jp": dict(
        font="Hiragino Sans",
        visited="解が通る u の範囲", true_g=r"真: $-u^3$", other=r"$-1.2u^3+0.8u^5$",
        eps_x=r"$g=-u^3+\varepsilon u$ の破れ $\varepsilon$", gap_y="ギャップ（桁）",
        exact="厳密な方程式: ギャップ 14", band="学習した ĝ: ε_eff 0.02–0.09",
        gap3="SVD ギャップ（3個）", epseff="学習した ĝ の ε_eff",
        cubic="cubic\n（真）", e003="ε = 0.03\n（偽）", e01="ε = 0.1\n（偽）",
        res_x="候補とスケーリングの距離（sin 角度）", R_y="R = E_候補 / E_基準",
        accept=r"$R \leq 1.1$ なら採用", tru="cubic: スケーリングは真", fal="ε データ: スケーリングは偽",
        before="固定した候補", after="学習可能な係数",
        c_true="cubic（真）", c_false="ε = 0.1（偽）",
    ),
}


def style(lang):
    plt.rcParams.update({"font.family": T[lang]["font"], "mathtext.fontset": "cm", "font.size": 13,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#55596A", "axes.labelcolor": "#1F2330",
                         "xtick.color": "#333333", "ytick.color": "#333333"})


def save(fig, name, lang):
    fig.savefig(OUT / f"{name}_{lang}.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def collinear(lang):
    t = T[lang]
    u = np.linspace(-1, 1, 400)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.axvspan(-0.75, 0.75, color=TEAL, alpha=0.12, lw=0)
    ax.text(0, 0.88, t["visited"], ha="center", color=TEAL, fontsize=12)
    ax.plot(u, -u**3, color=INK, lw=2.6, label=t["true_g"])
    ax.plot(u, -1.2*u**3 + 0.8*u**5, color=CORAL, lw=2.2, ls="--", label=t["other"])
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.set_xlabel("u"); ax.set_ylabel("g(u)"); ax.set_ylim(-1.05, 1.05)
    ax.legend(frameon=False, loc="lower left")
    save(fig, "collinear", lang)


def eps_gap(lang):
    t = T[lang]
    eps = np.array([0.003, 0.01, 0.03, 0.1, 0.3]); gap = np.array([2.0, 1.5, 1.0, 0.6, 0.4])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.axvspan(0.02, 0.09, color=CORAL, alpha=0.14, lw=0)
    ax.text(0.042, 2.25, t["band"], ha="center", color=CORAL, fontsize=11.5)
    ax.plot(eps, gap, "o-", color=INK, lw=2.4, ms=7)
    ax.set_xscale("log"); ax.set_xlabel(t["eps_x"]); ax.set_ylabel(t["gap_y"]); ax.set_ylim(0, 2.5)
    ax.text(0.0032, 0.25, t["exact"], color=INK, fontsize=11.5)
    save(fig, "eps_gap", lang)


def eps_control(lang):
    t = T[lang]
    cats = [t["cubic"], t["e003"], t["e01"]]
    gap = {"poly": [(0.27, 0.43), (0.25, 0.46), (0.38, 0.44)], "MLP": [(0.22, 0.33), (0.20, 0.36), (0.18, 0.40)]}
    ee = {"poly": [(0.024, 0.036), (0.029, 0.038), (0.087, 0.095)], "MLP": [(0.030, 0.041), (0.032, 0.036), (0.082, 0.094)]}
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ax, data, title in ((axs[0], gap, t["gap3"]), (axs[1], ee, t["epseff"])):
        for j, (arm, col) in enumerate((("poly", INK), ("MLP", TEAL))):
            for i, (lo, hi) in enumerate(data[arm]):
                x = i + (j - 0.5) * 0.28
                ax.plot([x, x], [lo, hi], color=col, lw=9, solid_capstyle="butt", label=arm if i == 0 else None)
        ax.set_xticks(range(3)); ax.set_xticklabels(cats); ax.set_title(title, fontsize=13.5, color="#222222")
        ax.set_xlim(-0.6, 2.6)
    axs[0].set_ylim(0, 0.6); axs[1].set_ylim(0, 0.11)
    axs[1].axhline(0.03, color=GREY, ls=":", lw=1.2); axs[1].axhline(0.1, color=GREY, ls=":", lw=1.2)
    axs[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "eps_control", lang)


def res_R(lang):
    t = T[lang]
    true_pts = [(0.08, 19.4), (0.04, 7.0), (0.05, 4.3)]
    false_pts = [(0.11, 25.3), (0.04, 3.6), (0.17, 21.3), (0.23, 77.3), (0.12, 12.7), (0.25, 44.4)]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.axhspan(0.01, 1.1, color=TEAL, alpha=0.10, lw=0)
    ax.axhline(1.1, color=TEAL, lw=1.4, ls="--")
    ax.text(0.262, 0.75, t["accept"], color=TEAL, ha="right", fontsize=11.5)
    ax.scatter(*zip(*true_pts), s=90, color=TEAL, edgecolor=INK, zorder=3, label=t["tru"])
    ax.scatter(*zip(*false_pts), s=90, color=CORAL, marker="s", edgecolor=INK, zorder=3, label=t["fal"])
    ax.set_yscale("log"); ax.set_ylim(0.3, 200); ax.set_xlim(0, 0.27)
    ax.set_xlabel(t["res_x"]); ax.set_ylabel(t["R_y"])
    ax.legend(frameon=False, loc="upper left")
    save(fig, "res_R", lang)


def before_after(lang):
    t = T[lang]
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    ax.axhspan(0.01, 1.1, color=TEAL, alpha=0.10, lw=0)
    ax.axhline(1.1, color=TEAL, lw=1.4, ls="--")
    for (a, b), col, lab, mk, ly in (((19.4, 0.042), TEAL, t["c_true"], "o", 32), ((12.7, 2325), CORAL, t["c_false"], "s", 7.5)):
        ax.plot([0, 1], [a, b], color=col, lw=2.6, marker=mk, ms=10, mec=INK)
        ax.text(1.06, b, f"{lab}\nR = {b:g}", va="center", color=col, fontsize=12)
        ax.text(-0.06, ly, f"R = {a:g}", va="center", ha="right", color=col, fontsize=12)
    ax.set_yscale("log"); ax.set_ylim(0.02, 6000); ax.set_xlim(-0.35, 1.7)
    ax.set_xticks([0, 1]); ax.set_xticklabels([t["before"], t["after"]])
    ax.set_ylabel(t["R_y"])
    ax.text(1.66, 1.1, t["accept"], color=TEAL, ha="right", va="bottom", fontsize=11)
    save(fig, "before_after", lang)


for lang in ("en", "jp"):
    style(lang)
    for f in (collinear, eps_gap, eps_control, res_R, before_after):
        f(lang)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
