"""Symmetry loop with the PROPOSED acceptance rule (symmetry_loop_design.md 15.5), deck palette, EN + JP.
Differences to notes/figures/symmetry_loop_v2.png (as run in tiers 1-4): drift limit removed,
paired t-test on the held-out points and duplicate check added (both applied offline so far), clean only.

    .venv/bin/python notes/presentation/2026-11-30/make_loop_v3.py   -> fig/loop_v3_{en,jp}.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).parent / "fig"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Hiragino Sans", "mathtext.fontset": "cm"})

INK, TEAL, CORAL, AMBER, GREY, TX1, TX2, RED = ("#1F4E5F", "#2E8B8B", "#C06030", "#D9A441", "#9095A6",
                                                "#1F2330", "#55596A", "#B03030")
C = {  # (fill, edge) per region
    "input": ("#FBF5E6", AMBER),
    "base": ("#EEF3F5", INK),
    "svd": ("#E3F1F1", TEAL),
    "test": ("#EFF0F4", TX2),
    "comb": ("#FBEFE8", CORAL),
    "out": ("#EAF3EF", "#3C7A5A"),
    "param": ("#F6F6F8", GREY),
}

T = {
    "en": dict(
        input="Input", obs="observations", split="fixed split", train=r"train:  $t \leq 1.5$",
        hold=r"held out:  $t > 1.5$",
        base="1. Baseline", pinn="PINN, learned equation", bl="baseline  $B$", bl1="2 seeds, keep the better",
        bl2=r"held-out error  $E_B$",
        svd="2. Propose candidates", cond="symmetry condition", basis=r"30 basis fields $(\xi,\tau,\phi)$",
        cand=r"candidates  $v_1, v_2, \ldots$", cand1=r"drop $\partial_x,\partial_t$ and accepted",
        cand2="then clean (few entries)",
        test="3. Test each candidate alone", tr=r"train  $B$ + one candidate $v_j$",
        tr3="non-zero entries of $v_j$ trained too",
        ho="held-out test", ho2=r"paired:  $d_i = (\hat u_{v_j}-u_i)^2-(\hat u_B-u_i)^2$",
        rule="accept if all three hold", prop="proposed",
        r2=r"paired t-test:  $p \geq 0.05$", r3="not a duplicate",
        acc="accept", acc1="keep trained $v_j$", rej="reject", rej1="discard", yes="yes", no="no",
        rep1="repeat with the next candidate (dashed)", rep2="until 2 rejections or 5 candidates",
        end="end of pass", end1="anything new accepted?",
        comb="4. Combined training", ctr=r"train  $B$ + all accepted", cnew=r"new model $M$: $\hat u,\hat g,\hat\nu$",
        chk="check together", nxt="next pass:  SVD of the new $M$",
        par="Parameters (fixed)",
        pars=[r"$\delta = 0.1$,   $\mu = 1$,   $\alpha = 0.05$", "baseline seeds: 2", "max_rejections: 2",
              "max_candidates: 5", "max_passes: 2", "trainings from scratch, same split"],
        chg="changed since tiers 1–4:", chg1="+ paired test, duplicate check", chg2="−  drift limit (10°)",
        out="Output", eq="learned equation", eq1=r"$\hat g(u),\ \hat\nu$ of the last $M$",
        sym="found symmetries", sym1=r"accepted $\{v_i\}_{i=1}^{d}$", stop="no:  stop",
    ),
    "jp": dict(
        input="入力", obs="観測データ", split="固定した分割", train=r"学習:  $t \leq 1.5$",
        hold=r"検証:  $t > 1.5$",
        base="1. 基準モデル", pinn="PINN（方程式も学習）", bl="基準モデル  $B$", bl1="2 シード、良い方を採用",
        bl2=r"検証誤差  $E_B$",
        svd="2. 候補を提案", cond="対称性の条件", basis=r"基底ベクトル場 30 個 $(\xi,\tau,\phi)$",
        cand=r"候補  $v_1, v_2, \ldots$", cand1=r"$\partial_x,\partial_t$ と採用済みを除く",
        cand2="小さい成分を消す（clean）",
        test="3. 候補を 1 つずつテスト", tr=r"$B$ + 候補 $v_j$ 1 つで学習",
        tr3="$v_j$ の非零成分も学習",
        ho="検証データでテスト", ho2=r"対応あり:  $d_i = (\hat u_{v_j}-u_i)^2-(\hat u_B-u_i)^2$",
        rule="3 つすべて満たせば採用", prop="提案",
        r2=r"対応のある t 検定:  $p \geq 0.05$", r3="重複していない",
        acc="採用", acc1="学習後の $v_j$ を保持", rej="不採用", rej1="破棄", yes="はい", no="いいえ",
        rep1="次の候補で繰り返す（破線）", rep2="不採用 2 回 または 候補 5 個まで",
        end="パスの終わり", end1="新しく採用したものは？",
        comb="4. まとめて学習", ctr=r"$B$ + 採用済みすべてで学習", cnew=r"新しいモデル $M$: $\hat u,\hat g,\hat\nu$",
        chk="まとめて確認", nxt="次のパス:  新しい $M$ の SVD",
        par="パラメータ（固定）",
        pars=[r"$\delta = 0.1$,   $\mu = 1$,   $\alpha = 0.05$", "基準モデルのシード: 2", "max_rejections: 2",
              "max_candidates: 5", "max_passes: 2", "学習は毎回最初から、分割は同じ"],
        chg="tier 1–4 からの変更:", chg1="+ 対応のある検定、重複チェック", chg2="−  ドリフト制限（10°）",
        out="出力", eq="学習した方程式", eq1=r"最後の $M$ の $\hat g(u),\ \hat\nu$",
        sym="見つかった対称性", sym1=r"採用した $\{v_i\}_{i=1}^{d}$", stop="なし:  終了",
    ),
}


def draw(lang):
    t = T[lang]
    fig, ax = plt.subplots(figsize=(19, 9.6))
    ax.set_xlim(0, 37); ax.set_ylim(-0.7, 17.6); ax.axis("off")

    def region(x, y, w, h, kind, label):
        f, e = C[kind]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.45", fc=f, ec=e, lw=1.5, zorder=0))
        ax.text(x + 0.3, y + h - 0.3, label, ha="left", va="top", fontsize=13, fontweight="bold", color=e, zorder=1)

    def box(x, y, w, h, title, lines=(), size=11.5, ec=TX2, fc="white", tcol=TX1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18", fc=fc, ec=ec, lw=1.1, zorder=2))
        rows = [(title, True)] + [(s, False) for s in lines]
        n = len(rows)
        for i, (s, bold) in enumerate(rows):
            ax.text(x + w / 2, y + h / 2 + (n - 1) * 0.33 - i * 0.66, s, ha="center", va="center", fontsize=size,
                    fontweight="bold" if bold else "normal", color=tcol if bold else TX1, zorder=3)

    def path(pts, color=TX2, ls="-"):
        xs, ys = zip(*pts)
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color=color, lw=1.4, ls=ls, zorder=4)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=15, lw=1.4, color=color,
                                     ls=ls, zorder=4, shrinkA=0, shrinkB=1))

    def label(x, y, s, color=TX1, size=11, ha="left", weight="normal"):
        ax.text(x, y, s, fontsize=size, color=color, ha=ha, va="center", fontweight=weight, zorder=5)

    # top row: input -> baseline -> propose
    region(0.4, 9.6, 6.6, 7.6, "input", t["input"])
    box(0.9, 13.3, 5.6, 2.4, t["obs"], [r"$\mathcal{D}=\{(x_i,t_i,u_i)\}_{i=1}^{N}$"])
    box(0.9, 10.2, 5.6, 2.4, t["split"], [t["train"], t["hold"]])
    path([(3.7, 13.3), (3.7, 12.6)])

    region(8.0, 9.6, 7.6, 7.6, "base", t["base"])
    box(8.5, 13.0, 6.6, 2.8, t["pinn"],
        [r"$u_t + u\,u_x = \hat\nu\,u_{xx} + \hat g(u)$", r"$\mathcal{L}_{data} + \lambda\,\mathcal{L}_{PDE}$"])
    box(8.5, 10.1, 6.6, 2.4, t["bl"], [t["bl1"], t["bl2"]], size=11)
    path([(11.8, 13.0), (11.8, 12.5)])
    path([(7.0, 14.5), (8.5, 14.5)])

    region(16.6, 9.6, 8.2, 7.6, "svd", t["svd"])
    box(17.1, 13.1, 7.2, 2.6, t["cond"], [r"$A(\hat u^{(3)};\,\hat g,\hat g',\hat\nu)\; v = 0$", t["basis"]], size=11)
    box(17.1, 10.0, 7.2, 2.4, t["cand"], [t["cand1"], t["cand2"]], size=10.5)
    path([(20.7, 13.1), (20.7, 12.4)])
    label(20.9, 12.75, "SVD", size=10.5)
    path([(15.6, 14.5), (17.1, 14.5)])

    # right column: test every candidate alone
    region(25.8, 0.4, 10.8, 16.8, "test", t["test"])
    box(26.3, 13.0, 9.3, 2.7, t["tr"],
        [r"$\mathcal{L}_{data} + \lambda\mathcal{L}_{PDE} + \mu\,\mathcal{L}_{sym}(v_j)$",
         r"$\mathcal{L}_{sym}(v) = \mathrm{mean}\,(A_n v)^2$", t["tr3"]], size=10.5)
    box(26.3, 10.15, 9.3, 2.25, t["ho"], [r"$R_j = E_{v_j}\,/\,E_B$", t["ho2"]], size=10.5)
    path([(30.95, 13.0), (30.95, 12.4)])
    path([(24.3, 11.2), (25.3, 11.2), (25.3, 14.35), (26.3, 14.35)])

    # proposed acceptance rule
    rx, ry, rw, rh = 26.3, 6.0, 4.8, 3.4
    box(rx, ry, rw, rh, t["rule"], [r"$R_j \leq 1+\delta = 1.1$", t["r2"], t["r3"]], size=10.5,
        ec=CORAL, fc="#FDF4E8", tcol=CORAL)
    ax.text(rx + 0.1, ry + rh + 0.12, t["prop"], ha="left", va="bottom", fontsize=9, color="white",
            fontweight="bold", zorder=6, bbox=dict(boxstyle="round,pad=0.25", fc=CORAL, ec="none"))
    path([(rx + rw / 2, 10.15), (rx + rw / 2, ry + rh)])
    bx, bw = 32.5, 3.3
    box(bx, 8.2, bw, 1.4, t["acc"], [t["acc1"]], size=10.5, ec=TEAL, fc="#E3F1F1", tcol=TEAL)
    box(bx, 5.4, bw, 1.4, t["rej"], [t["rej1"]], size=10.5, ec=RED, fc="#FCEFEF", tcol=RED)
    jx, my = 31.8, ry + rh / 2
    path([(rx + rw, my), (jx, my), (jx, 8.9), (bx, 8.9)], color=TEAL)
    path([(jx, my), (jx, 6.1), (bx, 6.1)], color=RED)
    # next candidate loop (right edge)
    path([(bx + bw, 8.9), (36.25, 8.9), (36.25, 14.35), (35.6, 14.35)], color=TX2, ls="--")
    ax.plot([bx + bw, 36.25, 36.25], [6.1, 6.1, 8.9], color=TX2, lw=1.4, ls="--", zorder=4)
    label(26.5, 5.0, t["rep1"], color=TX2, size=10.5)
    label(26.5, 4.4, t["rep2"], color=TX2, size=10.5)

    box(26.3, 1.0, 9.3, 2.6, t["end"], [t["end1"]], size=11.5)
    path([(bx + bw / 2, 5.4), (bx + bw / 2, 3.6)])

    # bottom row: combined training, parameters, output
    region(16.6, 0.4, 8.2, 8.2, "comb", t["comb"])
    box(17.1, 1.0, 7.2, 3.1, t["ctr"], [r"$\mu\sum_{v\in\mathrm{acc.}}\mathcal{L}_{sym}(v)$", t["cnew"]], size=11)
    box(17.1, 4.9, 7.2, 1.9, t["chk"], [r"$E_M / E_B \leq 1+\delta$"], size=11)
    path([(26.3, 2.3), (24.3, 2.3)])
    label(25.3, 2.75, t["yes"], color=TEAL, size=10.5, ha="center")
    path([(20.7, 4.1), (20.7, 4.9)])
    path([(23.5, 6.8), (23.5, 10.0)], color=CORAL, ls="--")
    label(23.3, 9.1, t["nxt"], color=CORAL, size=10.5, ha="right")

    region(8.0, 0.4, 7.6, 8.2, "param", t["par"])
    for i, s in enumerate(t["pars"]):
        label(8.6, 7.0 - i * 0.68, s, size=11)
    label(8.6, 2.6, t["chg"], color=CORAL, size=11, weight="bold")
    label(8.6, 1.9, t["chg1"], color=CORAL, size=11)
    label(8.6, 1.2, t["chg2"], color=CORAL, size=11)

    region(0.4, 0.4, 6.6, 8.2, "out", t["out"])
    box(0.9, 4.2, 5.6, 2.9, t["eq"], [t["eq1"]], size=11)
    box(0.9, 1.0, 5.6, 2.6, t["sym"], [t["sym1"]], size=11)
    path([(30.95, 1.0), (30.95, -0.25), (3.7, -0.25), (3.7, 0.4)], color=C["out"][1])
    label(17.0, -0.5, t["stop"], color=C["out"][1], size=10.5)

    fig.savefig(OUT / f"loop_v3_{lang}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


for lang in ("en", "jp"):
    draw(lang)
print("wrote", sorted(p.name for p in OUT.glob("loop_v3_*.png")))
