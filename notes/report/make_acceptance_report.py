"""Report: the acceptance test of the symmetry loop (27 - 29 Nov 2026) -> notes/report/acceptance_report.pdf

    python notes/report/fig_noise_floor.py                 (figure, needs matplotlib)
    <python with reportlab> notes/report/make_acceptance_report.py
"""
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image,
                                KeepTogether, CondPageBreak)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FONTS = next((ROOT / ".venv" / "lib").glob("python*/site-packages/matplotlib/mpl-data/fonts/ttf"))
pdfmetrics.registerFont(TTFont("DV", str(FONTS / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DVB", str(FONTS / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DVI", str(FONTS / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DVM", str(FONTS / "DejaVuSansMono.ttf")))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVB")

INK, MUTED = colors.HexColor("#222222"), colors.HexColor("#555555")
BLUE, GREEN, AMBER, RED = (colors.HexColor(c) for c in ("#2F5F98", "#3B6D11", "#8A5A00", "#A32D2D"))
S = {
    "title": ParagraphStyle("title", fontName="DVB", fontSize=20, leading=25, textColor=INK, spaceAfter=6),
    "sub": ParagraphStyle("sub", fontName="DV", fontSize=11, leading=15, textColor=MUTED, spaceAfter=14),
    "h1": ParagraphStyle("h1", fontName="DVB", fontSize=15, leading=19, textColor=BLUE, spaceBefore=10, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="DVB", fontSize=11.5, leading=15, textColor=INK, spaceBefore=8, spaceAfter=3),
    "body": ParagraphStyle("body", fontName="DV", fontSize=9.6, leading=13.6, textColor=INK, spaceAfter=4),
    "small": ParagraphStyle("small", fontName="DV", fontSize=8.4, leading=11.5, textColor=MUTED, spaceAfter=3),
    "eq": ParagraphStyle("eq", fontName="DV", fontSize=10.5, leading=15, alignment=TA_CENTER, spaceBefore=3,
                         spaceAfter=5, textColor=INK),
    "cell": ParagraphStyle("cell", fontName="DV", fontSize=8.3, leading=10.8, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="DVB", fontSize=8.3, leading=10.8, textColor=INK),
    "box": ParagraphStyle("box", fontName="DV", fontSize=9.0, leading=12.6, textColor=INK),
}
story = []
P = lambda t, st="body": story.append(Paragraph(t, S[st]))
H1 = lambda t: (story.append(CondPageBreak(55 * mm)), story.append(Paragraph(t, S["h1"])))
H2 = lambda t: story.append(Paragraph(t, S["h2"]))
EQ = lambda t: story.append(Paragraph(t.replace("  ", "&nbsp;&nbsp;"), S["eq"]))
SP = lambda h=4: story.append(Spacer(1, h))


def box(title, text, col=BLUE, bg="#EEF3FA"):
    t = Table([[Paragraph(f"<b>{title}</b><br/>{text}", S["box"])]], colWidths=[170 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                           ("LINEBEFORE", (0, 0), (0, -1), 2.5, col),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(t); SP(6)


ORIGIN = lambda t: box("Where this comes from / why this choice", t, AMBER, "#FBF4E6")
TERM = lambda name, t: box(f"New term: {name}", t, BLUE, "#EEF3FA")
CONC = lambda t: box("Conclusion", t, GREEN, "#EFF6E8")
PLAN = lambda t: box("Next step (planned, not done yet)", t, colors.HexColor("#6B5BB8"), "#F1EFFB")
NEXT = lambda t: box("What we did about it", t, colors.HexColor("#6B5BB8"), "#F1EFFB")
WARN = lambda t: box("Caveat / honest note", t, RED, "#FBEFEF")


def table(rows, widths, head=True):
    data = [[Paragraph(str(c), S["cellb" if (head and i == 0) else "cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if head:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8ECF2")))
    t.setStyle(TableStyle(st))
    story.append(t); SP(7)


def step(question, hypothesis, experiment):
    table([["Question", question], ["Hypothesis / prediction", hypothesis], ["Experiment", experiment]],
          [38, 132], head=False)




# =============================================================================================================
P("Making the acceptance test trustworthy: the drift limit, a paired test and the limits of the held-out window",
  "title")
P("Thesis: “Symmetry-informed PINNs when the symmetries are not known in advance”. Period: 27 – 29 November 2026. "
  "Follows the two-week report (section numbers there are quoted as “2W §n”). What the full evaluation of the loop "
  "showed, which problems it revealed, how we found their cause, and which acceptance rule we propose now.", "sub")

H2("How to read this document")
P("Section 1 recalls every equation used later. Section 2 lists the runs. Sections 3 – 8 are the findings, each "
  "with the same structure: <b>question</b>, <b>hypothesis</b>, <b>experiment</b>, <b>results</b>, "
  "<b>interpretation</b>. Section 9 is the proposed rule, section 10 the open questions. Coloured boxes: origins of "
  "equations (amber), new terms (blue), conclusions (green), planned next steps (purple), caveats and our own mistakes (red).")

H2("The findings in one paragraph")
P("In 360 loop chains (Burgers with source, N = 1000 and 200 points, noise 0/1/3 %, two model arms) the loop "
  "<b>never</b> accepted the 10 % symmetry break (ε = 0.1). Every true symmetry it missed was rejected by our own "
  "10° <b>drift limit</b>; real runs without it found <b>all</b> true symmetries at N = 1000 (36/36). At 3 % noise, "
  "however, the test R = E<sub>v</sub>/E<sub>B</sub> ≤ 1.1 became too lenient: it accepted the 3 % break and, in one "
  "draw, a pair of vectors that deleted the source term. The reason is a <b>noise floor</b>: when the noise variance "
  "dominates both held-out errors, every ratio is close to 1. A <b>paired test</b> on the same held-out points removes "
  "the floor; offline it catches <b>every</b> false acceptance at N = 1000 and loses 1 of 307 true candidates. At "
  "N = 200 and 3 % noise nothing can be caught: the ≈ 52 late-time held-out points do not contain the information. "
  "Sparsification is never better than cleaning and is dropped.")

# =============================================================================================================
H1("1. Equations used in this report")
H2("1.1 Equation, model and data")
EQ("u<sub>t</sub> + u u<sub>x</sub> = ν u<sub>xx</sub> + g(u),    x ∈ [0, 2π) periodic,  t ∈ [0, 2],  ν = 0.1")
table([["data set", "g(u)", "true symmetries (besides ∂<sub>x</sub>, ∂<sub>t</sub>)", "expected accepted"],
       ["g0", "0", "scaling, Galilean, projective", "3"],
       ["cubic", "−u³", "scaling", "1"],
       ["ε 0.1 (cubic_e01)", "−u³ + 0.1 u", "none (scaling broken by ≈ 10 %)", "0"],
       ["ε 0.03 (cubic_e003)", "−u³ + 0.03 u", "none (scaling broken by ≈ 3 %)", "0 (hard)"]], [36, 30, 64, 40])
P("Per data set: 3 initial conditions (draws k = 0, 1, 2), N random points each, Gaussian noise σ = 0/1/3 % of "
  "std(u). The PINN learns u<sub>net</sub>(x, t), ĝ (poly arm: c<sub>1</sub>u + … + c<sub>5</sub>u⁵; MLP arm: a small "
  "network) and ν̂ with")
EQ("L = L<sub>data</sub> + λ L<sub>PDE</sub> + μ Σ<sub>v</sub> L<sub>sym</sub>(v),    λ = μ = 1")

H2("1.2 Held-out split and the ratio R (the test used so far)")
EQ("held out:  t<sub>i</sub> > 1.5        E = (1/n) Σ<sub>i</sub> (u<sub>net</sub>(x<sub>i</sub>, t<sub>i</sub>) − u<sub>obs,i</sub>)²        R = E<sub>v</sub> / E<sub>B</sub>")
P("B is the baseline (no symmetry loss; the better of 2 seeds), v the model trained with one candidate. "
  "About 26 % of each draw is held out: n ≈ 260 at N = 1000, ≈ 52 at N = 200, ≈ 13 at N = 50. "
  "R<sub>clean</sub> is the same ratio against the noise-free values (analysis only, never used to decide).")
ORIGIN("Held-out testing is the standard check of a fitted model (train on part of the data, judge on the rest). The "
       "time window was chosen in the δ pilot (2W §9) so that the test is extrapolation in time, where a wrong "
       "equation shows; δ = 0.1 was set there from noise-free and 1 % data.")

H2("1.3 Symmetry loss, learnable candidate, drift and duplicates")
EQ("L<sub>sym</sub>(v) = mean over collocation points of (A<sub>n</sub> v)²")
P("A<sub>n</sub> is the substituted symmetry condition (Olver Thm 2.31) evaluated on the network's derivatives, "
  "columns scaled by fixed baseline RMS values (2W §1.6, §10). With learnable coefficients the non-zero entries of the "
  "cleaned candidate v<sub>0</sub> are trained with the model and v is renormalised at every step (2W §12).")
EQ("drift = arccos |v<sub>0</sub> · v|        duplicate distance = ‖v − K Kᵀ v‖,   K = orthonormal basis of span{∂<sub>x</sub>, ∂<sub>t</sub>, accepted}")
P("<b>Logged acceptance rule</b> (all runs before this report): R ≤ 1.1 <b>and</b> drift ≤ 10° <b>and</b> duplicate "
  "distance ≥ 0.05; after each pass, all accepted are trained together and the combined model must also satisfy "
  "E<sub>M</sub>/E<sub>B</sub> ≤ 1.1.")
WARN("The 10° drift limit was <b>our own choice</b> (2W §12: good corrections moved 0 – 9.4°, replacements 12 – 90°). "
     "It was never derived and 9.4 vs 12.5° was a close call. This report tests it.")

H2("1.4 Scores (computed with the truth, for evaluation only)")
EQ("res(w) = ‖w − K Kᵀ w‖ / ‖w‖     (sin of the angle between a true generator w and the accepted span)")
EQ("err<sub>g</sub> = RMS(ĝ − g) / RMS(u³) at the data's u values        ν err = |ν̂ − ν| / ν")
P("A true symmetry counts as <b>found</b> if res < 0.1. On the ε data a <b>false acceptance</b> is scaling inside the "
  "accepted span (res < 0.1). A candidate is labelled <b>TRUE</b> if its trained vector lies in span{∂<sub>x</sub>, "
  "∂<sub>t</sub>, true generators} (distance < 0.1), otherwise <b>false</b>.")

# =============================================================================================================
H1("2. The runs")
table([["run", "machine", "what", "chains"],
       ["run_full.sh tiers 1 – 2", "ubuntu, 6 cores", "poly / MLP, N 1000, noise 0 and 1 %, clean and sparse, drift 10°", "96"],
       ["tier 3", "ubuntu", "both arms, N 1000, noise 3 %", "48"],
       ["tier 4", "ubuntu", "both arms, N 200, noise 0/1/3 %", "144"],
       ["tier 5", "ubuntu", "N 50 — still running", "(144)"],
       ["run_nodrift.sh", "desktop, 14 cores", "clean only, N 1000, noise 0/1/3 %, drift limit OFF (--max-drift 180)", "72"],
       ["reeval_drift.py", "offline", "pass 1 re-decided without the drift limit (lower bounds)", "–"],
       ["reeval_paired.py", "offline", "paired test on saved models (section 6)", "–"]], [38, 30, 80, 22])
P("Every chain = one data set × noise × N × draw × arm × preparation. All four data sets run at every setting, so "
  "every cell has its own false-positive control. No crashes in any tier.")
WARN("The desktop retrained its own baselines (data regenerated with the same seeds, different CPU). Its errors "
     "differ slightly from ubuntu (e.g. err<sub>g</sub> baseline 0.0195 vs 0.0228); we therefore compare "
     "<b>counts</b> of found / false symmetries between machines, not exact errors.")

# =============================================================================================================
H1("3. Finding 1 — with the logged rule the loop is safe, but misses true symmetries")
step("Does the loop find the true symmetries and reject the false ones across noise, data size and both arms?",
     "Noise-free and 1 %: yes (tier 1 already). 3 % noise and N = 200: harder, because the network's derivatives "
     "(and so the candidates) are worse.",
     "Tiers 1 – 4, clean + learnable, final model after 2 passes (experiments.loop_eval).")
table([["N", "arm", "cubic: scaling found", "g0: all 3 found", "ε 0.1: false acc.", "ε 0.03: false acc."],
       ["1000", "poly", "8/9", "7/9", "0/9", "2/9 (all at 3 %)"],
       ["1000", "MLP", "6/9", "9/9", "0/9", "1/9 (3 %)"],
       ["200", "poly", "7/9", "6/9", "0/9", "1/9 (3 %) + 1 spurious vector"],
       ["200", "MLP", "3/9", "9/9", "0/9", "2/9 (3 %)"]], [16, 16, 34, 30, 30, 44])
table([["setting", "err<sub>g</sub> baseline → final", "ν err % baseline → final"],
       ["g0, poly, N 1000, noise 0", "0.0214 → 0.0000", "0.148 → 0.007"],
       ["g0, poly, N 200, noise 3", "0.1453 → 0.0001", "0.493 → 0.543"],
       ["cubic, poly, N 1000, noise 0", "0.0228 → 0.0024", "0.023 → 0.028"],
       ["cubic, poly, N 1000, noise 3", "0.0678 → 0.0223", "0.395 → 0.703"],
       ["cubic, poly, N 200, noise 1", "0.1012 → 0.0334", "0.835 → 1.029"]], [62, 54, 54])
CONC("The 10 % break is <b>never</b> accepted (0/72 chains, both preparations). When symmetries are accepted, ĝ "
     "improves by 3 – 10× for cubic and to ≈ 0 for g0, even at N = 200 and 3 % noise. But true symmetries are "
     "missed (worst: MLP cubic at N = 200, 3/9), ε 0.03 is accepted at 3 % noise, and ν̂ often gets slightly worse.")
P("<b>Pass 2 matters.</b> For poly g0 at N = 200, noise 0, all three symmetries were found in 1/3 draws after pass 1 "
  "but 3/3 at the end: the SVD of the improved model proposes what the baseline's SVD missed. This supports the loop "
  "design itself (2W §11).")

# =============================================================================================================
H1("4. Finding 2 — every miss comes from the drift limit")
step("Why are true symmetries missed?",
     "Either R > 1.1 (the symmetry hurts the fit) or the drift limit (the trained vector moved > 10°).",
     "(a) Offline: re-decide pass 1 of every logged chain without the drift limit (reeval_drift.py; no training). "
     "(b) Real runs with the limit switched off on the desktop (run_nodrift.sh, N = 1000).")
P("<b>(a) Offline.</b> In every tier, every clean miss is a drift rejection: e.g. MLP cubic N 200 noise 0: 0/3 → 2/3, "
  "noise 1: 1/3 → 3/3; poly g0 N 200 noise 3: 0/3 → 3/3. Without the limit, pass 1 sometimes would have continued "
  "with candidates that were never trained, so these numbers are lower bounds, and they say nothing about what those "
  "untrained candidates would have done.")
P("<b>(b) Real runs, N = 1000, clean + learnable.</b>")
table([["", "drift ≤ 10° (logged)", "no drift limit (real runs)"],
       ["cubic: scaling found", "14/18", "<b>18/18</b>"],
       ["g0: all 3 found", "16/18", "<b>18/18</b>"],
       ["ε 0.1: false acceptance", "0/18", "0/18"],
       ["ε 0.03: false acceptance", "3/18 (all at 3 %)", "4/18 (all at 3 %)"]], [60, 55, 55])
CONC("Without the drift limit every true symmetry is found at N = 1000 in both arms and at every noise level. The "
     "price is one more ε 0.03 acceptance at 3 % noise. A true candidate needs to move further than 10° when it "
     "starts far from the truth (high noise, small N), so the limit hurts exactly where the symmetry helps most.")

H1("5. Finding 3 — clean beats sparse")
table([["", "clean", "sparse (LieNLSD-style rotation, then clean)"],
       ["cubic found, N 1000", "14/18", "6/18"], ["cubic found, N 200", "10/18", "4/18"],
       ["g0 all found, N 1000", "16/18", "16/18"], ["g0 all found, N 200", "15/18", "15/18"]], [60, 40, 70])
CONC("Sparsification is never better and clearly worse for cubic: the rotation often puts a mixed vector first and "
     "scaling can then only be reached by a large drift (2W §12). It is dropped from the method and reported as "
     "“tested, no gain here”.")

# =============================================================================================================
H1("6. Finding 4 — at high noise R ≤ 1.1 is too lenient")
H2("6.1 The problem we encountered")
P("Chain ε 0.03, N = 200, noise 3 %, draw k0, poly (the sparse chain did the same):")
table([["step", "accepted", "ĝ coefficients c<sub>1</sub> … c<sub>5</sub>", "R", "ν err"],
       ["baseline", "–", "0.03, 0.01, <b>−0.94</b>, −0.21, 0.46", "–", "1.2 %"],
       ["pass 1", "scaling", "0, 0, <b>−0.72</b>, 0, 0", "1.067", ""],
       ["pass 2", "Galilean/projective mixture", "0, 0, <b>−0.006</b>, 0, 0", "1.100", "<b>6.9 %</b>"]],
      [22, 44, 58, 18, 28])
P("Scaling together with a Galilean-type vector is only possible if g = 0: the loop <b>deleted the source term</b> "
  "and ν̂ absorbed what g used to explain. The evaluation column “false acceptance” only checks scaling, so it "
  "counted this draw as 1 instead of 2 wrong vectors.")
H2("6.2 How we found the reason")
P("R = 1.094 passed, but the same ratio against the noise-free values was R<sub>clean</sub> = 3.0: the model was "
  "really 3× worse, the test just could not see it. Write the held-out error as noise plus model error. With "
  "u<sub>obs,i</sub> = u<sub>i</sub> + ε<sub>i</sub> and m<sub>i</sub> = u<sub>net</sub>(x<sub>i</sub>, t<sub>i</sub>):")
EQ("E = (1/n) Σ (m<sub>i</sub> − u<sub>i</sub> − ε<sub>i</sub>)²  ≈  σ² + a,       a = (1/n) Σ (m<sub>i</sub> − u<sub>i</sub>)²   (model error)")
EQ("R = (σ² + a<sub>v</sub>) / (σ² + a<sub>B</sub>),        R<sub>clean</sub> = a<sub>v</sub> / a<sub>B</sub>")
P("(The cross term −(2/n) Σ ε<sub>i</sub>(m<sub>i</sub> − u<sub>i</sub>) has mean zero and is dropped here.) When "
  "σ² ≫ a, R → 1 for every model. Solving 1.094 = (s + 3)/(s + 1) gives s = σ²/a<sub>B</sub> ≈ 20: the noise "
  "variance was 20 times the baseline's model error, so a 3× worse model moved R by only 9 %.")
story.append(KeepTogether([Image(str(HERE / "fig_noise_floor.png"), width=165 * mm, height=165 * mm * 792 / 1584),
                           Paragraph("Figure 1. R as a function of the noise-to-model-error ratio for models that are "
                                     "really 1.5×, 3× and 10× worse than the baseline. Right of σ²/a<sub>B</sub> ≈ 20 "
                                     "even a 3× worse model passes R ≤ 1.1.", S["small"])]))
SP(6)
P("A second reason is the <b>position</b> of the held-out window: by t > 1.5 the solution has decayed "
  "(|u| < 0.75), so u³ is small and the source term hardly changes u there. A model without g differs little from "
  "the right one exactly where it is judged.")
H2("6.3 Options we considered and rejected")
table([["option", "why not"],
       ["denoise the data before the pipeline", "Standard for methods that differentiate the data on a grid (SINDy, "
        "PDE-FIND: smoothing, weak forms). We never differentiate the data: the PINN is the smoother. A second "
        "smoother biases ν (flattened peaks look like diffusion), mixes held-out and training points, and adds no "
        "information: if the data cannot separate two models, smoothing cannot either."],
       ["R′ = (E<sub>v</sub> − σ̂²)/(E<sub>B</sub> − σ̂²)", "Needs the noise level, which is usually unknown and "
        "worst estimated exactly at small N and high noise; unstable when E<sub>B</sub> ≈ σ̂² (denominator → 0)."],
       ["E<sub>v</sub> − E<sub>B</sub> with a fixed margin", "Needs a threshold in units of u²; loses the noise-free "
        "case, where R works very well: a false scaling had R ≈ 2325, yet its absolute difference is tiny because all noise-free errors are tiny."]],
      [52, 118])

# =============================================================================================================
H1("7. Finding 5 — a paired test removes the noise floor")
H2("7.1 The equations")
TERM("paired difference d<sub>i</sub>",
     "Both models are compared with the <b>same</b> noisy value at the <b>same</b> held-out point:"
     "<br/>&nbsp;&nbsp;&nbsp;d<sub>i</sub> = (m<sub>v,i</sub> − u<sub>obs,i</sub>)² − (m<sub>B,i</sub> − u<sub>obs,i</sub>)²"
     "<br/>= (m<sub>v,i</sub> − u<sub>i</sub>)² − (m<sub>B,i</sub> − u<sub>i</sub>)² − 2 ε<sub>i</sub> (m<sub>v,i</sub> − m<sub>B,i</sub>)."
     "<br/>The noise variance σ² has cancelled: the mean of d is the true difference in model error "
     "(a<sub>v</sub> − a<sub>B</sub>) plus a term with mean zero. What remains of the noise only enters through how "
     "much the two models differ.")
TERM("one-sided paired t-test",
     "t = d̄ / (s / √n),   d̄ = mean of the d<sub>i</sub>,   s = their standard deviation,   n = number of held-out "
     "points.  s/√n is the standard error of d̄, so t counts how many standard errors d̄ lies above 0.  If the "
     "candidate were truly no worse, t follows Student's t distribution with n − 1 degrees of freedom; "
     "p = P(T > t). <b>Reject</b> the candidate if p < α = 0.05 (for large n: t > 1.65). One-sided because only "
     "“worse” matters.")
TERM("block bootstrap (check of the independence assumption)",
     "The t-test treats the d<sub>i</sub> as independent; errors of neighbouring points of a smooth fit are "
     "correlated. The held-out points are cut into 8 strips in x; 4000 times, 8 strips are drawn with replacement "
     "and d̄ recomputed; p = fraction of these means ≤ 0.")
ORIGIN("Paired tests compare two treatments on the same units (here: two models on the same points); the "
       "t-test (Student, 1908) and the bootstrap (Efron, 1979; block version for correlated data, Künsch, 1989) "
       "are textbook statistics. α = 0.05 is the conventional level, fixed before looking at any result (unlike "
       "δ and the drift limit, which we chose ourselves). Meaning: a candidate that is really equally good is still "
       "rejected by chance about 5 % of the time.")
H2("7.2 The experiment")
P("experiments/reeval_paired.py, offline, no training: for every candidate with R ≤ 1.1 in every finished chain, load "
  "the saved baseline and candidate models, evaluate both on the held-out points of their draw, compute the d<sub>i</sub> "
  "and both tests. Check: the recomputed held-out errors match the logged ones (difference < 10⁻⁹ %), so the right "
  "models and points are used. Candidates are labelled TRUE / false with the truth (section 1.4).")
H2("7.3 Results")
table([["chains", "true candidates lost (t / boot)", "false candidates caught (t / boot)", "false acceptances in the run caught (t)"],
       ["N 1000, drift 10° (ubuntu)", "0/205 / 0/205", "<b>12/12</b> / 10/12", "<b>5/5</b>"],
       ["N 1000, no drift limit (desktop)", "1/102 / 1/102", "<b>8/8</b> / 6/8", "<b>4/4</b>"],
       ["N 200, drift 10° (ubuntu)", "8/199 / 5/199", "0/15 / 0/15", "0/8"]], [50, 40, 42, 38])
P("All false candidates are at 3 % noise. At N = 1000 the caught acceptances have t = 1.96 – 3.09. At N = 200 the "
  "false acceptances have t between −0.42 and 1.10; three of them even have R < 1 (0.979 – 0.997); the ĝ ≈ 0 chain of "
  "section 6 has t = 1.07 and 1.10.")
H2("7.4 Interpretation")
CONC("<b>N = 1000:</b> the paired test catches every false acceptance and costs at most one true candidate. So the "
     "ε 0.03 acceptances at 3 % noise were <b>not</b> a detection limit, as we first wrote: the data did separate "
     "them, R alone was not sharp enough. True candidates are clearly <i>better</i> than the baseline (strongly "
     "negative t), which is why almost none is lost.")
CONC("<b>N = 200, 3 % noise:</b> nothing is caught, and some false models even fit the held-out data better than the "
     "baseline. With ≈ 52 late-time points the information is not in the held-out data, so <b>no test on these points</b> "
     "can help. This is the real detection limit of the current split. The 8 lost true candidates (4 %) are what "
     "α = 0.05 predicts for candidates that are about as good as the baseline.")
WARN("Our mistakes along the way: (1) we called the ε 0.03 acceptances a detection limit before testing a sharper "
     "test; (2) we first proposed R′, which needs the unknown noise level; (3) we estimated ≈ 150 held-out points at "
     "N = 200 and t ≈ 2 for the failing chain; the correct numbers are ≈ 52 points and t ≈ 1.1, so the test does "
     "<b>not</b> catch it. All three were corrected by computing instead of estimating.")
WARN("The check is <b>post-hoc and per candidate</b>: rejecting a candidate in pass 1 changes what the loop does "
     "next. Final numbers need real runs with the new rule.")

# =============================================================================================================
H1("8. The held-out window: size and position")
P("t > 1.5 holds out 26 % of the points, inside the usual 20 – 30 % (70/30, 80/20 splits). The size is not the "
  "problem; the <b>position</b> is: late times carry the least information about g (section 6.2).")
table([["held-out choice", "size", "tests", "for", "against"],
       ["t > 1.5 (now)", "26 %", "extrapolation in time", "strict, simple", "u has decayed: weak signal for g"],
       ["random points", "≈ 25 %", "interpolation", "full signal", "too easy: a PINN fills gaps even with a wrong ĝ"],
       ["t > 1.0", "≈ 50 %", "extrapolation", "more signal", "halves the training data"],
       ["one whole experiment (initial condition)", "33 %", "a new initial condition", "most physical: a correct equation "
        "must predict an unseen solution; contains the large early amplitudes", "trains on 2 of 3 experiments; 3-fold costs 3×"]],
      [36, 14, 30, 46, 44])
PLAN("Make the split an option in the rewrite (data.py) and run a pilot on the hard cells (N 200 and 50, 3 % noise, "
     "cubic and ε 0.03): time window vs held-out experiment. Changing the split needs retraining everything, so it "
     "cannot be checked offline.")

# =============================================================================================================
H1("9. Proposed acceptance rule")
EQ("accept v  ⇔  R ≤ 1.1   and   p<sub>paired t</sub> ≥ 0.05   and   duplicate distance ≥ 0.05        (no drift limit)")
table([["part", "role", "evidence"],
       ["R ≤ 1.1", "sharp when noise is small (false scaling at noise 0: R ≈ 2325)", "δ pilot, all tiers"],
       ["paired t-test, α = 0.05", "removes the noise floor", "section 7: 12/12 and 8/8 false caught at N 1000, ≤ 1 true lost"],
       ["duplicate check", "nothing accepted twice", "2W §12"],
       ["no drift limit", "it only cost true symmetries; its useful effect is done by the paired test", "section 4: 36/36 found"],
       ["clean + learnable, no sparsification", "", "section 5"]], [46, 66, 58])
PLAN("Confirm with real runs: implement the rule in loop.py of the clean rewrite (acceptance rules as options), first "
     "reproduce the logged rule's numbers, then run the new rule on N = 1000 and 200.")

# =============================================================================================================
H1("10. Open questions")
H2("10.1 ν̂ gets worse while ĝ improves")
P("Seen mainly at 3 % noise and N = 200 (e.g. cubic MLP N 1000, 3 %: 0.39 → 0.99 %; poly N 200, 1 %: 0.84 → 1.03 %; "
  "the false ĝ ≈ 0 chain: 1.2 → 6.9 %). The values are small, but the direction is consistent.")
P("<b>Hypothesis.</b> All true symmetries hold for <b>every</b> ν: under x → λx, t → λ²t, u → u/λ the terms "
  "u<sub>t</sub>, u u<sub>x</sub>, ν u<sub>xx</sub> and u³ all scale by λ⁻³ whatever ν is; the Galilean and "
  "projective symmetries of g = 0 Burgers also hold for any ν > 0. So with exact derivatives L<sub>sym</sub> "
  "does not depend on ν̂ at all. Its gradient on ν̂ only appears because the network's derivatives are inexact, and "
  "then it moves ν̂ to compensate those errors: a bias that grows with noise and with fewer points. This would also "
  "explain why ν improves with noise-free data (there the better ĝ helps the data term fix ν).")
PLAN("Check without training: (1) compare the change in ν̂ with the difference between the two baseline seeds; "
     "(2) per draw, is the change always in the same direction?; (3) for each final model, the ν̂ that minimises "
     "L<sub>sym</sub> alone vs the ν̂ reached in training. If confirmed: stop the gradient of L<sub>sym</sub> on ν̂ "
     "(justified by the theory above).")
H2("10.2 Still to come")
P("• Tier 5 (N = 50, ≈ 13 held-out points per draw): loop_eval, reeval_drift, reeval_paired. Expected: very little "
  "power for any held-out test.<br/>"
  "• The evaluation should count <b>any</b> accepted vector outside span{∂<sub>x</sub>, ∂<sub>t</sub>, true generators} "
  "as spurious, not only scaling (section 6.1).<br/>"
  "• Held-out split pilot (section 8), real runs of the new rule (section 9), then the other PDEs and the comparison "
  "with existing methods in the clean rewrite (notes/workspace_layout.md).")


def footer(c, d):
    c.saveState(); c.setFont("DV", 7.5); c.setFillColor(MUTED)
    c.drawString(20 * mm, 10 * mm, "Symmetry-informed PINNs: acceptance test report, 27 – 29 Nov 2026")
    c.drawRightString(190 * mm, 10 * mm, f"{d.page}"); c.restoreState()


doc = SimpleDocTemplate(str(HERE / "acceptance_report.pdf"), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                        topMargin=16 * mm, bottomMargin=18 * mm, title="Acceptance test report",
                        author="symmetry-pinn")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", HERE / "acceptance_report.pdf")
