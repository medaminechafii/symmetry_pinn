// Presentation 2026-11-30, PIPELINE-FIRST version (20 min): problem -> pipeline step by step with the reasons -> results.
// (white slides, Hiragino Sans, plain left titles with ①②, booktabs tables, teal callout boxes).
//   NODE_PATH=<dir with pptxgenjs> node notes/presentation/2026-11-30/make_deck_pipeline.js
//   -> progress_2026-11-30_pipeline_en.pptx, progress_2026-11-30_pipeline_jp.pptx  (same design as make_deck.js)
// Figures: run make_figures.py and make_loop_v3.py first. Numbers: notes/week6_learned_g_stage1.md, notes/symmetry_loop_design.md.
const path = require("path");
const pptxgen = require("pptxgenjs");
const DIR = __dirname;
const SKILL = process.env.PPTX_SKILL; // optional: directory of the pptx skill (for apply_theme.js)

// palette of weekly_report_1116.pptx
const TX1 = "1F2330", TX2 = "55596A", ACC1 = "1F4E5F", ACC2 = "2B6F7A", RULE = "DADDE6", BOXF = "E3F1F1", MUTE = "9095A6", TEAL = "2E8B8B";
const RED = "B03030", ORANGE = "C06030", WARNF = "FDF4E8";
const FONT = "Hiragino Sans", MATH = "Cambria Math";

function build(LANG) {
  const t = (en, jp) => { const v = LANG === "en" ? en : jp; return typeof v === "string" ? v.replace(/ν̂/g, "ν") : v; }; // Hiragino splits the combining hat (kept in Cambria Math runs)
  const fig = (n) => path.join(DIR, "fig", `${n}_${LANG}.png`);

  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in, as the weekly report
  pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
  pres.title = t("Progress report 2026-11-30", "進捗報告 2026-11-30");

  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: "FFFFFF" },
    objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.7, y: 0.4, w: 11.9, h: 0.8, fontFace: FONT, fontSize: 26, color: TX1, align: "left", valign: "middle", margin: 0 }, text: "" } }],
    slideNumber: { x: 12.3, y: 6.95, w: 0.6, h: 0.35, fontFace: FONT, fontSize: 11, color: MUTE, align: "right" },
  });
  pres.defineSlideMaster({ title: "TITLE", background: { color: "FFFFFF" }, objects: [] });

  const content = (title, notes) => {
    const s = pres.addSlide({ masterName: "CONTENT" });
    s.addText(title, { placeholder: "title" });
    if (notes) s.addNotes(notes);
    return s;
  };
  const txt = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, fontFace: FONT, fontSize: 14, color: TX1, valign: "top", margin: 0, paraSpaceAfter: 4 }, o));
  const head = (s, text, x, y, w) => txt(s, text, { x, y, w, h: 0.35, fontSize: 14, bold: true });
  const note = (s, text, o) => txt(s, text, Object.assign({ fontSize: 12, color: TX2 }, o));
  const math = (text, o = {}) => ({ text, options: Object.assign({ fontFace: MATH }, o) });
  const B = (text, o = {}) => ({ text, options: Object.assign({ bold: true }, o) });
  const P = (text, o = {}) => ({ text, options: o });
  const br = (r) => { r.options = Object.assign({}, r.options, { breakLine: true }); return r; };
  // teal callout box (weekly report slide 7) or orange warning box (slide 11)
  const box = (s, x, y, w, h, runs, kind = "teal", o = {}) => {
    s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: kind === "teal" ? BOXF : WARNF }, line: { color: kind === "teal" ? ACC2 : ORANGE, width: 0.75 } });
    txt(s, runs, Object.assign({ x: x + 0.15, y, w: w - 0.3, h, valign: "middle", fontSize: 14 }, o));
  };
  const takeaway = (s, text) => box(s, 0.7, 6.3, 11.9, 0.5, [B(text)], "teal", { fontSize: 14 });
  // booktabs table: dark rules above and below the header and at the end, light rules between rows, no fills
  const table = (s, rows, o) => {
    const dark = { type: "solid", pt: 1.25, color: TX1 }, light = { type: "solid", pt: 0.75, color: RULE }, none = { type: "none" };
    const cell = (c, border, extra) => {
      const base = typeof c === "string" ? { text: c, options: {} } : { text: c.text, options: Object.assign({}, c.options) };
      base.options = Object.assign({ border }, extra, base.options);
      return base;
    };
    const hdr = rows[0].map((c) => cell(c, [dark, none, dark, none], { bold: true }));
    const body = rows.slice(1).map((r, i) => r.map((c) => cell(c, [none, none, i === rows.length - 2 ? dark : light, none], {})));
    s.addTable([hdr, ...body], Object.assign({ fontFace: FONT, fontSize: 13, color: TX1, valign: "middle", margin: [2, 6, 2, 6] }, o));
  };
  const good = (x) => ({ text: x, options: { bold: true, color: ACC1 } });
  const bad = (x) => ({ text: x, options: { bold: true, color: RED } });
  // numbered list as on "今週行ったこと": big teal number, bold line, grey line below
  const numbered = (s, items, y0, dy, o = {}) => items.forEach(([h, sub], i) => {
    const y = y0 + i * dy;
    txt(s, String(i + 1), { x: 0.7, y, w: 0.6, h: 0.55, fontSize: o.numSize || 24, bold: true, color: ACC1, valign: "middle" });
    txt(s, sub ? [br(B(h, { fontSize: o.headSize || 16 })), P(sub, { fontSize: o.subSize || 13, color: TX2 })] : [B(h, { fontSize: o.headSize || 16 })],
      { x: 1.5, y, w: o.w || 11.1, h: dy - 0.05, valign: "middle" });
  });
  const chartText = { catAxisLabelFontFace: FONT, valAxisLabelFontFace: FONT, legendFontFace: FONT, titleFontFace: FONT, dataLabelFontFace: FONT,
    catAxisLabelColor: TX2, valAxisLabelColor: TX2, catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, legendFontSize: 11, titleFontSize: 12, titleColor: TX1,
    valGridLine: { color: "ECEEF2", size: 0.5 }, catGridLine: { style: "none" } };

  // pipeline strip: steps 0-4, the current one highlighted (motif of the step slides)
  const STEPS = [t("0  Split", "0  分割"), t("1  Baseline", "1  基準"), t("2  Propose", "2  提案"), t("3  Test", "3  検定"), t("4  Combine", "4  統合")];
  const strip = (s, k) => STEPS.forEach((lab, i) => {
    const x = 0.7 + i * 2.425, w = 2.15, y = 1.28, h = 0.36, on = i === k;
    s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: on ? BOXF : "FFFFFF" }, line: { color: on ? ACC2 : RULE, width: on ? 1 : 0.75 } });
    txt(s, lab, { x, y, w, h, fontSize: 12.5, bold: on, color: on ? ACC1 : MUTE, align: "center", valign: "middle" });
    if (i < 4) s.addShape(pres.shapes.LINE, { x: x + w + 0.05, y: y + h / 2, w: 0.175, h: 0, line: { color: on ? ACC2 : RULE, width: 1, endArrowType: "triangle" } });
  });
  const step = (k, en, jp, notes) => { const s = content(t(`Step ${k} · ${en}`, `ステップ ${k} · ${jp}`), notes); strip(s, k); return s; };
  const bullets = (s, items, o) => txt(s, items.map((it, i) => {
    const r = Array.isArray(it) ? it : typeof it === "string" ? [P(it)] : [it];
    return r.map((x, j) => ({ text: x.text, options: Object.assign({}, x.options, j === 0 ? { bullet: true } : {}, j === r.length - 1 && i < items.length - 1 ? { breakLine: true } : {}) }));
  }).flat(), Object.assign({ fontSize: 13.5, paraSpaceAfter: 6 }, o));

  // ---------------------------------------------------------------- 1 title
  {
    const s = pres.addSlide({ masterName: "TITLE" });
    txt(s, t("Progress report (11/16 – 11/30)", "進捗報告（11/16〜11/30）"), { x: 0.7, y: 2.6, w: 11.9, h: 1.0, fontSize: 36, valign: "middle" });
    txt(s, t("Finding the symmetries of a learned PDE: the pipeline, step by step", "学習した PDE の対称性を見つける: パイプラインを一歩ずつ"), { x: 0.7, y: 3.75, w: 11.9, h: 0.6, fontSize: 20, color: TX2, valign: "middle" });
    txt(s, t("Amine　30 November 2026", "Amine　2026年11月30日"), { x: 0.7, y: 6.1, w: 8.0, h: 0.4, fontSize: 14, color: MUTE });
    s.addNotes(t("Structure: the problem, then the whole pipeline on one slide, then each step with the reason for each choice, then the results.",
      "構成: 問題、パイプライン全体を1枚で、各ステップとその選択の理由、最後に結果。"));
  }

  // ---------------------------------------------------------------- 2 problem
  {
    const s = content(t("The problem: unknown equation, unknown symmetries", "問題: 方程式も対称性も未知"),
      t("Last time (11/16) g was given and only ν was learned; the symmetry was given by hand. Now g and ν are both unknown. Right: if we knew the true symmetry and used it as a loss, ĝ gets much better (g0 550×); weight decay is not the same thing. So the goal is to find the symmetries from the data alone. Test cases have a known answer, so we can score the result; the true g and symmetries are never used inside the pipeline.",
        "前回（11/16）は g が既知で ν だけ学習し、対称性も手で与えた。今回は g も ν も未知。右: 真の対称性を損失として使えば ĝ は大きく良くなる（g0 で 550 倍）。weight decay は別物。目標は対称性をデータだけから見つけること。テストケースは答えが分かっているので採点できる。真の g と対称性はパイプラインの中では使わない。"));
    box(s, 0.7, 1.4, 6.0, 0.95, [br(math("u_t + u u_x = ν u_xx + g(u)", { fontSize: 16 })), P(t("g(u) and ν unknown; we only have noisy observations of u", "g(u) と ν は未知。u のノイズ付き観測だけがある"), { fontSize: 13 })], "teal");
    head(s, t("Test cases with a known answer (used only for scoring)", "答えが分かっているテストケース（採点だけに使う）"), 0.7, 2.55, 6.0);
    table(s, [[t("data", "データ"), "g(u)", t("true symmetries", "真の対称性")],
      ["g0", math("0"), t("scaling, Galilean, projective", "スケーリング、ガリレイ、射影")],
      ["cubic", math("−u³"), t("scaling", "スケーリング")],
      ["ε 0.03", math("−u³ + 0.03u"), bad(t("none (scaling broken by ~15 %)", "なし（スケーリングを約 15 % 破る）"))],
      ["ε 0.1", math("−u³ + 0.1u"), bad(t("none (scaling broken by ~50 %)", "なし（スケーリングを約 50 % 破る）"))]],
      { x: 0.7, y: 2.95, w: 6.0, colW: [1.0, 1.8, 3.2], rowH: 0.4, fontSize: 12.5 });
    note(s, t("Data: N = 1000 / 200 points, noise 0 / 1 / 3 %, 3 initial conditions (k = 0–2) each.", "データ: N = 1000 / 200 点、ノイズ 0 / 1 / 3 %、それぞれ初期条件 3 つ（k = 0–2）。"), { x: 0.7, y: 5.1, w: 6.0, h: 0.6 });
    s.addChart(pres.charts.BAR, [
      { name: t("no symmetry", "対称性なし"), labels: ["cubic", "g0"], values: [0.217, 0.165] },
      { name: t("true symmetry as a loss", "真の対称性を損失に"), labels: ["cubic", "g0"], values: [0.156, 0.0003] },
      { name: "weight decay", labels: ["cubic", "g0"], values: [0.626, 0.060] },
    ], Object.assign({ x: 7.0, y: 1.35, w: 5.6, h: 4.8, barDir: "col", barGrouping: "clustered", chartColors: [MUTE, TEAL, ORANGE],
      showTitle: true, title: t("If we knew the symmetry: err_g, N = 200, 3 % (log)", "対称性が分かっていれば: err_g, N = 200, 3 %（対数）"), valAxisLogScaleBase: 10, valAxisMinVal: 0.0001, valAxisMaxVal: 1, valAxisCrossesAt: 0.0001, valAxisLabelFormatCode: "0.0###",
      showLegend: true, legendPos: "t", showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 9, dataLabelFormatCode: "0.0000", dataLabelColor: TX2 }, chartText));
    takeaway(s, t("A known symmetry helps a lot (g0: 550×) — the pipeline has to find it from the data alone",
      "既知の対称性は大きく効く（g0: 550 倍）— パイプラインはそれをデータだけから見つける"));
  }

  // ---------------------------------------------------------------- 3 overview
  {
    const s = content(t("The pipeline in one view", "パイプライン全体"),
      t("Walk through once: split, baseline, SVD proposes candidates, each candidate is cleaned, trained alone with the symmetry loss and tested on held-out data, accepted ones are trained together, then a second pass. The orange box is the proposed acceptance rule; the runs shown later used the earlier version (backup slide). The next slides take one step at a time.",
        "一度通して説明: 分割、基準モデル、SVD が候補を提案、各候補を整え、対称性損失で単独に学習し検証データで検定、採用したものをまとめて学習、2周目。オレンジの箱は提案する採用ルール。後で示す実験は前の版を使った（補足スライド）。次のスライドから1ステップずつ。"));
    s.addImage({ path: fig("loop_v3"), x: 1.4, y: 1.3, w: 10.5, h: 10.5 * 1518 / 2985 });
    note(s, t("Next slides: one step each — what it does and why we chose it this way.", "次のスライド: 1ステップずつ — 何をするか、なぜそう選んだか。"), { x: 0.7, y: 7.0, w: 10.0, h: 0.3 });
  }

  // ---------------------------------------------------------------- 4 step 0 split
  {
    const s = step(0, "Held-out split", "検証データの分割",
      t("Before anything: hold out all points with t > 1.5 (about 26 %). Why held-out at all: the training loss cannot decide — the network already fits the training data down to the noise, so a true symmetry cannot lower it (μ pilot). The SVD cannot decide either (step 2). Why a time window: a wrong symmetry makes a wrong equation, which can fit the window but drifts when predicting forward; at random points between training points the data pin u down regardless of ĝ. Cost: at small N few points remain (52 at N 200).",
        "最初に t > 1.5 の点を全て残す（約 26 %）。なぜ検証データか: 学習損失では決められない — ネットワークは学習データにノイズの大きさまで合うので、真の対称性でも下がらない（μ パイロット）。SVD でも決められない（ステップ 2）。なぜ時間の窓か: 間違った対称性は間違った方程式を作り、窓の中は合っても未来の予測でずれる。学習点の間のランダムな点では ĝ に関係なくデータが u を決めてしまう。代償: N が小さいと残る点が少ない（N 200 で 52 点）。"));
    s.addShape(pres.shapes.RECTANGLE, { x: 0.7, y: 2.0, w: 4.0, h: 0.45, fill: { color: BOXF }, line: { color: ACC2, width: 0.75 } });
    s.addShape(pres.shapes.RECTANGLE, { x: 4.7, y: 2.0, w: 1.6, h: 0.45, fill: { color: WARNF }, line: { color: ORANGE, width: 0.75 } });
    txt(s, t("train  t ≤ 1.5", "学習  t ≤ 1.5"), { x: 0.7, y: 2.0, w: 4.0, h: 0.45, fontSize: 13, color: ACC1, bold: true, align: "center", valign: "middle" });
    txt(s, t("held out", "検証用"), { x: 4.7, y: 2.0, w: 1.6, h: 0.45, fontSize: 13, color: ORANGE, bold: true, align: "center", valign: "middle" });
    txt(s, [math("t")], { x: 6.4, y: 2.05, w: 0.3, h: 0.4, fontSize: 15, color: TX2 });
    note(s, t("Fixed split, the same for every training on one data set; the PDE loss still covers all t.", "分割は固定で、同じデータの学習では全て同じ。PDE 損失は全ての t を使う。"), { x: 0.7, y: 2.55, w: 6.0, h: 0.6 });
    head(s, t("Why held-out data decide", "なぜ検証データで決めるか"), 0.7, 3.3, 6.0);
    bullets(s, [
      [B(t("Not the training loss: ", "学習損失ではない: ")), P(t("the network already fits the training data down to the noise — a true symmetry cannot lower it", "ネットワークは学習データにノイズまで合っている — 真の対称性でも下がらない"))],
      [B(t("Not the SVD: ", "SVD ではない: ")), P(t("it cannot tell true from false (step 2)", "真と偽を区別できない（ステップ 2）"))],
    ], { x: 0.7, y: 3.7, w: 6.0, h: 1.6 });
    head(s, t("Why a time window", "なぜ時間の窓か"), 7.1, 1.95, 5.5);
    bullets(s, [
      P(t("A wrong symmetry gives a wrong equation: it can fit t ≤ 1.5 but drifts when predicting forward", "間違った対称性は間違った方程式を作る: t ≤ 1.5 には合っても、先の予測でずれる")),
      P(t("Random points between training points are pinned by the data, whatever ĝ is", "学習点の間のランダムな点は、ĝ に関係なくデータで決まってしまう")),
    ], { x: 7.1, y: 2.35, w: 5.5, h: 1.7 });
    head(s, t("Held-out points per data set", "データごとの検証点の数"), 7.1, 4.15, 5.5);
    table(s, [["N", "1000", "200", "50"], [t("held out (t > 1.5)", "検証（t > 1.5）"), "≈ 260", bad("≈ 52"), bad("≈ 13")]],
      { x: 7.1, y: 4.55, w: 5.5, colW: [2.2, 1.1, 1.1, 1.1], rowH: 0.4 });
    note(s, t("Small N leaves little to test on — this comes back in the results.", "N が小さいと検定に使える点が少ない — 結果で再び出てくる。"), { x: 7.1, y: 5.45, w: 5.5, h: 0.6 });
    takeaway(s, t("The accept / reject decision comes from data the model never saw", "採用 / 棄却はモデルが見ていないデータで決める"));
  }

  // ---------------------------------------------------------------- 5 step 1 baseline
  {
    const s = step(1, "Baseline: learn ĝ and ν̂", "基準モデル: ĝ と ν を学習",
      t("A PINN that learns u, ĝ and ν together (ν = exp(ρ)). Two arms: poly (readable, contains the truth) and MLP (no assumed form). Result at N 1000, 1 %: ĝ within 5 %, ν within 0.25 %. But the coefficients are not right: c3 from −0.97 to −1.22 with extra terms 0.2–0.7, because u, u³, u⁵ look alike where u goes; the plot is a made-up example. Why 2 seeds: without noise the held-out error of two seeds differed by a factor 0.08–3.3, so one baseline is not a stable reference.",
        "u, ĝ, ν を同時に学習する PINN（ν = exp(ρ)）。poly（読める、真を含む）と MLP（形を仮定しない）。N 1000, 1 % で ĝ 誤差 5 %、ν 誤差 0.25 %。ただし係数は正しくない: c3 は −0.97〜−1.22、余計な項 0.2–0.7。u が通る範囲では u, u³, u⁵ が似ているため。図は作った例。なぜ2シード: ノイズなしでは2つのシードの検証誤差が 0.08〜3.3 倍違ったので、1つでは安定した基準にならない。"));
    txt(s, [math("L = L_data + λ L_PDE"), P(t(",  residual ", "、残差 ")), math("u_t + u u_x − ν̂ u_xx − ĝ(u)")], { x: 0.7, y: 1.9, w: 6.2, h: 0.4, fontSize: 14 });
    table(s, [[t("arm", "種類"), t("ĝ", "ĝ"), t("why", "理由")],
      ["poly", math("c₁u + … + c₅u⁵"), t("readable, contains the truth", "読める、真を含む")],
      ["MLP", math("net(u) − net(0)"), t("no assumed form", "形を仮定しない")]],
      { x: 0.7, y: 2.45, w: 6.2, colW: [1.0, 2.4, 2.8], rowH: 0.4 });
    head(s, t("Choices", "選択"), 0.7, 3.85, 6.2);
    bullets(s, [
      [B(t("Two arms: ", "2種類: ")), P(t("poly can be read and checked, MLP shows it works without guessing the form", "poly は読んで確かめられる。MLP は形を当てなくても動くことを示す"))],
      [B(t("Best of 2 seeds: ", "2シードの良い方: ")), P(t("without noise, two seeds' held-out errors differed by 0.08–3.3× — one is not a stable reference", "ノイズなしでは2シードの検証誤差が 0.08〜3.3 倍違った — 1つでは基準が安定しない"))],
    ], { x: 0.7, y: 4.25, w: 6.2, h: 1.9 });
    s.addImage({ path: fig("collinear"), x: 7.2, y: 1.85, w: 5.4, h: 5.4 * 0.66 });
    note(s, t("Made-up example. Real cubic runs: c₃ −0.97 … −1.22, other terms 0.2–0.7, yet err_g only 2–8 %.", "作った例。実際の cubic: c₃ −0.97 … −1.22、他の項 0.2–0.7 なのに err_g は 2–8 %。"), { x: 7.2, y: 5.5, w: 5.4, h: 0.65 });
    takeaway(s, t("ĝ is close as a function (N 1000, 1 %: 5 %; ν 0.25 %) — but not exact, and not readable term by term",
      "ĝ は関数としては近い（N 1000, 1 %: 5 %、ν 0.25 %）— ただし厳密ではなく、項ごとには読めない"));
  }

  // ---------------------------------------------------------------- 6 step 2 propose
  {
    const s = step(2, "Propose candidates (SVD)", "候補の提案（SVD）",
      t("The symmetry condition for 30 basis vector fields, evaluated with the network's derivatives and the learned ĝ, ĝ', ν. The smallest singular vectors are the candidates. ∂x and ∂t are always exact and are dropped; accepted directions are projected out because after we enforce them they look exact (circular). Alignment: the true symmetry is within the first 3 candidates in most runs, but 5–30° off. Why only propose: on the exact equation −u³ + εu, ε = 0.003 (1.5 % of the cubic term) already drops the gap from 14 to 2; the learned ĝ breaks scaling like ε 0.02–0.09. Counting by the largest jump gives 2 in all 216 runs.",
        "30 個の基底ベクトル場の対称性条件を、ネットワークの導関数と学習した ĝ, ĝ', ν で評価する。最小の特異ベクトルが候補。∂x, ∂t は常に厳密なので除く。採用済みの方向は射影で除く（強制した後は厳密に見えるだけなので）。整列: 真の対称性はほとんどの場合最初の3候補に入るが 5–30° ずれる。なぜ提案だけか: 厳密な −u³ + εu で ε = 0.003（3次項の 1.5 %）でもギャップは 14 から 2 に落ちる。学習した ĝ の破れは ε 0.02–0.09 相当。最大の跳びで数えると 216 回すべて 2。"));
    box(s, 0.7, 1.9, 6.0, 0.8, [br(math("A(û⁽³⁾; ĝ, ĝ′, ν̂) v = 0")), P(t("30 basis fields (ξ, τ, φ);  candidates = smallest singular vectors", "基底 30 個 (ξ, τ, φ)。候補 = 最小の特異ベクトル"), { fontSize: 12.5 })], "teal", { fontSize: 14 });
    bullets(s, [
      [B(t("Drop ∂x, ∂t: ", "∂x, ∂t を除く: ")), P(t("always exact, carry no information", "常に厳密で、情報がない"))],
      [B(t("Remove accepted directions: ", "採用済みを除く: ")), P(t("once enforced they look exact only because we forced them", "強制した後は、強制したから厳密に見えるだけ"))],
      [B(t("Quality: ", "質: ")), P(t("the true symmetry is within the first 3 candidates in most runs — ", "真の対称性はほとんどの場合最初の3候補に入る — ")), B(t("but 5–30° off", "ただし 5–30° ずれる"), { color: RED })],
    ], { x: 0.7, y: 2.9, w: 6.0, h: 2.4 });
    note(s, t("Why not decide with the SVD gap: counting by the largest jump gives 2 (only ∂x, ∂t) in all 216 runs.", "SVD ギャップで決めない理由: 最大の跳びで数えると 216 回すべて 2（∂x, ∂t のみ）。"), { x: 0.7, y: 5.4, w: 6.0, h: 0.7 });
    s.addImage({ path: fig("eps_gap"), x: 7.0, y: 1.85, w: 5.6, h: 5.6 * 0.66 });
    note(s, t("Exact equation −u³ + εu: ε = 0.003 (1.5 % of u³) already drops the gap from 14 to 2", "厳密な −u³ + εu: ε = 0.003（u³ の 1.5 %）でギャップは 14 から 2 に落ちる"), { x: 7.0, y: 5.6, w: 5.6, h: 0.55 });
    takeaway(s, t("The SVD points in the right direction but cannot tell true from false → it only proposes",
      "SVD は正しい方向を指すが、真と偽を区別できない → 提案だけに使う"));
  }

  // ---------------------------------------------------------------- 7 step 2 refine
  {
    const s = step(2, "Make each candidate exact", "候補を厳密にする",
      t("First run with raw candidates: candidate 1 was 4–15° from scaling and rejected in 5 of 6 cubic chains. R grows with the distance from scaling whether scaling is true or not: true up to 19.4, false from 12.7 — no threshold works. Reason: a x∂x + b t∂t + c u∂u is a symmetry only if b = 2a, c = −a, fixed by u_t, u u_x, ν u_xx for any g; an inexact candidate bends ĝ. Fix: clean (drop entries below 10 % of the largest), then train the remaining coefficients with the model; the PDE terms force the exact ratios. True: R 19.4 → 0.042; false ε 0.1: becomes exact scaling, cannot fit the +0.1u term, R 12.7 → 2325. Sparsifying rotation (LieNLSD) tested: cubic found 6/18 vs 14/18 for clean, so dropped.",
        "生の候補での最初の実行: 候補1はスケーリングから 4–15° ずれ、cubic の 6 本中 5 本で棄却。R はスケーリングからの距離とともに増える、真でも偽でも: 真は最大 19.4、偽は 12.7 から — しきい値で分けられない。理由: a x∂x + b t∂t + c u∂u が対称性になるのは b = 2a, c = −a のときだけで、g によらず u_t, u u_x, ν u_xx が決める。不正確な候補は ĝ を曲げる。対策: クリーニング（最大の 10 % 未満を除く）、残った係数をモデルと一緒に学習。PDE の項が正確な比を強制する。真: R 19.4 → 0.042。偽 ε 0.1: 厳密なスケーリングになり +0.1u 項に合わず R 12.7 → 2325。スパース化回転（LieNLSD）も試した: cubic 発見 6/18 対クリーニング 14/18 なのでやめた。"));
    head(s, t("Problem: raw candidates are 4–15° off", "問題: 生の候補は 4–15° ずれる"), 0.7, 1.9, 5.6);
    s.addImage({ path: fig("res_R"), x: 0.7, y: 2.3, w: 5.0, h: 5.0 * 0.69 });
    head(s, t("Fix: clean, then learn the coefficients", "対策: クリーニング後に係数を学習"), 6.4, 1.9, 6.2);
    s.addImage({ path: fig("before_after"), x: 6.4, y: 2.3, w: 4.3, h: 4.3 * 0.80 });
    txt(s, [br(B(t("Why it works", "なぜ効くか"))), br(math("a x∂ₓ + b t∂ₜ + c u∂ᵤ", { fontSize: 12.5 })), P(t("is a symmetry only if b = 2a, c = −a (for any g): the PDE terms force exact ratios", "は b = 2a, c = −a のときだけ対称性（g によらない）: PDE の項が正確な比を強制"), { fontSize: 12.5 })],
      { x: 10.85, y: 2.35, w: 1.85, h: 3.4, fontSize: 13 });
    note(s, t("Support from the SVD, values from data + PDE: the true generator is never used. Sparse rotation (LieNLSD) tested: cubic 6/18 vs 14/18 → clean.", "台は SVD、値はデータ + PDE: 真の生成子は使わない。スパース回転（LieNLSD）も試した: cubic 6/18 対 14/18 → クリーニング。"), { x: 0.7, y: 5.8, w: 11.9, h: 0.4 });
    takeaway(s, t("True → exact and fits (R 19.4 → 0.042);  false → exact scaling that cannot fit (R 12.7 → 2325)",
      "真 → 厳密になり合う（R 19.4 → 0.042）。偽 → 厳密なスケーリングで合わない（R 12.7 → 2325）"));
  }

  // ---------------------------------------------------------------- 8 step 3 test alone
  {
    const s = step(3, "Train each candidate alone, compare with the baseline", "各候補を単独で学習し、基準と比べる",
      t("Each candidate gets its own training: baseline setup plus the symmetry loss of that one candidate, from scratch, same seed and split, so the only difference is L_sym. L_sym is exactly the condition the SVD tests, no new math, linear in v. Network derivatives detached: only ĝ and ν̂ feel it. μ = 1 from the pilot with the exact scaling vector. Why alone and against the baseline: the first design compared each step with the previous model; noise-free, once ĝ is exact the held-out error sits at the optimiser floor and moves ~50 % between runs, so 4 of 6 true steps were rejected (R 1.16–1.49). Against the baseline, true steps gave 0.01–0.12 noise-free and 0.91–0.99 at 1 %. And a false candidate cannot hide behind the gains of earlier true ones.",
        "各候補に専用の学習: 基準と同じ設定 + その候補1つの対称性損失、最初から、同じシードと分割なので違いは L_sym だけ。L_sym は SVD が調べる条件そのもの、新しい数式はなく v について線形。ネットワークの導関数は切り離すので効くのは ĝ と ν だけ。μ = 1 は厳密なスケーリングでのパイロットから。なぜ単独で基準と比べるか: 最初の設計は前のモデルと比べた。ノイズなしでは ĝ が厳密になると検証誤差は最適化の下限にあり実行ごとに約 50 % 動くので、真の 6 段中 4 段を棄却した（R 1.16–1.49）。基準と比べると真の段は ノイズなし 0.01–0.12、1 % で 0.91–0.99。また偽の候補が前の真の改善に隠れられない。"));
    box(s, 0.7, 1.9, 6.0, 1.05, [br(math("L = L_data + λ L_PDE + μ L_sym(v)")), br(math("L_sym(v) = mean (A v)²")), P(t("held-out:  R = E_v / E_B", "検証:  R = E_v / E_B"), { fontSize: 13 })], "teal", { fontSize: 14 });
    bullets(s, [
      [B(t("Same condition as the SVD: ", "SVD と同じ条件: ")), P(t("no new math, linear in v (mixtures of symmetries are symmetries)", "新しい数式なし、v について線形（対称性の混合も対称性）"))],
      [B(t("Only ĝ, ν̂ feel it: ", "効くのは ĝ, ν だけ: ")), P(t("network derivatives detached", "ネットワークの導関数は切り離す"))],
      [B(t("From scratch, same seed and split: ", "最初から、同じシードと分割: ")), P(t("baseline and candidate differ only by L_sym", "基準と候補の違いは L_sym だけ"))],
      [B("μ = 1: "), P(t("exact scaling reproduces the hand-written loss", "厳密なスケーリングで手書きの損失を再現"))],
    ], { x: 0.7, y: 3.1, w: 6.0, h: 3.0, fontSize: 13 });
    head(s, t("Why alone, against the baseline", "なぜ単独で、基準と比べるか"), 7.1, 1.9, 5.5);
    table(s, [[t("compared with", "比べる相手"), t("true steps, R", "真の段の R")],
      [t("previous model (first design)", "前のモデル（初期の設計）"), bad(t("1.16 – 1.49: 4/6 rejected", "1.16 – 1.49: 6 中 4 棄却"))],
      [t("baseline, candidate alone", "基準、候補は単独"), good(t("0.01 – 0.12  (1 %: 0.91 – 0.99)", "0.01–0.12（1 %: 0.91–0.99）"))]],
      { x: 7.1, y: 2.3, w: 5.5, colW: [2.4, 3.1], rowH: 0.45, fontSize: 12.5 });
    bullets(s, [
      P(t("Noise-free, once ĝ is exact the held-out error is at the optimiser floor and moves ~50 % between runs", "ノイズなしでは ĝ が厳密になると検証誤差は最適化の下限にあり、実行ごとに約 50 % 動く")),
      P(t("A false candidate cannot hide behind the gains of earlier true ones", "偽の候補が前の真の改善に隠れられない")),
    ], { x: 7.1, y: 3.85, w: 5.5, h: 2.2, fontSize: 13 });
    takeaway(s, t("Every candidate gets the same calibrated test: baseline vs. baseline + that one symmetry",
      "全ての候補に同じ較正済みの検定: 基準 対 基準 + その対称性1つ"));
  }

  // ---------------------------------------------------------------- 9 step 3 acceptance rule
  {
    const s = step(3, "The acceptance rule", "採用ルール",
      t("δ = 0.1 fixed from a pilot before the loop runs: cubic N 1000, true = exact scaling, false = Galilean: 0.93–1.00 vs 11–12 at 1 %, 0.05–0.17 vs 690–2950 noise-free. Drift limit: added to reject a candidate that was replaced rather than corrected during training (good corrections 0–9.4°, replacements 12–90°); in the runs every miss was a drift rejection and its one useful effect is covered by the paired test, so it goes. Paired test: at 3 % noise E = σ² + model error and R → 1 for every model; comparing the two models point by point cancels σ². Duplicate check: the same symmetry is not added twice. The paired test and duplicate rule were chosen after seeing results: must be confirmed on new data.",
        "δ = 0.1 はループの前にパイロットで固定: cubic N 1000、真 = 厳密なスケーリング、偽 = ガリレイ: 1 % で 0.93–1.00 対 11–12、ノイズなしで 0.05–0.17 対 690–2950。ドリフト制限: 学習中に修正ではなく置き換えられた候補を棄却するため（良い修正 0–9.4°、置き換え 12–90°）。実験では見逃しは全てドリフトによる棄却で、唯一の利点は対応検定が代わりに果たすのでやめる。対応検定: 3 % ノイズでは E = σ² + モデル誤差でどのモデルでも R → 1。2つのモデルを点ごとに比べると σ² が消える。重複チェック: 同じ対称性を2回入れない。対応検定と重複ルールは結果を見た後に決めたので、新しいデータで確認が必要。"));
    table(s, [[t("condition", "条件"), t("why", "理由"), t("status", "状態")],
      [math("R ≤ 1.1"), t("pilot, fixed before the runs: true 0.93–1.00, false 11–12 (1 %); 0.05–0.17 vs 690–2950 (noise-free)", "実行前にパイロットで固定: 真 0.93–1.00、偽 11–12（1 %）; 0.05–0.17 対 690–2950（ノイズなし）"), good(t("all runs", "全ての実行"))],
      [t("drift ≤ 10°", "ドリフト ≤ 10°"), t("reject candidates replaced (12–90°) instead of corrected (0–9.4°) during training", "学習中に修正（0–9.4°）ではなく置き換え（12–90°）られた候補を棄却"), bad(t("dropped: every miss was a drift rejection", "やめる: 見逃しは全てドリフトによる棄却"))],
      [t("paired t-test p ≥ 0.05", "対応のある t 検定 p ≥ 0.05"), t("at 3 % noise E = σ² + model error, so R → 1; the point-by-point difference cancels σ²", "3 % ノイズでは E = σ² + モデル誤差で R → 1。点ごとの差で σ² が消える"), { text: t("proposed (offline so far)", "提案（まだオフライン）"), options: { bold: true, color: ORANGE } }],
      [t("not a duplicate", "重複でない"), t("the same symmetry is not added twice", "同じ対称性を2回入れない"), good(t("all runs", "全ての実行"))]],
      { x: 0.7, y: 1.95, w: 11.9, colW: [2.3, 6.3, 3.3], rowH: 0.62, fontSize: 12.5 });
    box(s, 0.7, 5.05, 11.9, 0.95, [br(math("dᵢ = (û_v − u_obs,ᵢ)² − (û_B − u_obs,ᵢ)²", { fontSize: 13.5 })), P(t("on the held-out points; the noise variance cancels in mean(d). One-sided t-test: reject if the candidate is significantly worse.", "検証点で計算。mean(d) ではノイズの分散が消える。片側 t 検定: 候補が有意に悪ければ棄却。"), { fontSize: 12.5 })], "warn");
    takeaway(s, t("Proposed rule: R ≤ 1.1  AND  paired p ≥ 0.05  AND  not a duplicate — chosen after seeing results, to confirm",
      "提案ルール: R ≤ 1.1 かつ 対応検定 p ≥ 0.05 かつ 重複なし — 結果を見た後に決めたので要確認"));
  }

  // ---------------------------------------------------------------- 10 step 4 combine + passes
  {
    const s = step(4, "Combine and repeat", "統合と繰り返し",
      t("After a pass, train the baseline setup with all accepted symmetries together (L_sym averaged), giving a new model M with new ĝ, ν̂. Check E_M / E_B ≤ 1.1; if it fails, keep the previous model. Then run the SVD on M: a better ĝ can show symmetries the baseline's SVD missed — on g0, once Galilean forces ĝ = 0, scaling and projective become exact. New candidates are still tested alone against B. Limits fixed before the runs; our basis has at most 3 non-trivial symmetries for these equations, so 2 passes and 5 candidates are enough.",
        "1周の後、採用した対称性を全部入れて基準の設定で学習（L_sym は平均）、新しいモデル M（新しい ĝ, ν）。E_M / E_B ≤ 1.1 を確認し、だめなら前のモデルを使う。次に M で SVD: ĝ が良くなると基準の SVD で見えなかった対称性が見える — g0 ではガリレイで ĝ = 0 になると、スケーリングと射影が厳密になる。新しい候補もやはり単独で B と比べる。上限は実行前に固定。この基底ではこれらの方程式の自明でない対称性は最大 3 つなので、2周と5候補で足りる。"));
    box(s, 0.7, 1.9, 6.0, 1.05, [br(math("L = L_data + λ L_PDE + μ · mean over accepted L_sym(v)")), br(P(t("→ new model M (new ĝ, ν̂)", "→ 新しいモデル M（新しい ĝ, ν）"))), P(t("check  E_M / E_B ≤ 1.1, else keep the previous model", "確認  E_M / E_B ≤ 1.1、だめなら前のモデル"))], "teal", { fontSize: 13.5 });
    head(s, t("Why a second pass", "なぜ2周目か"), 0.7, 3.15, 6.0);
    bullets(s, [
      P(t("A better ĝ gives better candidates: on g0, once Galilean forces ĝ = 0, scaling and projective become exact", "良い ĝ は良い候補を出す: g0 ではガリレイで ĝ = 0 になると、スケーリングと射影が厳密になる")),
      P(t("Example (g0, poly, N 200, noise-free): 1 of 3 found after pass 1 → 3 of 3 after pass 2", "例（g0, poly, N 200, ノイズなし）: 1周目の後 3 つ中 1 つ → 2周目の後 3 つ全て")),
      P(t("New candidates are still tested alone against the baseline — the better model only proposes", "新しい候補もやはり単独で基準と比べる — 良いモデルは提案するだけ")),
    ], { x: 0.7, y: 3.55, w: 6.0, h: 2.6, fontSize: 13 });
    head(s, t("Fixed before the runs", "実行前に固定"), 7.1, 1.9, 5.5);
    table(s, [[t("parameter", "パラメータ"), t("value", "値")], ["δ,  μ", "0.1,  1"], [t("baseline seeds", "基準のシード"), "2"], [t("max rejections / candidates / passes", "棄却 / 候補 / 周 の上限"), "2 / 5 / 2"], [t("trainings", "学習"), t("from scratch, same seed and split", "最初から、同じシードと分割")]],
      { x: 7.1, y: 2.3, w: 5.5, colW: [2.9, 2.6], rowH: 0.4, fontSize: 12.5 });
    note(s, t("At most 3 non-trivial symmetries exist in our 30-field basis for these equations, so 5 candidates and 2 passes are enough; the limits keep the cost bounded (about 4–12 trainings per chain).",
      "この 30 個の基底では、これらの方程式の自明でない対称性は最大 3 つなので、5候補・2周で足りる。上限でコストを抑える（1本あたり約 4–12 回の学習）。"), { x: 7.1, y: 4.5, w: 5.5, h: 1.2 });
    takeaway(s, t("A better model gives better candidates; the test stays the calibrated one", "良いモデルは良い候補を出す。検定は較正済みのまま"));
  }

  // ---------------------------------------------------------------- 11 results: counts
  {
    const s = content(t("Results: are the right symmetries found?", "結果: 正しい対称性が見つかるか？"),
      t("288 chains on ubuntu (tiers 1–4: poly and MLP, N 1000/200, noise 0/1/3 %, 3 draws each), clean + learnable coefficients, with the 10° drift limit. x/9 = 3 noise levels × 3 draws. ε 0.1 never accepted in 72 chains; ε 0.03 only at 3 % noise. Right: 72 chains on the desktop without the drift limit, N 1000: every true symmetry found, still 0 at ε 0.1. Baselines were retrained there, so compare counts, not errors. Paired test not yet inside these runs. N = 50 still running.",
        "ubuntu で 288 本（tier 1–4: poly と MLP、N 1000/200、ノイズ 0/1/3 %、各3データ）、クリーニング + 学習可能な係数、ドリフト制限 10°。x/9 = ノイズ3水準 × データ3つ。ε 0.1 は 72 本で一度も採用なし、ε 0.03 は 3 % ノイズのときだけ。右: デスクトップでドリフト制限なしの 72 本、N 1000: 真の対称性を全て発見、ε 0.1 は依然 0。基準はそこで学習し直したので、比べるのは数だけ。これらの実行には対応検定はまだ入っていない。N = 50 は実行中。"));
    head(s, t("As run: 10° drift limit (288 chains)", "実行した版: ドリフト制限 10°（288 本）"), 0.7, 1.4, 7.4);
    table(s, [["N", t("arm", "種類"), t("cubic found", "cubic 発見"), t("g0: all 3", "g0: 3つ全て"), t("ε 0.1 false", "ε 0.1 誤採用"), t("ε 0.03", "ε 0.03")],
      ["1000", "poly", "8/9", "7/9", good("0/9"), "2/9 (3 %)"],
      ["1000", "MLP", "6/9", good("9/9"), good("0/9"), "1/9 (3 %)"],
      ["200", "poly", "7/9", "6/9", good("0/9"), "1/9 (3 %)"],
      ["200", "MLP", "3/9", good("9/9"), good("0/9"), "2/9 (3 %)"]],
      { x: 0.7, y: 1.8, w: 7.4, colW: [0.8, 0.9, 1.4, 1.4, 1.5, 1.4], rowH: 0.42 });
    note(s, t("x/9 = 3 noise levels (0, 1, 3 %) × 3 data draws. Paired test not yet inside these runs. N = 50 still running.", "x/9 = ノイズ3水準（0, 1, 3 %）× データ3つ。これらの実行には対応検定はまだ入っていない。N = 50 は実行中。"), { x: 0.7, y: 4.0, w: 7.4, h: 0.6 });
    txt(s, [B(t("ε 0.1 never accepted ", "ε 0.1 は一度も採用されない")), P(t("(0/72 chains). ε 0.03 (scaling broken by ~15 %) slips through only at 3 % noise.", "（0/72 本）。ε 0.03（スケーリングを約 15 % 破る）は 3 % ノイズのときだけ通る。"))],
      { x: 0.7, y: 4.7, w: 7.4, h: 1.2, fontSize: 13.5 });
    head(s, t("Drift limit off (N = 1000)", "ドリフト制限なし（N = 1000）"), 8.5, 1.4, 4.1);
    table(s, [["", "10°", t("off", "なし")], ["cubic", "14/18", good("18/18")], ["g0", "16/18", good("18/18")], ["ε 0.1", "0/18", good("0/18")], ["ε 0.03", "3/18", "4/18"]],
      { x: 8.5, y: 1.8, w: 4.1, colW: [1.3, 1.4, 1.4], rowH: 0.42 });
    txt(s, [B(t("Every miss was a drift rejection", "見逃しは全てドリフトによる棄却")), P(t(" → the limit is dropped (step 3).", " → 制限はやめる（ステップ 3）。"))],
      { x: 8.5, y: 4.0, w: 4.1, h: 1.2, fontSize: 13.5 });
    takeaway(s, t("N = 1000 without drift limit: every true symmetry found, nothing false at ε = 0.1", "N = 1000、ドリフト制限なし: 真の対称性を全て発見、ε = 0.1 の誤採用なし"));
  }

  // ---------------------------------------------------------------- 12 results: g and nu
  {
    const s = content(t("Results: what the found symmetries do to ĝ and ν", "結果: 見つけた対称性で ĝ と ν はどうなるか"),
      t("Final model of the loop vs the baseline, poly arm, clean + learnable coefficients. g0: ĝ → 0, about 1e-4 everywhere. Cubic: 3–10× better. ν improves in most cells, but gets worse at high noise (e.g. cubic N 1000, 3 %, MLP 0.39 → 0.99 %). Hypothesis: the true symmetries hold for every ν, so L_sym carries no information on ν; its gradient on ν̂ only absorbs errors of the network's derivatives. Planned check without training; possible fix: detach ν̂ in L_sym.",
        "ループの最終モデル 対 基準、poly、クリーニング + 学習可能な係数。g0: ĝ → 0、どこでも約 1e-4。cubic: 3–10 倍改善。ν はほとんどの条件で良くなるが、強いノイズでは悪化（例 cubic N 1000, 3 %, MLP 0.39 → 0.99 %）。仮説: 真の対称性はどの ν でも成り立つので、L_sym は ν について情報を持たない。ν への勾配はネットワークの導関数の誤差を吸収するだけ。学習なしの確認を予定。対策案: L_sym で ν を切り離す。"));
    s.addChart(pres.charts.BAR, [
      { name: t("baseline", "基準"), labels: ["cubic 1000/0%", "cubic 1000/1%", "cubic 1000/3%", "g0 1000/1%", "g0 200/3%"], values: [0.023, 0.0325, 0.068, 0.0201, 0.145] },
      { name: t("after the loop", "ループ後"), labels: ["cubic 1000/0%", "cubic 1000/1%", "cubic 1000/3%", "g0 1000/1%", "g0 200/3%"], values: [0.0024, 0.0054, 0.022, 0.0001, 0.0001] },
    ], Object.assign({ x: 0.7, y: 1.35, w: 6.6, h: 4.8, barDir: "col", barGrouping: "clustered", chartColors: [MUTE, TEAL],
      showTitle: true, title: t("err_g, poly arm  ·  data N / noise (log)", "err_g, poly · データ N / ノイズ（対数）"), valAxisLogScaleBase: 10, valAxisMinVal: 0.00001, valAxisMaxVal: 1, valAxisCrossesAt: 0.00001, valAxisLabelFormatCode: "0.0####",
      showLegend: true, legendPos: "t", showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 9, dataLabelFormatCode: "0.0000", dataLabelColor: TX2 }, chartText));
    head(s, t("ν error (%)", "ν の誤差（%）"), 7.7, 1.4, 4.9);
    table(s, [[t("data", "データ"), t("baseline", "基準"), t("after", "ループ後")],
      ["g0 1000 / 0 %", "0.148", good("0.007")], ["g0 1000 / 1 %", "0.361", good("0.126")], ["cubic 1000 / 1 %", "0.423", good("0.243")],
      [t("cubic 1000 / 3 % (MLP)", "cubic 1000 / 3 %（MLP）"), "0.39", bad("0.99")], ["cubic 200 / 3 %", "0.84", bad("1.03")]],
      { x: 7.7, y: 1.8, w: 4.9, colW: [2.5, 1.2, 1.2], rowH: 0.4, fontSize: 12.5 });
    txt(s, [B(t("Open: ", "未解決: ")), P(t("ν gets worse at high noise. Hypothesis: the symmetries hold for every ν, so L_sym only pushes derivative errors into ν̂ → detach ν̂ in L_sym.", "強いノイズで ν が悪化。仮説: 対称性はどの ν でも成り立つので、L_sym は導関数の誤差を ν に押し込むだけ → L_sym で ν を切り離す。"))],
      { x: 7.7, y: 4.4, w: 4.9, h: 1.7, fontSize: 13 });
    takeaway(s, t("ĝ: cubic 3–10× better, g0 exact (≈ 1e-4); ν better except at high noise", "ĝ: cubic は 3–10 倍改善、g0 は厳密（≈ 1e-4）。ν は強いノイズ以外で改善"));
  }

  // ---------------------------------------------------------------- 13 results: limits + paired test
  {
    const s = content(t("Results: where it breaks — high noise, small N", "結果: 限界 — 強いノイズ、少ないデータ"),
      t("Example cubic_e003, N 200, 3 %: accepts scaling (R 1.067) then a mixture (R 1.100); together ĝ ≈ 0 and ν error 1.2 → 6.9 %. Reason: E = noise variance + model error, so when noise dominates R → 1 for every model. This is why step 3 adds the paired test. Re-evaluated offline on the logged candidates: at N 1000 it catches every false acceptance and loses almost no true one. At N 200 it catches nothing: about 52 late-time held-out points do not contain the information — the next lever is the split, not the test.",
        "例 cubic_e003, N 200, 3 %: スケーリング（R 1.067）、次に混合（R 1.100）を採用。合わせると ĝ ≈ 0、ν 誤差 1.2 → 6.9 %。理由: E = ノイズの分散 + モデル誤差なので、ノイズが支配的だとどのモデルでも R → 1。これがステップ 3 で対応検定を加える理由。記録した候補でオフライン再評価: N 1000 では誤採用を全て捕まえ、真はほぼ失わない。N 200 では何も捕まえない: 遅い時間の約 52 点には情報がない — 次に変えるのは検定ではなく分割。"));
    box(s, 0.7, 1.4, 6.0, 1.45, [br(B(t("Failure (cubic_e003, N 200, 3 %)", "失敗例（cubic_e003, N 200, 3 %）"))),
      br(P(t("accepts scaling (R 1.067), then a mixture (R 1.100) → ĝ ≈ 0, ν error 1.2 → 6.9 %", "スケーリング（R 1.067）、次に混合（R 1.100）を採用 → ĝ ≈ 0、ν 誤差 1.2 → 6.9 %"), { fontSize: 13 })),
      math("E = σ² + model error  →  R → 1", { fontSize: 13 }), P(t("  for every model", "  （どのモデルでも）"), { fontSize: 13 })], "warn", { fontSize: 14 });
    txt(s, [B(t("→ the paired test of step 3. ", "→ ステップ 3 の対応検定。")), P(t("Tested offline on the logged candidates (candidate level), not yet inside the loop.", "記録した候補でオフラインに検定（候補単位）、ループ内ではまだ。"))],
      { x: 0.7, y: 3.05, w: 6.0, h: 0.9, fontSize: 13.5 });
    head(s, t("Paired test on the logged candidates", "記録した候補での対応のある検定"), 7.1, 1.4, 5.5);
    table(s, [["", t("true lost", "真を失う"), t("false caught", "偽を検出"), t("false acc. caught", "誤採用を検出")],
      ["N 1000", good("0/205"), good("12/12"), good("5/5")],
      [t("N 1000, no drift", "N 1000, 制限なし"), good("1/102"), good("8/8"), good("4/4")],
      ["N 200", "8/199", bad("0/15"), bad("0/8")]],
      { x: 7.1, y: 1.8, w: 5.5, colW: [1.8, 1.1, 1.2, 1.4], rowH: 0.45, fontSize: 12.5 });
    txt(s, [B("N 200: "), P(t("only about 52 late-time held-out points per draw — the information is not in the data → change the split, not the test.",
      "データごとに遅い時間の約 52 点だけ — 情報がデータにない → 検定ではなく分割を変える。"))], { x: 7.1, y: 3.85, w: 5.5, h: 1.3, fontSize: 13.5 });
    takeaway(s, t("N = 1000: the paired test catches every false acceptance.  N = 200: the held-out data are too few",
      "N = 1000: 対応検定で誤採用を全て捕まえる。N = 200: 検証データが少なすぎる"));
  }

  // ---------------------------------------------------------------- 14 where we stand + next
  {
    const s = content(t("Where we stand and next steps", "現状と次のステップ"),
      t("Summary on the left. Next steps in order: clean rewrite with the rules as options; confirm the frozen rule on new initial conditions; new equations (reaction-diffusion without u u_x tests whether refinement still finds exact ratios; Fisher-KPP has no non-trivial symmetry, so the loop should accept nothing); small fixes; PINN-SR comparison, ideally with and without our symmetry loss.",
        "左に現状のまとめ。次のステップの順番: ルールをオプションにした整理版の書き直し; 固定したルールを新しい初期条件で確認; 新しい方程式（u u_x のない反応拡散では補正で正確な比が出るか; Fisher-KPP には自明でない対称性がないので何も採用しないはず）; 小さな修正; PINN-SR との比較（できれば我々の対称性損失あり・なし）。"));
    head(s, t("Where we stand", "現状"), 0.7, 1.4, 5.6);
    const stand = [
      [ACC1, "✓", t("ĝ and ν̂ learned from data: 5 % / 0.25 % at N = 1000", "ĝ と ν をデータから学習: N = 1000 で 5 % / 0.25 %")],
      [ACC1, "✓", t("SVD proposes, refined candidates are tested on held-out time", "SVD が提案し、補正した候補を検証時間で検定")],
      [ACC1, "✓", t("N = 1000: all true symmetries found, 0 false at ε = 0.1; ĝ 3–10× better", "N = 1000: 真を全て発見、ε = 0.1 の誤採用 0。ĝ は 3–10 倍改善")],
      [ORANGE, "!", t("Limit: high noise and small N — too little held-out information", "限界: 強いノイズ・少ないデータ — 検証用の情報が足りない")],
    ];
    stand.forEach(([col, sym, line], i) => {
      const y = 1.85 + i * 0.95;
      txt(s, sym, { x: 0.7, y, w: 0.45, h: 0.8, fontSize: 22, bold: true, color: col, valign: "middle" });
      txt(s, line, { x: 1.25, y, w: 5.0, h: 0.8, fontSize: 14, valign: "middle" });
    });
    head(s, t("Next", "次のステップ"), 6.9, 1.4, 5.7);
    const next = [
      [t("Clean rewrite of the pipeline", "パイプラインの整理版の書き直し"), t("rules as options: drift limit, paired test, held-out split", "ルールをオプションに: ドリフト制限、対応検定、分割")],
      [t("Confirm the rule on unseen data", "見ていないデータでルールを確認"), t("Burgers, new initial conditions k = 3–5, rule frozen beforehand", "Burgers、新しい初期条件 k = 3–5、ルールは事前に固定")],
      [t("New equations", "新しい方程式"), t("reaction-diffusion −u³ (no u u_x); Fisher-KPP (should accept nothing)", "反応拡散 −u³（u u_x なし）; Fisher-KPP（何も採用しないはず）")],
      [t("Fixes", "修正"), t("held-out split at small N; ν̂ detached in L_sym", "少ない N での分割; L_sym で ν を切り離す")],
      [t("Compare with PINN-SR", "PINN-SR と比較"), t("ideally PINN-SR with and without our symmetry loss", "できれば PINN-SR に我々の対称性損失あり / なし")],
    ];
    next.forEach(([h, sub], i) => {
      const y = 1.85 + i * 0.85;
      txt(s, String(i + 1), { x: 6.9, y, w: 0.45, h: 0.75, fontSize: 20, bold: true, color: ACC1, valign: "middle" });
      txt(s, [br(B(h, { fontSize: 14.5 })), P(sub, { fontSize: 12.5, color: TX2 })], { x: 7.45, y, w: 5.15, h: 0.75, valign: "middle" });
    });
    takeaway(s, t("Goal: show the pipeline works on equations it was not tuned on", "目標: 調整に使っていない方程式でもパイプラインが働くことを示す"));
  }

  // ---------------------------------------------------------------- 15 questions
  {
    const s = content(t("Questions for discussion", "相談したいこと"),
      t("Ask question 1 first: it decides the order of the next month.", "まず質問1: 来月の順番がこれで決まる。"));
    numbered(s, [
      [t("Priorities: new equations or the comparison with PINN-SR first?", "優先順位: 新しい方程式と PINN-SR との比較、どちらが先か？"), null],
      [t("The acceptance rule was chosen after seeing results.", "採用ルールは結果を見た後に決めた。"), t("Are new initial conditions enough to confirm it, or only new equations?", "新しい初期条件での確認で十分か、新しい方程式が必要か？")],
      [t("N = 200, 3 %: ~52 held-out points cannot reject a false symmetry.", "N = 200, 3 %: 約 52 点では偽の対称性を棄却できない。"), t("A better split, or accept it as the limit of the method?", "分割を変えるか、手法の限界として受け入れるか？")],
      [t("ν gets worse with the symmetry loss at high noise.", "強いノイズでは対称性損失で ν が悪化する。"), t("Hypothesis: the symmetry says nothing about ν, so L_sym only absorbs derivative errors into ν̂. Plausible?", "仮説: 対称性は ν について何も言わないので、L_sym は導関数の誤差を ν に吸収させるだけ。妥当か？")],
      [t("Unexplained: the SVD gap is 0.6–0.8 decades lower than ε_eff predicts, in every cell.", "未解明: SVD ギャップは全ての条件で ε_eff の予測より 0.6–0.8 桁低い。"), t("Any idea where to look?", "どこを見ればよいか？")],
    ], 1.4, 0.98, { numSize: 24, headSize: 16, subSize: 13.5 });
  }

  // ---------------------------------------------------------------- 16 backup: loop as run
  {
    const s = content(t("Backup: the loop as run in tiers 1–4", "補足: tier 1–4 で使ったループ"),
      t("The version the results come from: 10° drift limit, no paired test (applied offline afterwards).", "結果を出した版: ドリフト制限 10°、対応検定なし（後でオフラインに適用）。"));
    s.addImage({ path: path.join(DIR, "..", "..", "figures", "symmetry_loop_v2.png"), x: 1.4, y: 1.3, w: 10.5, h: 10.5 * 1518 / 2985 });
  }

  return pres;
}

(async () => {
  for (const LANG of ["en", "jp"]) {
    const pres = build(LANG);
    const file = path.join(DIR, `progress_2026-11-30_pipeline_${LANG}.pptx`);
    await pres.writeFile({ fileName: file });
    if (SKILL) {
      const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));
      await applyTheme(file, { name: "Weekly report", headFontFace: FONT, bodyFontFace: FONT,
        colors: { dk1: TX1, lt1: "FFFFFF", dk2: TX2, lt2: "F4F5F7", accent1: ACC1, accent2: ACC2, accent3: RULE, accent4: BOXF, accent5: MUTE, accent6: TEAL, hlink: ACC2, folHlink: ACC1 } });
    }
    console.log("wrote", file);
  }
})();
