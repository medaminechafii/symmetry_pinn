// Presentation 2026-11-30 (20 min), English and Japanese, in the design of weekly_report_1116.pptx
// (white slides, Hiragino Sans, plain left titles with ①②, booktabs tables, teal callout boxes).
//   NODE_PATH=<dir with pptxgenjs> node notes/presentation/2026-11-30/make_deck.js
//   -> progress_2026-11-30_en.pptx, progress_2026-11-30_jp.pptx
// Figures: run make_figures.py first. Numbers: notes/week6_learned_g_stage1.md, notes/symmetry_loop_design.md.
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

  // ---------------------------------------------------------------- 1 title
  {
    const s = pres.addSlide({ masterName: "TITLE" });
    txt(s, t("Progress report (11/16 – 11/30)", "進捗報告（11/16〜11/30）"), { x: 0.7, y: 2.6, w: 11.9, h: 1.0, fontSize: 36, valign: "middle" });
    txt(s, t("Finding the symmetries of a learned PDE", "学習した PDE の対称性を見つける"), { x: 0.7, y: 3.75, w: 11.9, h: 0.6, fontSize: 20, color: TX2, valign: "middle" });
    txt(s, t("Amine　30 November 2026", "Amine　2026年11月30日"), { x: 0.7, y: 6.1, w: 8.0, h: 0.4, fontSize: 14, color: MUTE });
    s.addNotes(t("Two weeks: from learning the unknown source term to a loop that finds its symmetries.",
      "この2週間: 未知のソース項の学習から、その対称性を見つけるループまで。"));
  }

  // ---------------------------------------------------------------- 2 what I did
  {
    const s = content(t("What I did these two weeks", "この2週間で行ったこと"),
      t("Last time g was given and only ν was learned. Now g is unknown too. Seven steps; the numbers ①–⑦ in the titles refer to this list.",
        "前回は g が既知で ν だけ学習した。今回は g も未知。7つの段階で、タイトルの ①〜⑦ はこの番号に対応する。"));
    numbered(s, [
      [t("Learned the source ĝ and the viscosity ν̂ together", "ソース ĝ と粘性 ν を同時に学習した"), t("N = 1000, 1 %: ĝ within 5 %, ν within 0.25 %. The coefficients cannot be read one by one", "N = 1000, 1 %: ĝ 誤差 5 %、ν 誤差 0.25 %。係数は一つずつは読めない")],
      [t("Tried to read the symmetries off the learned equation", "学習した方程式から対称性を読み取ろうとした"), t("Fails: the detector needs ĝ about 1 % exact, the data give about 5 %", "失敗: 検出には約 1 % の精度の ĝ が必要、データからは約 5 %")],
      [t("Gave the true symmetries as a loss", "真の対称性を損失として与えた"), t("g0: 550× better ĝ. The symmetry fixes the form of g, the data its size. Weight decay is not the same", "g0 で ĝ が 550 倍改善。対称性が g の形を、データが大きさを決める。weight decay とは別物")],
      [t("False-symmetry control (g = −u³ + εu)", "偽の対称性の対照実験（g = −u³ + εu）"), t("The SVD cannot tell true from false; testing one candidate can → the SVD only proposes", "SVD は真偽を区別できない。1つの候補の検定はできる → SVD は提案だけに使う")],
      [t("Built a loop that proposes and tests candidates", "候補を提案して検定するループを作った"), t("Held-out time test: true vs very wrong symmetries differ by 10× to 1000×", "時間ホールドアウト検定: 真と大きく間違った対称性で 10〜1000 倍の差")],
      [t("Made the candidates exact (learnable coefficients)", "候補を厳密にした（学習可能な係数）"), t("True candidate R 19.4 → 0.042, false 12.7 → 2325", "真の候補 R 19.4 → 0.042、偽 12.7 → 2325")],
      [t("Full evaluation: 288 + 72 chains", "全体の評価: 288 + 72 本"), t("N = 1000: every true symmetry found, 0 false at ε = 0.1. Limit: high noise, small N", "N = 1000: 真の対称性を全て発見、ε = 0.1 の誤採用 0。限界: 強いノイズ・少ないデータ")],
    ], 1.3, 0.74, { numSize: 22, headSize: 15, subSize: 12.5 });
    note(s, t("Last time (11/16): λ = 1 on 36 settings, λ sweep, the gap law, g = 0 data with the oracle, ε runs, learnable ν with g given.",
      "前回（11/16）: λ = 1 の 36 設定、λ の掃引、ギャップの法則、g = 0 データとオラクル、ε 実験、g 既知での ν の学習。"), { x: 0.7, y: 6.6, w: 11.9, h: 0.35 });
  }

  // ---------------------------------------------------------------- 3 learning g and nu
  {
    const s = content(t("① Learning the unknown source ĝ and viscosity ν̂", "① 未知のソース ĝ と粘性 ν の学習"),
      t("Residual uses learned g and nu (nu = exp(rho), from 0.05). Two arms: poly (readable, contains the truth) and MLP (no assumed form). True g never used in training, only for scoring. err_g = RMS(ĝ − g)/RMS(u³) on the visited u values; for g0 it is the size of the spurious ĝ. Prediction was 10–15 % for g: too pessimistic at N = 1000.",
        "残差は学習した g と ν を使う（ν = exp(ρ), 初期値 0.05）。poly（読める、真を含む）と MLP（形を仮定しない）の2種。真の g は学習に使わず評価のみ。err_g = RMS(ĝ − g)/RMS(u³)（解が通る u で）; g0 では余計な ĝ の大きさ。予測は g 誤差 10–15 %: N = 1000 では悲観的すぎた。"));
    txt(s, [math("Δ = u_t + u u_x − ν̂ u_xx − ĝ(u)"), P(t(",  ν̂ = exp(ρ),  ĝ(0) = 0,  λ = 1,  2000 collocation points", "、ν = exp(ρ)、ĝ(0) = 0、λ = 1、選点 2000 点"))], { x: 0.7, y: 1.35, w: 11.9, h: 0.45, fontSize: 15 });
    head(s, t("Two ways to represent ĝ", "ĝ の2つの表し方"), 0.7, 2.0, 5.4);
    table(s, [["", t("form", "形"), t("why", "理由")],
      ["poly", math("c₁u + … + c₅u⁵"), t("readable, contains the truth", "読める、真を含む")],
      ["MLP", math("net(u) − net(0)"), t("no assumed form", "形を仮定しない")]],
      { x: 0.7, y: 2.4, w: 5.4, colW: [0.9, 2.2, 2.3], rowH: 0.42 });
    txt(s, [br(B(t("The true g is never used in training", "真の g は学習に使わず、評価だけに使う"))),
      br(P(t("108 models per arm: g0 / cubic × N 50/200/1000 × noise 1/3 % × 3 data draws × 3 seeds", "各 108 モデル: g0 / cubic × N 50/200/1000 × ノイズ 1/3 % × データ 3 × シード 3"))),
      P(t("err_g = RMS(ĝ − g) / RMS(u³) on the u values the solution visits. For g0 (g = 0): the size of the spurious ĝ", "err_g = RMS(ĝ − g) / RMS(u³)（解が通る u の値で）。g0（g = 0）では余計な ĝ の大きさ"))],
      { x: 0.7, y: 3.85, w: 5.4, h: 2.3, fontSize: 13.5 });
    s.addChart(pres.charts.BAR, [
      { name: "MLP", labels: ["cubic 1000/1%", "cubic 200/3%", "cubic 50/3%", "g0 1000/1%", "g0 50/3%"], values: [0.052, 0.246, 0.351, 0.007, 0.234] },
      { name: "poly", labels: ["cubic 1000/1%", "cubic 200/3%", "cubic 50/3%", "g0 1000/1%", "g0 50/3%"], values: [0.051, 0.217, 0.300, 0.023, 0.266] },
    ], Object.assign({ x: 6.5, y: 1.95, w: 6.1, h: 4.2, barDir: "col", barGrouping: "clustered", chartColors: [TEAL, ACC1],
      showTitle: true, title: t("err_g (median of 9 runs)  ·  data N / noise", "err_g（9 回の中央値）· データ N / ノイズ"),
      showLegend: true, legendPos: "t", showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 9, dataLabelFormatCode: "0.000", dataLabelColor: TX2,
      valAxisMaxVal: 0.4, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0" }, chartText));
    takeaway(s, t("N = 1000, 1 %: ĝ within 5 %, ν within 0.25 %. Degrades smoothly with fewer points and more noise",
      "N = 1000, 1 %: ĝ 誤差 5 %、ν 誤差 0.25 %。点が減りノイズが増えると滑らかに悪化"));
  }

  // ---------------------------------------------------------------- 4 coefficients unreadable
  {
    const s = content(t("① The function is right, the coefficients are not", "① 関数は正しいが、係数は正しくない"),
      t("Cubic poly runs: c3 from −0.97 to −1.22, extra terms 0.2–0.7, yet err_g only 2–8 %. u, u³, u⁵ are nearly collinear on the visited range, so coefficients cancel. The plot is a made-up example. Consequence: report the function error; and ĝ is only reliable inside the visited range.",
        "cubic の poly: c3 は −0.97〜−1.22、余計な項 0.2–0.7 なのに err_g は 2–8 %。解が通る範囲では u, u³, u⁵ がほぼ共線なので係数が打ち消し合う。図は作った例。結論: 関数の誤差で評価する。ĝ は通る範囲の中だけ信頼できる。"));
    s.addImage({ path: fig("collinear"), x: 0.7, y: 1.4, w: 6.6, h: 6.6 * 0.66 });
    note(s, t("Made-up example: two coefficient sets, the same function where u actually goes", "作った例: 係数は違うが、u が実際に通る範囲では同じ関数"), { x: 0.7, y: 5.8, w: 6.6, h: 0.35 });
    head(s, t("Cubic data, poly arm (9 runs, true c₃ = −1)", "cubic データ, poly（9 回、真の c₃ = −1）"), 7.7, 1.45, 4.9);
    table(s, [["", t("learned", "学習結果")], ["c₃", "−0.97 … −1.22"], [t("other cᵢ (size)", "他の cᵢ（大きさ）"), "0.2 – 0.7"], ["err_g", good("2 – 8 %")]],
      { x: 7.7, y: 1.85, w: 4.9, colW: [2.2, 2.7], rowH: 0.42 });
    txt(s, [br(B(t("Why", "理由"))), br(P(t("On |u| < 0.75, u, u³ and u⁵ look alike, so coefficients cancel.", "|u| < 0.75 では u, u³, u⁵ が似ているので、係数が打ち消し合う。"))),
      br(P(t("At |u| = 0.5: −1.2u³ + 0.8u⁵ = −0.125 = −u³, but at |u| = 1: −0.4 instead of −1.", "|u| = 0.5 では −1.2u³ + 0.8u⁵ = −0.125 = −u³、しかし |u| = 1 では −1 ではなく −0.4。"))),
      P(t("The data fix ĝ only where u goes.", "データが決めるのは u が通る所の ĝ だけ。"))],
      { x: 7.7, y: 3.75, w: 4.9, h: 2.4, fontSize: 13.5 });
    takeaway(s, t("Report the function error, not c₃ — and these extra terms will matter for the symmetries (②)",
      "c₃ ではなく関数の誤差で評価する — この余計な項が対称性に効いてくる（②）"));
  }

  // ---------------------------------------------------------------- 5 detection fails
  {
    const s = content(t("② Reading the symmetries off ĝ fails", "② ĝ から対称性を読み取るのは失敗"),
      t("Same SVD as last time, now with learned g, g', nu. With the true g the gap is 14 for every network: the limit is ĝ, not the derivatives. Largest-jump count gives 2 in all 216 runs. Deflated count: cubic not rescued. Calibration on exact −u³ + εu: ε = 0.003 (1.5 % of the cubic term) already drops the gap to 2; learned ĝ breaks scaling like ε 0.02–0.09. Open: actual gaps are 0.6–0.8 lower than this predicts.",
        "前回と同じ SVD、ただし学習した g, g', ν を使う。真の g ならどのネットワークでもギャップ 14: 限界は導関数ではなく ĝ。最大の跳びで数えると 216 回すべて 2。deflated でも cubic は救えない。厳密な −u³ + εu での較正: ε = 0.003（3次項の 1.5 %）でギャップは 2 まで落ちる。学習した ĝ の破れは ε 0.02–0.09 相当。未解明: 実際のギャップはこの予測より 0.6–0.8 低い。"));
    txt(s, [P(t("Same SVD as last time (30 basis fields), with the ", "前回と同じ SVD（基底 30 個）を、")), B(t("learned", "学習した")), P(t(" ĝ, ĝ′, ν̂. With the true g the gap is 14 for every network.", " ĝ, ĝ′, ν で計算。真の g ならどのネットワークでもギャップは 14。"))],
      { x: 0.7, y: 1.35, w: 11.9, h: 0.45, fontSize: 14 });
    head(s, t("Counting the symmetries (216 runs)", "対称性の数え方（216 回）"), 0.7, 2.0, 5.6);
    table(s, [[t("rule / case", "ルール / ケース"), "J_min 0.5", "J_min 1.0"],
      [t("largest jump: all runs", "最大の跳び: 全て"), { text: t("2 (only ∂x, ∂t)", "2（∂x, ∂t のみ）"), options: { colspan: 2, color: RED, bold: true } }],
      [t("deflated: cubic poly (3)", "deflated: cubic poly（3）"), "11/54", "1/54"], [t("deflated: cubic MLP (3)", "deflated: cubic MLP（3）"), "2/54", "0/54"],
      [t("deflated: g0 poly (5)", "deflated: g0 poly（5）"), "5/54", "1/54"], [t("deflated: g0 MLP (5)", "deflated: g0 MLP（5）"), good("30/54"), "14/54"]],
      { x: 0.7, y: 2.4, w: 5.6, colW: [3.0, 1.3, 1.3], rowH: 0.42 });
    note(s, t("Correct runs. Only g0 with the MLP at N = 1000 works (18/18).", "正解の割合。うまくいくのは N = 1000 の g0 MLP だけ（18/18）。"), { x: 0.7, y: 5.1, w: 5.6, h: 0.6 });
    s.addImage({ path: fig("eps_gap"), x: 6.8, y: 1.9, w: 5.8, h: 5.8 * 0.66 });
    note(s, t("Exact equation −u³ + εu: ε = 0.003 (1.5 % of u³) already drops the gap from 14 to 2", "厳密な −u³ + εu: ε = 0.003（u³ の 1.5 %）でギャップは 14 から 2 に落ちる"), { x: 6.8, y: 5.8, w: 5.8, h: 0.4 });
    takeaway(s, t("The detector needs ĝ about 1 % exact — the data give about 5 %. The limit is ĝ, not the derivatives",
      "検出器には約 1 % の精度の ĝ が必要 — データからは約 5 %。限界は導関数ではなく ĝ"));
  }

  // ---------------------------------------------------------------- 6 true symmetry as a loss
  {
    const s = content(t("③ If we knew the symmetry: use it as a loss", "③ 対称性が分かっていれば: 損失として使う"),
      t("Lie condition: pr V(Δ) = λΔ. The leftover S is zero for a true symmetry; we penalise it. Network derivatives detached, so only ĝ (and ν) feel it. Scaling gives S = Σ(k−3)c_k u^k: kills every term except u³. Galilean gives S = −ĝ': forces ĝ = 0. Results N = 200, 3 %. Weight decay as control: pulls c3 toward 0, creates a c1 term and raises ν — not the same thing. At N = 1000 scaling also fixes the size: c3 = −0.993 … −1.004.",
        "Lie の条件: pr V(Δ) = λΔ。真の対称性なら残り S はゼロ。これを罰則にする。ネットワークの導関数は切り離すので、効くのは ĝ（と ν）だけ。スケーリング: S = Σ(k−3)c_k u^k で u³ 以外の項が消える。ガリレイ: S = −ĝ' で ĝ = 0。結果は N = 200, 3 %。対照の weight decay: c3 を 0 へ引き、c1 項を作り ν を上げる — 別物。N = 1000 ではスケーリングで大きさも決まる: c3 = −0.993 … −1.004。"));
    box(s, 0.7, 1.4, 5.9, 0.85, [br(math("L = L_data + λ L_PDE + μ · mean(S²)")), math("S = pr V(Δ) − λΔ"), P(t("   (= 0 for a true symmetry)", "  （真の対称性なら 0）"))], "teal", { fontSize: 14 });
    head(s, t("What S looks like (derived by hand)", "S の形（手で導出）"), 0.7, 2.5, 5.9);
    table(s, [[t("generator", "生成子"), "S", t("effect", "効果")],
      [t("scaling", "スケーリング"), math("Σ (k−3) cₖ uᵏ"), t("only u³ survives", "u³ だけ残る")],
      [t("Galilean", "ガリレイ"), math("−ĝ′"), t("forces ĝ = 0", "ĝ = 0 を強制")]],
      { x: 0.7, y: 2.9, w: 5.9, colW: [1.6, 2.1, 2.2], rowH: 0.42 });
    txt(s, [B(t("Control, weight decay Σcₖ²: ", "対照 weight decay Σcₖ²: ")), P(t("pulls c₃ to 0, creates a c₁u term and raises ν. One value cannot help both cases.", "c₃ を 0 へ引き、c₁u 項を作り ν を上げる。1つの値で両方は改善できない。"))],
      { x: 0.7, y: 4.35, w: 5.9, h: 0.9, fontSize: 13.5 });
    note(s, t("Network derivatives are detached in L_sym: only ĝ (and ν̂) feel it. Poly arm, N = 200, 3 %, 9 runs.", "L_sym ではネットワークの導関数を切り離す: 効くのは ĝ（と ν）だけ。poly, N = 200, 3 %, 9 回。"), { x: 0.7, y: 5.35, w: 5.9, h: 0.7 });
    s.addChart(pres.charts.BAR, [
      { name: t("no symmetry", "対称性なし"), labels: ["cubic", "g0"], values: [0.217, 0.165] },
      { name: t("true symmetry, μ = 1", "真の対称性, μ = 1"), labels: ["cubic", "g0"], values: [0.156, 0.0003] },
      { name: "weight decay 1e-4", labels: ["cubic", "g0"], values: [0.626, 0.060] },
    ], Object.assign({ x: 7.0, y: 1.35, w: 5.6, h: 4.8, barDir: "col", barGrouping: "clustered", chartColors: [MUTE, TEAL, ORANGE],
      showTitle: true, title: t("err_g, N = 200, 3 % (log scale)", "err_g, N = 200, 3 %（対数）"), valAxisLogScaleBase: 10, valAxisMinVal: 0.0001, valAxisMaxVal: 1, valAxisCrossesAt: 0.0001, valAxisLabelFormatCode: "0.0###",
      showLegend: true, legendPos: "t", showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 9, dataLabelFormatCode: "0.0000", dataLabelColor: TX2 }, chartText));
    takeaway(s, t("g0: 550× better. Cubic: the symmetry fixes the form of g, the data its size (N = 1000: c₃ = −0.993 … −1.004)",
      "g0: 550 倍改善。cubic: 対称性が g の形を、データが大きさを決める（N = 1000: c₃ = −0.993 … −1.004）"));
  }

  // ---------------------------------------------------------------- 7 eps control
  {
    const s = content(t("④ Can the detector tell true from false?", "④ 検出器は真と偽を区別できるか？"),
      t("New data g = −u³ + εu: scaling is broken (15 % and 50 % of the cubic term). Same observation points and noise as cubic, so each run has a twin. Left: the SVD gap is the same for true and false — earlier detections were not evidence. Right: ε_eff, a test of ONE candidate, recovers ε = 0.1 almost exactly. ε = 0.03 sits at the floor (~0.03) that stage 1 itself creates. So: the SVD only proposes; each candidate gets its own test.",
        "新しいデータ g = −u³ + εu: スケーリングが破れている（3次項の 15 % と 50 %）。観測点とノイズは cubic と同じなので、各実験に双子がある。左: SVD ギャップは真と偽で同じ — 以前の検出は証拠にならない。右: 1つの候補の検定 ε_eff は ε = 0.1 をほぼ正確に復元。ε = 0.03 は学習自体が作る下限（約 0.03）にある。だから SVD は提案だけ、各候補は別に検定する。"));
    txt(s, [P(t("New data ", "新しいデータ ")), math("g = −u³ + εu"), P(t(": scaling is broken (ε = 0.03 ≈ 15 %, 0.1 ≈ 50 % of the cubic term). Same points and noise as cubic → every run has a twin. 144 models.",
      ": スケーリングが破れている（ε = 0.03 は3次項の約 15 %、0.1 は約 50 %）。観測点とノイズは cubic と同じ → 各実験に双子がある。144 モデル。"))],
      { x: 0.7, y: 1.35, w: 11.9, h: 0.65, fontSize: 14 });
    s.addImage({ path: fig("eps_control"), x: 1.15, y: 2.05, w: 11.0, h: 11.0 * 0.38 });
    takeaway(s, t("Counting from the spectrum: no.  Testing one candidate (ε_eff): yes  →  the SVD only proposes",
      "スペクトルから数える: できない。 1つの候補を検定（ε_eff）: できる  →  SVD は提案だけに使う"));
  }

  // ---------------------------------------------------------------- 8 testing a candidate
  {
    const s = content(t("⑤ Testing a candidate: predict unseen time", "⑤ 候補の検定: 見ていない時間を予測"),
      t("Train on t ≤ 1.5, hold out t > 1.5. A wrong symmetry makes a wrong equation: it can fit the window but drifts when extrapolating in time. R = held-out error with the candidate / baseline. Pilot: N = 1000, cubic, true = scaling, false = Galilean. Separation 10× at 1 % and 1000× noise-free. Two fixes for noise-free data: best of 2 baseline seeds, and test each candidate alone against the baseline (comparing step by step rejected true ones).",
        "t ≤ 1.5 で学習し、t > 1.5 を残す。間違った対称性は間違った方程式を作る: 窓の中は合っても時間外挿でずれる。R = 候補ありのホールドアウト誤差 / 基準。パイロット: N = 1000, cubic, 真 = スケーリング, 偽 = ガリレイ。1 % で 10 倍、ノイズなしで 1000 倍の差。ノイズなしの対策2つ: 基準は2シードの良い方、各候補は単独で基準と比べる（1段ずつ比べると真の候補を棄却した）。"));
    s.addShape(pres.shapes.RECTANGLE, { x: 0.7, y: 1.45, w: 4.0, h: 0.45, fill: { color: BOXF }, line: { color: ACC2, width: 0.75 } });
    s.addShape(pres.shapes.RECTANGLE, { x: 4.7, y: 1.45, w: 1.6, h: 0.45, fill: { color: WARNF }, line: { color: ORANGE, width: 0.75 } });
    txt(s, t("train  t ≤ 1.5", "学習  t ≤ 1.5"), { x: 0.7, y: 1.45, w: 4.0, h: 0.45, fontSize: 13, color: ACC1, bold: true, align: "center", valign: "middle" });
    txt(s, t("held out", "検証用"), { x: 4.7, y: 1.45, w: 1.6, h: 0.45, fontSize: 13, color: ORANGE, bold: true, align: "center", valign: "middle" });
    txt(s, [math("t")], { x: 6.4, y: 1.5, w: 0.3, h: 0.4, fontSize: 15, color: TX2 });
    txt(s, [br(B(t("Why time", "時間で分ける理由"))), P(t("A wrong symmetry gives a wrong equation. It can still fit the training window, but its error builds up when extrapolating in time.",
      "間違った対称性は間違った方程式を作る。学習の窓には合っても、時間外挿で誤差が積み上がる。"))], { x: 0.7, y: 2.1, w: 5.9, h: 1.2, fontSize: 13.5 });
    box(s, 0.7, 3.4, 5.9, 0.9, [br(math("R = E_candidate / E_baseline")), B(t("accept if R ≤ 1 + δ,  δ = 0.1", "R ≤ 1 + δ なら採用,  δ = 0.1"), { color: ACC1 })], "teal");
    txt(s, [br(B(t("Fixes for noise-free data", "ノイズなしデータへの対策"))),
      { text: t("baseline: 2 seeds, keep the better (seed-to-seed factor 0.08–3.3)", "基準: 2シードの良い方（シード間で 0.08〜3.3 倍）"), options: { bullet: true, breakLine: true } },
      { text: t("each candidate tested alone against the baseline (step by step rejected 4 of 6 true steps)", "各候補を単独で基準と比べる（1段ずつだと真の 6 段中 4 段を棄却）"), options: { bullet: true } }],
      { x: 0.7, y: 4.5, w: 5.9, h: 1.65, fontSize: 13.5 });
    head(s, t("δ pilot: cubic, N = 1000 (poly + MLP), R", "δ パイロット: cubic, N = 1000（poly + MLP）、R"), 7.0, 1.45, 5.6);
    table(s, [["", t("1 % noise", "ノイズ 1 %"), t("noise-free", "ノイズなし")],
      [t("2nd baseline seed", "基準の別シード"), "0.995 – 1.024", "0.08 – 3.27"],
      [t("scaling (true)", "スケーリング（真）"), good("0.93 – 1.00"), good("0.05 – 0.17")],
      [t("Galilean (false)", "ガリレイ（偽）"), bad("11 – 12"), bad("690 – 2950")]],
      { x: 7.0, y: 1.85, w: 5.6, colW: [2.2, 1.7, 1.7], rowH: 0.45 });
    note(s, t("With the false symmetry ĝ → 0 and ν̂ rises to 0.114–0.122: it fits t ≤ 1.5 and fails after. Scaling at N = 1000 also gives c₃ = −0.993 … −1.004.",
      "偽の対称性では ĝ → 0、ν は 0.114–0.122 に上がる: t ≤ 1.5 は合うがその後で外れる。N = 1000 のスケーリングでは c₃ = −0.993 … −1.004。"), { x: 7.0, y: 3.9, w: 5.6, h: 1.0 });
    takeaway(s, t("The held-out time test separates true from very wrong symmetries by 10× to 1000×",
      "時間ホールドアウト検定は真と大きく間違った対称性を 10〜1000 倍の差で分ける"));
  }

  // ---------------------------------------------------------------- 9 the loop
  {
    const s = content(t("⑤ The loop: propose, refine, test, repeat", "⑤ ループ: 提案・補正・検定・繰り返し"),
      t("Baseline (2 seeds). SVD of its learned equation gives candidates (minus ∂x, ∂t and accepted ones). Each is refined and trained alone with the symmetry loss, accepted if R ≤ 1.1. Stop after 2 rejections or 5 candidates. Then train with all accepted ones together and run the SVD again on that model (max 2 passes): a better ĝ can reveal more. Alignment check: the true symmetry is within the first 3 candidates in most runs but 5–30° off.",
        "基準モデル（2シード）。その学習した方程式の SVD から候補（∂x, ∂t と採用済みを除く）。各候補を補正し、対称性損失で単独に学習、R ≤ 1.1 なら採用。2回棄却か5候補で終了。次に採用したものを全部入れて学習し、そのモデルで再び SVD（最大2周）: ĝ が良くなると新しい対称性が見えることがある。整列チェック: 真の対称性はほとんどの場合最初の3候補に入るが、5–30° ずれている。"));
    const boxes = [
      [t("1  Baseline", "1  基準"), t("PINN with learned ĝ, ν̂; 2 seeds, keep the better", "ĝ, ν を学習する PINN。2シードの良い方")],
      [t("2  Propose", "2  提案"), t("SVD of the symmetry condition A v = 0", "対称性条件 A v = 0 の SVD")],
      [t("3  Refine", "3  補正"), t("clean small entries, learn the coefficients (⑥)", "小さい成分を除き、係数を学習（⑥）")],
      [t("4  Test alone", "4  単独で検定"), t("held-out R ≤ 1.1 ? accept / reject", "ホールドアウト R ≤ 1.1 ? 採用 / 棄却")],
      [t("5  Combine", "5  統合"), t("train with all accepted → new ĝ, ν̂", "採用した全てで学習 → 新しい ĝ, ν")],
    ];
    const bw = 2.1, gap = 0.35, y0 = 1.5, bh = 1.55;
    boxes.forEach(([h, b], i) => {
      const x = 0.7 + i * (bw + gap);
      const hl = i === 2 || i === 3;
      s.addShape(pres.shapes.RECTANGLE, { x, y: y0, w: bw, h: bh, fill: { color: hl ? BOXF : "FFFFFF" }, line: { color: hl ? ACC2 : TX2, width: 0.75 } });
      txt(s, [br(B(h, { fontSize: 15, color: hl ? ACC1 : TX1 })), P(b, { fontSize: 12.5, color: TX2 })], { x: x + 0.12, y: y0 + 0.12, w: bw - 0.24, h: bh - 0.2, align: "center" });
      if (i < 4) s.addShape(pres.shapes.LINE, { x: x + bw + 0.04, y: y0 + bh / 2, w: gap - 0.08, h: 0, line: { color: TX1, width: 1.25, endArrowType: "triangle" } });
    });
    const x2 = 0.7 + 1 * (bw + gap) + bw / 2, x5 = 0.7 + 4 * (bw + gap) + bw / 2, yb = y0 + bh, yr = 3.45;
    s.addShape(pres.shapes.LINE, { x: x5, y: yb, w: 0, h: yr - yb, line: { color: ACC2, width: 1.25, dashType: "dash" } });
    s.addShape(pres.shapes.LINE, { x: x2, y: yr, w: x5 - x2, h: 0, line: { color: ACC2, width: 1.25, dashType: "dash" } });
    s.addShape(pres.shapes.LINE, { x: x2, y: yb + 0.03, w: 0, h: yr - yb - 0.03, flipV: true, line: { color: ACC2, width: 1.25, dashType: "dash", endArrowType: "triangle" } });
    txt(s, t("next pass: SVD of the new model (max 2) — a better ĝ can reveal more", "次の周: 新しいモデルの SVD（最大2周）— ĝ が良くなると新しい対称性が見える"), { x: x2 + 0.3, y: yr + 0.07, w: 7.5, h: 0.35, fontSize: 12.5, color: ACC2, italic: true });
    head(s, t("Are the proposals good? (alignment check)", "提案は良いか？（整列チェック）"), 0.7, 4.15, 6.0);
    txt(s, [P(t("The true symmetry is within the first 3 candidates in most runs — ", "真の対称性はほとんどの場合最初の3候補に入る — ")), B(t("but 5–30° off.", "ただし 5–30° ずれる。"), { color: RED }),
      P(t(" For g0, Galilean and projective come out mixed: fine, any combination of symmetries is a symmetry.", " g0 ではガリレイと射影変換が混ざって出る: 対称性の線形結合も対称性なので問題ない。"))],
      { x: 0.7, y: 4.55, w: 6.0, h: 1.6, fontSize: 13.5 });
    head(s, t("Fixed before the runs", "実行前に固定"), 7.1, 4.15, 5.5);
    table(s, [[t("parameter", "パラメータ"), t("value", "値")], ["δ,  μ", "0.1,  1"], [t("max rejections / candidates / passes", "棄却 / 候補 / 周 の上限"), "2 / 5 / 2"], [t("trainings", "学習"), t("from scratch, same seed and split", "最初から、同じシードと分割")]],
      { x: 7.1, y: 4.55, w: 5.5, colW: [2.9, 2.6], rowH: 0.36, fontSize: 12 });
    takeaway(s, t("The SVD proposes, the held-out data decide — the true symmetry is never used", "SVD が提案し、ホールドアウトデータが決める — 真の対称性は使わない"));
  }

  // ---------------------------------------------------------------- 10 first run: true rejected
  {
    const s = content(t("⑥ First run: the true symmetry was rejected", "⑥ 最初の実行: 真の対称性が棄却された"),
      t("Candidate 1 was close to scaling (4–15° off) but rejected in 5 of 6 cubic chains. R grows with the distance from scaling whether scaling is true or not: true up to 19.4, false from 12.7 — no threshold separates them. Reason: a scaling a x∂x + b t∂t + c u∂u is a symmetry only if b = 2a and c = −a, fixed by u_t, u u_x, ν u_xx for any g. With c = −1.04a no g works, so the loss bends ĝ. Cleaning fixed the direction (res 0.01) but not the 4 % ratio error: still R 2.4.",
        "候補1はスケーリングに近い（4–15° ずれ）が、cubic の 6 本中 5 本で棄却。R はスケーリングからの距離とともに増える、真でも偽でも: 真は最大 19.4、偽は 12.7 から — しきい値で分けられない。理由: a x∂x + b t∂t + c u∂u が対称性になるのは b = 2a, c = −a のときだけで、これは g によらず u_t, u u_x, ν u_xx が決める。c = −1.04a ではどんな g でもだめなので、損失が ĝ を曲げる。クリーニングで方向は直ったが（res 0.01）比の 4 % の誤差は残り、R は 2.4。"));
    s.addImage({ path: fig("res_R"), x: 0.7, y: 1.4, w: 6.2, h: 6.2 * 0.69 });
    note(s, t("Noise-free, first candidate of each chain, uncleaned. Overlap: true up to 19.4, false from 12.7.", "ノイズなし、各チェーンの最初の候補、クリーニングなし。重なり: 真は最大 19.4、偽は 12.7 から。"), { x: 0.7, y: 5.75, w: 6.2, h: 0.45 });
    head(s, t("Accepted symmetries in the first run", "最初の実行で採用された数"), 7.3, 1.45, 5.3);
    table(s, [["", t("expected", "期待"), t("noise-free", "ノイズなし"), "1 %"], ["cubic", "1", bad("0, 0, 0"), bad("0, 0, 1")], ["g0", "≤ 3", "1, 1, 1", "2, 3, 3"], ["ε 0.1", "0", "0, 0, 0", "0, 0, 0"]],
      { x: 7.3, y: 1.85, w: 5.3, colW: [1.1, 1.1, 1.6, 1.5], rowH: 0.4 });
    box(s, 7.3, 3.6, 5.3, 1.05, [br(B(t("Symmetries are all or nothing", "対称性は全か無か"))), math("a x∂ₓ + b t∂ₜ + c u∂ᵤ"), P(t("  only if  b = 2a, c = −a  (for any g)", "  は  b = 2a, c = −a  のときだけ（g によらない）"))], "teal", { fontSize: 13.5 });
    txt(s, [br(B(t("First fix: cleaning", "最初の対策: クリーニング"))), P(t("Drop entries < 10 % of the largest: direction fixed (res 0.01), but the ratio is still 4 % off → R 2.4, still rejected.",
      "最大の 10 % 未満の成分を除く: 方向は直った（res 0.01）が、比は 4 % ずれたまま → R 2.4、まだ棄却。"))], { x: 7.3, y: 4.8, w: 5.3, h: 1.35, fontSize: 13.5 });
    takeaway(s, t("The test is right — the candidates are not exact enough", "検定は正しい — 候補が十分に正確でない"));
  }

  // ---------------------------------------------------------------- 11 making candidates exact
  {
    const s = content(t("⑥ Making the candidates exact", "⑥ 候補を厳密にする"),
      t("Three steps. Cleaning fixes the support. Sparsifying rotation (LieNLSD, Hu, Li, Lin, ICML 2025): rotate within the first candidates to make them sparse — separates mixtures. Learnable coefficients: keep the support, train the non-zero values with the model; the PDE terms then force exact ratios. No truth leakage: only the SVD support, data and PDE are used. Result: true candidate R 19.4 → 0.042, false 12.7 → 2325. Clean beat sparse in the full runs, so sparse was dropped.",
        "3段階。クリーニングで台（どの成分か）を決める。スパース化回転（LieNLSD, Hu, Li, Lin, ICML 2025）: 最初の候補の中で回転して疎にする — 混合を分ける。学習可能な係数: 台は固定し、非ゼロの値をモデルと一緒に学習。PDE の項が正確な比を強制する。真の答えの漏れなし: 使うのは SVD の台、データ、PDE だけ。結果: 真の候補 R 19.4 → 0.042、偽 12.7 → 2325。全体の実験ではクリーニングの方が良く、スパース化はやめた。"));
    numbered(s, [
      [t("Clean", "クリーニング"), t("drop entries < 10 % of the largest → which basis fields", "最大の 10 % 未満を除く → どの基底か")],
      [t("Sparsify (LieNLSD, ICML 2025)", "スパース化（LieNLSD, ICML 2025）"), t("rotate the first candidates to be sparse — tested, no gain here, dropped", "最初の候補を回転して疎に — 試したが効果なし、やめた")],
      [t("Learn the coefficients", "係数を学習"), t("support fixed, non-zero values trained with the model; the PDE terms force b = 2a, c = −a", "台は固定、非ゼロの値をモデルと学習。PDE の項が b = 2a, c = −a を強制")],
    ], 1.4, 0.95, { w: 5.3, headSize: 15, subSize: 12.5 });
    box(s, 0.7, 4.4, 6.1, 1.0, [br(B(t("No truth leakage", "真の答えの漏れはない"))), P(t("only the SVD support, the data and the PDE are used; the true generator is only used to score afterwards", "使うのは SVD の台、データ、PDE だけ。真の生成子は後の評価だけに使う"), { fontSize: 12.5 })], "teal", { fontSize: 13.5 });
    note(s, t("Drift guard: reject if the trained vector moved > 10° (a replacement, not a correction). ⑦ shows it is better without.", "ドリフト制限: 学習後に 10° 以上動いたら棄却（修正ではなく置き換え）。⑦ で、ない方が良いと分かった。"), { x: 0.7, y: 5.55, w: 6.1, h: 0.6 });
    s.addImage({ path: fig("before_after"), x: 7.2, y: 1.4, w: 5.4, h: 5.4 * 0.80 });
    takeaway(s, t("Refining removes the overlap: true → exact and fits (R 0.042); false → exact scaling that cannot fit (R 2325)",
      "補正で重なりが消える: 真 → 厳密になり合う（R 0.042）。偽 → 厳密なスケーリングで合わない（R 2325）"));
  }

  // ---------------------------------------------------------------- 12 results
  {
    const s = content(t("⑦ Full results: N = 1000 and 200", "⑦ 全体の結果: N = 1000 と 200"),
      t("288 chains on ubuntu (tiers 1–4: poly and MLP, N 1000/200, noise 0/1/3 %, 3 draws each), learnable coefficients, 10° drift limit. Each x/9 = 3 noise levels × 3 draws. ε = 0.1 never accepted in 72 chains. ĝ: g0 → about 1e-4 everywhere; cubic poly N 1000: 0.023 → 0.002 noise-free. Pass 2 often completes g0. Without the drift limit (desktop, N = 1000): every true symmetry found, still no ε = 0.1. N = 50 still running.",
        "ubuntu で 288 本（tier 1–4: poly と MLP, N 1000/200, ノイズ 0/1/3 %, 各3つのデータ）、学習可能な係数、ドリフト制限 10°。x/9 = ノイズ3水準 × データ3つ。ε = 0.1 は 72 本で一度も採用なし。ĝ: g0 はどこでも約 1e-4、cubic poly N 1000 はノイズなしで 0.023 → 0.002。2周目で g0 が揃うことが多い。ドリフト制限なし（デスクトップ, N = 1000）: 真の対称性を全部見つけ、ε = 0.1 は依然ゼロ。N = 50 は実行中。"));
    head(s, t("With the 10° drift limit (clean + learnable, 288 chains)", "ドリフト制限 10° あり（クリーニング + 学習、288 本）"), 0.7, 1.4, 7.4);
    table(s, [["N", t("arm", "種類"), t("cubic found", "cubic 発見"), t("g0: all 3", "g0: 3つ全て"), t("ε 0.1 false", "ε 0.1 誤採用"), t("ε 0.03", "ε 0.03")],
      ["1000", "poly", "8/9", "7/9", good("0/9"), "2/9 (3 %)"],
      ["1000", "MLP", "6/9", good("9/9"), good("0/9"), "1/9 (3 %)"],
      ["200", "poly", "7/9", "6/9", good("0/9"), "1/9 (3 %)"],
      ["200", "MLP", "3/9", good("9/9"), good("0/9"), "2/9 (3 %)"]],
      { x: 0.7, y: 1.8, w: 7.4, colW: [0.8, 0.9, 1.4, 1.4, 1.5, 1.4], rowH: 0.42 });
    note(s, t("x/9 = 3 noise levels (0, 1, 3 %) × 3 data draws. N = 50 still running.", "x/9 = ノイズ3水準（0, 1, 3 %）× データ3つ。N = 50 は実行中。"), { x: 0.7, y: 4.0, w: 7.4, h: 0.35 });
    txt(s, [B("ĝ: "), P(t("g0 → about 1e-4 everywhere (N 200, 3 %: 0.145 → 0.0001); cubic poly N 1000: 0.023 → 0.002 (noise-free), 0.068 → 0.022 (3 %). ", "g0 はどこでも約 1e-4（N 200, 3 %: 0.145 → 0.0001）、cubic poly N 1000: 0.023 → 0.002（ノイズなし）、0.068 → 0.022（3 %）。")),
      B(t("Pass 2 ", "2周目")), P(t("often completes g0 (1/3 → 3/3).", "で g0 が揃うことが多い（1/3 → 3/3）。"))], { x: 0.7, y: 4.5, w: 7.4, h: 1.6, fontSize: 13.5 });
    head(s, t("Drift limit off (N = 1000)", "ドリフト制限なし（N = 1000）"), 8.5, 1.4, 4.1);
    table(s, [["", "10°", t("off", "なし")], ["cubic", "14/18", good("18/18")], ["g0", "16/18", good("18/18")], ["ε 0.1", "0/18", good("0/18")], ["ε 0.03", "3/18", "4/18"]],
      { x: 8.5, y: 1.8, w: 4.1, colW: [1.3, 1.4, 1.4], rowH: 0.42 });
    txt(s, [B(t("Every miss was a drift rejection", "見逃しは全てドリフトによる棄却")), P(t(" → drop the limit. Baselines retrained on that machine: compare counts, not errors.", " → 制限をやめる。基準はそのマシンで学習し直したので、比べるのは数だけ。"))],
      { x: 8.5, y: 4.0, w: 4.1, h: 1.5, fontSize: 13.5 });
    takeaway(s, t("N = 1000: every true symmetry found, nothing false at ε = 0.1 (0/72); ĝ about 10× better",
      "N = 1000: 真の対称性を全て発見、ε = 0.1 の誤採用なし（0/72）; ĝ は約 10 倍改善"));
  }

  // ---------------------------------------------------------------- 13 noise limit + paired test
  {
    const s = content(t("⑦ Where it breaks: high noise, small N", "⑦ 限界: 強いノイズ、少ないデータ"),
      t("Example cubic_e003, N 200, 3 %: accepts scaling (R 1.067) then a mixture (R 1.100); together ĝ ≈ 0 and ν error 1.2 → 6.9 %. Reason: E = noise variance + model error, so when noise dominates R → 1 for every model. Fix: compare the two models point by point; the noise variance cancels in the mean difference. One-sided t-test, reject if p < 0.05. At N 1000 it catches every false acceptance and loses almost no true one. At N 200 it catches nothing: about 52 late-time held-out points don't contain the information. This rule was chosen after seeing results — needs confirmation in real runs.",
        "例 cubic_e003, N 200, 3 %: スケーリング（R 1.067）、次に混合（R 1.100）を採用。合わせると ĝ ≈ 0、ν 誤差 1.2 → 6.9 %。理由: E = ノイズの分散 + モデル誤差なので、ノイズが支配的だとどのモデルでも R → 1。対策: 2つのモデルを点ごとに比べる。平均の差ではノイズの分散が消える。片側 t 検定、p < 0.05 なら棄却。N 1000 では誤採用を全て捕まえ、真はほぼ失わない。N 200 では何も捕まえない: 遅い時間の約 52 点には情報がない。このルールは結果を見た後に決めたので、実際の実行で確認が必要。"));
    box(s, 0.7, 1.4, 6.0, 1.45, [br(B(t("Failure (cubic_e003, N 200, 3 %)", "失敗例（cubic_e003, N 200, 3 %）"))),
      br(P(t("accepts scaling (R 1.067), then a mixture (R 1.100) → ĝ ≈ 0, ν error 1.2 → 6.9 %", "スケーリング（R 1.067）、次に混合（R 1.100）を採用 → ĝ ≈ 0、ν 誤差 1.2 → 6.9 %"), { fontSize: 13 })),
      math("E = σ² + model error  →  R → 1", { fontSize: 13 }), P(t("  for every model", "  （どのモデルでも）"), { fontSize: 13 })], "warn", { fontSize: 14 });
    head(s, t("Fix: a paired test on the held-out points", "対策: ホールドアウト点での対応のある検定"), 0.7, 3.05, 6.0);
    txt(s, [br(math("dᵢ = (u_cand − u_obs)² − (u_base − u_obs)²")),
      br(P(t("The noise variance cancels in mean(d).", "mean(d) ではノイズの分散が消える。"))),
      P(t("One-sided t-test: reject if the candidate is significantly worse (p < 0.05). Block bootstrap as a check.", "片側 t 検定: 候補が有意に悪ければ棄却（p < 0.05）。ブロック・ブートストラップで確認。"))],
      { x: 0.7, y: 3.45, w: 6.0, h: 1.7, fontSize: 13.5 });
    note(s, t("Re-evaluated offline from the logs, candidate level. Chosen after seeing results: to confirm in real runs.", "ログからオフラインで再評価（候補単位）。結果を見た後に決めたので、実際の実行で要確認。"), { x: 0.7, y: 5.25, w: 6.0, h: 0.7 });
    head(s, t("Paired test on the logged candidates", "記録した候補での対応のある検定"), 7.1, 1.4, 5.5);
    table(s, [["", t("true lost", "真を失う"), t("false caught", "偽を検出"), t("false acc. caught", "誤採用を検出")],
      ["N 1000", good("0/205"), good("12/12"), good("5/5")],
      [t("N 1000, no drift", "N 1000, 制限なし"), good("1/102"), good("8/8"), good("4/4")],
      ["N 200", "8/199", bad("0/15"), bad("0/8")]],
      { x: 7.1, y: 1.8, w: 5.5, colW: [1.8, 1.1, 1.2, 1.4], rowH: 0.45, fontSize: 12.5 });
    txt(s, [B("N 200: "), P(t("only about 52 late-time held-out points per draw — the information is not in the data → change the split, not the test.",
      "データごとに遅い時間の約 52 点だけ — 情報がデータにない → 検定ではなく分割を変える。"))], { x: 7.1, y: 3.85, w: 5.5, h: 1.3, fontSize: 13.5 });
    takeaway(s, t("Proposed rule: R ≤ 1.1  AND  paired p ≥ 0.05  AND  not a duplicate;  no drift limit",
      "提案するルール: R ≤ 1.1  かつ  対応検定 p ≥ 0.05  かつ  重複なし;  ドリフト制限なし"));
  }

  // ---------------------------------------------------------------- 14 where we stand + next steps
  {
    const s = content(t("Where we stand and next steps", "現状と次のステップ"),
      t("Summary on the left. Next steps in order: clean rewrite with the rules as options; confirm the frozen rule on new initial conditions; new equations (reaction-diffusion without u u_x tests whether refinement still finds exact ratios; Fisher-KPP has no non-trivial symmetry, so the loop should accept nothing); small fixes; PINN-SR comparison, ideally with and without our symmetry loss.",
        "左に現状のまとめ。次のステップの順番: ルールをオプションにした整理版の書き直し; 固定したルールを新しい初期条件で確認; 新しい方程式（u u_x のない反応拡散では補正で正確な比が出るか; Fisher-KPP には自明でない対称性がないので何も採用しないはず）; 小さな修正; PINN-SR との比較（できれば我々の対称性損失あり・なし）。"));
    head(s, t("Where we stand", "現状"), 0.7, 1.4, 5.6);
    const stand = [
      [ACC1, "✓", t("ĝ and ν̂ learned from data: 5 % / 0.25 % at N = 1000", "ĝ と ν をデータから学習: N = 1000 で 5 % / 0.25 %")],
      [RED, "✗", t("Reading the symmetries off ĝ fails — needs ~1 % accuracy", "ĝ から対称性を読むのは失敗 — 約 1 % の精度が必要")],
      [ACC1, "✓", t("Propose → refine → test: all true found, 0 false at ε = 0.1 (N = 1000)", "提案 → 補正 → 検定: 真を全て発見、ε = 0.1 の誤採用 0（N = 1000）")],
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
    takeaway(s, t("Goal: show the loop works on equations it was not tuned on", "目標: 調整に使っていない方程式でもループが働くことを示す"));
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

  // ---------------------------------------------------------------- 16 backup: loop with the proposed rule
  {
    const s = content(t("Backup: the loop with the proposed rule", "補足: 提案する採用ルールでのループ"),
      t("Proposed: paired t-test and duplicate check added, drift limit removed. The paired test was so far applied offline only, to the logged candidates (not yet run inside the loop).",
        "提案: 対応のある t 検定と重複チェックを追加し、ドリフト制限をなくす。対応のある検定はまだ記録した候補にオフラインで適用しただけ（ループ内ではまだ実行していない）。"));
    s.addImage({ path: path.join(DIR, "fig", `loop_v3_${LANG}.png`), x: 0.7, y: 1.4, w: 11.9, h: 11.9 * 1518 / 2985 });
  }

  // ---------------------------------------------------------------- 17 backup: loop as run
  {
    const s = content(t("Backup: the loop as run in tiers 1–4", "補足: tier 1–4 で使ったループ"),
      t("Detailed loop as run, including the 10° drift limit that the results now suggest dropping.", "実行した版の詳細。結果からやめることを提案しているドリフト制限 10° も含む。"));
    s.addImage({ path: path.join(DIR, "..", "..", "figures", "symmetry_loop_v2.png"), x: 0.7, y: 1.4, w: 11.9, h: 11.9 * 1518 / 2985 });
  }

  return pres;
}

(async () => {
  for (const LANG of ["en", "jp"]) {
    const pres = build(LANG);
    const file = path.join(DIR, `progress_2026-11-30_${LANG}.pptx`);
    await pres.writeFile({ fileName: file });
    if (SKILL) {
      const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));
      await applyTheme(file, { name: "Weekly report", headFontFace: FONT, bodyFontFace: FONT,
        colors: { dk1: TX1, lt1: "FFFFFF", dk2: TX2, lt2: "F4F5F7", accent1: ACC1, accent2: ACC2, accent3: RULE, accent4: BOXF, accent5: MUTE, accent6: TEAL, hlink: ACC2, folHlink: ACC1 } });
    }
    console.log("wrote", file);
  }
})();
