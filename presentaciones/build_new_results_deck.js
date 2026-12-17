// Deck: new results (upwelling cores, OISST, Chl × SST, core detections, airport wind).
// Every number comes from new_results/data.json, written by collect_new_results.py
// from the CSV outputs of notebooks 17, 18 and 19; figures are the notebook PNGs.
// Usage (from presentaciones/): NODE_PATH=<node_modules> node build_new_results_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { imageSize } = require("./imgsize");
const { applyTheme } = require("/home/mgg/.claude/remote/plugins/ba4e1350/a1f44bfdd2b3335f/skills/pptx/scripts/apply_theme.js");

const ROOT = "/home/mgg/CHL_Analysis_EBUS";
const FIG = path.join(ROOT, "figures", "P95");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "new_results", "data.json"), "utf8"));
const OUT = path.join(__dirname, "new_results", "nuevos_resultados_nucleos_sst_viento.pptx");

const THEME = {
  name: "Canary upwelling cores",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2631", lt1: "FFFFFF", dk2: "0E2F3D", lt2: "EAF2F1",
    accent1: "1F7A8C", accent2: "3BB273", accent3: "C8553D",
    accent4: "F4A259", accent5: "5C6B73", accent6: "BFD7EA",
    hlink: "1F7A8C", folHlink: "5C6B73",
  },
};
const RC = { C0: "D62728", C1: "1F77B4", C2: "2CA02C" };   // regime colours as in notebook 17
const RNAME = { "C0 south spring": "C0 sur primavera", "C1 south winter": "C1 sur invierno",
  "C2 north permanent": "C2 norte permanente" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Núcleos de afloramiento: clorofila, SST y viento";
pres.author = "Oceanografía Física, ULPGC";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "TITLE", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.7, w: 11.7, h: 2.0,
      fontFace: THEME.headFontFace, fontSize: 42, bold: true, color: C.background1, valign: "bottom", align: "left" },
      text: "Title" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.95, w: 11.7, h: 2.2,
      fontFace: THEME.bodyFontFace, fontSize: 20, color: C.accent6, valign: "top", align: "left" }, text: "Subtitle" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 12.3, h: 0.85,
      fontFace: THEME.headFontFace, fontSize: 28, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 },
      text: "Title" } },
    { text: { text: "Canary EBUS · núcleos de afloramiento · P95 · MODIS-Aqua 2003–2024",
      options: { x: 0.5, y: 7.05, w: 6, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 7.05, w: 0.55, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent5, align: "right" },
});
pres.defineSlideMaster({
  title: "CLOSING", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.5, w: 11.7, h: 1.0,
      fontFace: THEME.headFontFace, fontSize: 34, bold: true, color: C.background1, valign: "bottom", align: "left" },
      text: "Title" } },
  ],
  slideNumber: { x: 12.3, y: 7.05, w: 0.55, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent6, align: "right" },
});

// ---------------- helpers ----------------
let objN = 0;
const nm = (p) => `${p}_${++objN}`;
const sgn = (v, d = 1) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
const f = (v, d = 2) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
const pf = (p) => (p < 0.001 ? "<0.001" : p.toFixed(3));
const pct = (v, d = 0) => v.toFixed(d) + " %";
const rcode = (r) => r.slice(0, 2);

function fitImage(slide, file, box, alt) {
  const { width, height } = imageSize(file);
  const r = width / height;
  let w = box.w, h = box.w / r;
  if (h > box.h) { h = box.h; w = box.h * r; }
  const x = box.align === "left" ? box.x : box.x + (box.w - w) / 2;
  slide.addImage({ path: file, x, y: box.y + (box.h - h) / 2, w, h, altText: alt, objectName: nm("fig") });
  return { x, w, h };
}
function textBox(slide, runs, opts) {
  slide.addText(runs, Object.assign({ isTextBox: true, fontFace: THEME.bodyFontFace, color: C.text1,
    valign: "top", margin: 0.06, objectName: nm("txt") }, opts));
}
function card(slide, x, y, w, h, fill = C.background2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: fill },
    line: { color: fill, width: 0 }, objectName: nm("card") });
}
function content(title, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
function source(slide, txt) {
  textBox(slide, [{ text: "Fuente: " + txt, options: { fontSize: 9, color: C.accent5, italic: true } }],
    { x: 6.6, y: 7.05, w: 5.6, h: 0.3, align: "right", margin: 0 });
}
const bullets = (items, size = 14, after = 5) => items.map((t, i) => ({
  text: typeof t === "string" ? t : t.text,
  options: Object.assign({ bullet: { indent: 14 }, fontSize: size, paraSpaceAfter: after, breakLine: i < items.length - 1 },
    typeof t === "string" ? {} : t.options || {}),
}));
const head = (t, size = 16) => ({ text: t, options: { bold: true, fontSize: size, color: C.text2, breakLine: true, paraSpaceAfter: 6 } });
const TH = (t, o = {}) => ({ text: t, options: Object.assign({ bold: true, color: C.background1,
  fill: { color: C.text2 }, align: "center", valign: "middle" }, o) });
const TD = (t, o = {}) => ({ text: String(t), options: Object.assign({ align: "center", valign: "middle" }, o) });
const regCell = (r) => ({ text: RNAME[r] || r, options: { bold: true, color: RC[rcode(r)] || C.text1, align: "left", valign: "middle" } });
const sigMark = (p, q) => (q !== null && q !== undefined && q < 0.05 ? " †" : p < 0.05 ? " *" : p < 0.1 ? " ·" : "");
function trendCell(slope, p, q, small = false) {
  if (slope === null || slope === undefined || Number.isNaN(slope)) return TD("—", { color: C.accent5 });
  const strong = p < 0.05;
  return { text: [
    { text: sgn(slope) + sigMark(p, q), options: { bold: strong, color: strong ? (slope < 0 ? C.accent3 : C.accent1) : (small ? C.accent5 : C.text1), breakLine: true } },
    { text: `p ${pf(p)}`, options: { fontSize: 9, color: C.accent5 } },
  ], options: { align: "center", valign: "middle" } };
}
const TABLE = (o) => Object.assign({ fontFace: THEME.bodyFontFace, fontSize: 11, color: C.text1,
  border: { type: "solid", pt: 0.5, color: "C9D3D6" }, fill: { color: "FFFFFF" }, margin: 0.04 }, o);
const tr = (rows, def, reg, set, met) => rows.find((r) => r.definition === def && r.regime === reg && r.set === set && r.metric === met);
const REG = ["C0 south spring", "C1 south winter", "C2 north permanent"];

// ---------------- 1. title ----------------
pres.addSection({ title: "Introducción" });
let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introducción" });
s.addText("Núcleos de afloramiento: clorofila, SST y viento", { placeholder: "title" });
s.addText([
  { text: "Detección del núcleo dentro de los regímenes estacionales · comprobación con OISST · índice de afloramiento con viento de aeropuertos", options: { breakLine: true } },
  { text: "MODIS-Aqua clorofila-a 8 días, años completos 2003–2024 · Canary EBUS · píxeles con media ≥ P95 (2,677 mg m⁻³)", options: { fontSize: 15 } },
], { placeholder: "body" });
s.addNotes("Resultados nuevos de los notebooks 17 (núcleos, OISST, clorofila × SST), 18 (viento de aeropuertos) y 19 (comparación de detecciones). Todos los números salen de los CSV de results/ y de /data/mgg/InSitu/IEM_ASOS; cada diapositiva cita su archivo.");

// ---------------- 2. resumen ----------------
s = content("Resumen: qué hemos aprendido", "Introducción");
const det = Object.fromEntries(D.detection.map((r) => [r.definition, r]));
const cls = Object.fromEntries(D.chlsst_classes.map((r) => [r.regime, r]));
const k = (r, c) => cls[r][`pct ${c}`];
const cards = [
  ["Los clusters no ven el núcleo", [
    "Separan cuándo florece (régimen), no núcleo vs periferia",
    `El “GMM core” (11/13) cubre el ${pct(det["GMM core (11)"].pct_of_P95)} de P95: no es un núcleo de afloramiento`,
  ]],
  ["Gi* ≈ un umbral fijo", [
    `Gi* (B): ${det["B Gi* hotspot"].n_patches} parches coherentes; en C0 es frío (AUC ${f(det["B Gi* hotspot"]["C0 AUC UI_SST"])})`,
    `P97,5 fijo rinde igual (AUC ${f(det["P97.5 threshold"]["C0 AUC UI_SST"])}) y es estable entre percentiles; A y B son relativos`,
  ]],
  ["Clorofila × OISST", [
    `Núcleo = Chl ≥ P97,5 y agua fría: C0 ${pct(k("C0 south spring", "upwelling core (high Chl, cold)"))}, C1 ${pct(k("C1 south winter", "upwelling core (high Chl, cold)"))}, C2 ${pct(k("C2 north permanent", "upwelling core (high Chl, cold)"))}`,
    `Elimina la plataforma cálida de Bijagós/Guinea (C1: ${pct(k("C1 south winter", "high Chl, not cold"))} alta Chl sin frío)`,
  ]],
  ["Viento de aeropuertos", [
    "Explica la clorofila solo en el núcleo sur de primavera (Dakar)",
    "Solo Dakar cubre 2003–2024; ninguna tendencia pasa FDR",
  ]],
];
cards.forEach(([t, items], i) => {
  const x = 0.5 + (i % 2) * 6.25, y = 1.35 + Math.floor(i / 2) * 2.8;
  card(s, x, y, 6.0, 2.55);
  textBox(s, [head(t, 17), ...bullets(items, 14, 6)], { x: x + 0.2, y: y + 0.15, w: 5.6, h: 2.3 });
});
source(s, "results/19_core_detection_P95.csv, results/17_cores_chlsst_classes_P95.csv");
s.addNotes("Mensajes principales. Ninguna tendencia nueva pasa la corrección FDR: los resultados se leen como patrones de signo, no como tendencias significativas.");

// ---------------- 3. método núcleos ----------------
pres.addSection({ title: "Núcleos (notebook 17)" });
s = content("Cómo se detecta el núcleo dentro de cada régimen", "Núcleos (notebook 17)");
card(s, 0.5, 1.35, 6.1, 5.45);
textBox(s, [
  head("Variables por píxel (8 días, 2003–2024, umbral B0 P95)"),
  ...bullets([
    "Persistencia: fracción de imágenes con Chl ≥ umbral",
    "Recurrencia: fracción de imágenes en un parche de alta Chl conectado a la costa",
    "Meses de temporada al año; log10 de la mediana y del P90",
  ], 13, 4),
  { text: " ", options: { fontSize: 6, breakLine: true } },
  head("Dos definiciones (fijadas antes de ejecutar)"),
  ...bullets([
    "A: GMM con k = 2 dentro de cada régimen; núcleo = componente con más recurrencia",
    "B: puntos calientes Getis–Ord Gi* de la recurrencia (radio 0,15°, BH-FDR q < 0,05)",
    "Regímenes: GMM forma+amplitud P95 (C0 sur primavera, C1 sur invierno, C2 norte permanente)",
  ], 13, 4),
], { x: 0.7, y: 1.5, w: 5.75, h: 5.2 });
fitImage(s, path.join(FIG, "17_cores_features_P95.png"), { x: 6.85, y: 1.35, w: 6.0, h: 5.45 },
  "Recurrencia frente a log10 de la mediana de Chl por régimen, núcleo A en color, resto en gris, Gi* marcado");
source(s, "notebooks/17_upwelling_cores.py · figures/P95/17_cores_features_P95.png");
s.addNotes("Los clusters estacionales separan el momento de la floración; núcleo y periferia a la misma latitud comparten ese momento. Por eso el núcleo se define por intensidad y persistencia dentro de cada régimen.");

// ---------------- 4. mapas A y B ----------------
s = content("Núcleos A y B: estructura a través de la plataforma", "Núcleos (notebook 17)");
fitImage(s, path.join(FIG, "17_cores_maps_P95.png"), { x: 0.4, y: 1.25, w: 6.3, h: 5.7 },
  "Mapas de persistencia, recurrencia, núcleo A y núcleo B, dominio completo y zoom 10–27°N");
{
  const rows = [[TH("Régimen", { align: "left" }), TH("Píxeles"), TH("Núcleo A"), TH("Núcleo B"), TH("Jaccard A–B"), TH("k BIC")]];
  D.cores_summary.forEach((r) => rows.push([regCell(r.regime), TD(r.n_pixels.toLocaleString("es-ES")),
    TD(pct(r.core_A_pct, 1)), TD(pct(r.core_B_pct, 1)), TD(f(r.jaccard_A_B)), TD(r.bic_best_k)]));
  s.addTable(rows, TABLE({ x: 6.95, y: 1.35, w: 5.9, colW: [1.75, 0.8, 0.85, 0.85, 0.95, 0.7], rowH: 0.42, fontSize: 11 }));
}
card(s, 6.95, 3.35, 5.9, 3.45);
textBox(s, [
  head("Lectura"),
  ...bullets([
    "B (Gi*) hace lo esperado: banda interna 15–18,5°N, Cabo Blanco–Banc d’Arguin y franja costera hasta 25°N, plataforma de Bijagós/Guinea",
    { text: "A no: el GMM k = 2 separa por forma de la distribución, no por intensidad; en C1 los píxeles costeros más verdes quedan en “resto”", options: { color: C.accent3 } },
    "BIC prefiere k = 4 en los tres regímenes: k = 2 está impuesto",
  ], 13, 5),
], { x: 7.15, y: 3.5, w: 5.5, h: 3.2 });
source(s, "results/17_cores_summary_P95.csv · figures/P95/17_cores_maps_P95.png");
s.addNotes("Persistencia y recurrencia son casi idénticas a P95 porque el dominio P95 está pegado a la costa.");

// ---------------- 5. tendencias núcleo B ----------------
s = content("Tendencias núcleo vs resto (Gi*, definición B)", "Núcleos (notebook 17)");
fitImage(s, path.join(FIG, "17_cores_trends_B_P95.png"), { x: 0.4, y: 1.25, w: 7.0, h: 5.7 },
  "Series anuales núcleo y resto por régimen con tendencias Theil–Sen, definición B");
{
  const M = [["annual_mean", "Media"], ["peak_mean", "Pico"], ["background_mean", "Fondo"], ["seasonal_amplitude", "Amplitud"]];
  const rows = [[TH("Régimen", { align: "left" }), TH(""), ...M.map((m) => TH(m[1]))]];
  REG.forEach((r) => ["core", "rest"].forEach((st) => {
    rows.push([st === "core" ? regCell(r) : TD(""), TD(st === "core" ? "núcleo" : "resto", { color: C.accent5 }),
      ...M.map(([m]) => { const t = tr(D.cores_trends, "B Gi* hotspot", r, st, m); return trendCell(t.slope_pct_per_decade, t.mk_p, t.mk_q); })]);
  }));
  s.addTable(rows, TABLE({ x: 7.6, y: 1.35, w: 5.25, colW: [1.45, 0.7, 0.775, 0.775, 0.775, 0.775], rowH: 0.5, fontSize: 11 }));
}
textBox(s, [
  { text: "% por década, Theil–Sen; p Mann–Kendall. · p < 0,1  * p < 0,05  † FDR q < 0,05. Ninguna pasa FDR.", options: { fontSize: 10.5, color: C.accent5, breakLine: true } },
  { text: "Norte: sube la periferia, el núcleo es estable. Sur: el pico cae más en el núcleo.", options: { fontSize: 13, bold: true, color: C.text2 } },
], { x: 7.6, y: 5.0, w: 5.25, h: 1.6 });
source(s, "results/17_cores_trends_P95.csv");
s.addNotes("FDR por definición sobre regímenes × núcleo/resto × (pico, fondo, amplitud); la media anual queda fuera de la familia. La caída del pico en C1 se revisa más adelante con la SST: no es afloramiento.");

// ---------------- 6. OISST check ----------------
pres.addSection({ title: "SST (OISST)" });
s = content("Comprobación con OISST: ¿el núcleo es agua fría?", "SST (OISST)");
fitImage(s, path.join(FIG, "17_cores_sst_P95.png"), { x: 0.4, y: 1.2, w: 8.0, h: 3.6 },
  "Índice de afloramiento OISST en los 3 meses más fuertes con núcleo B, y cajas núcleo/resto del índice y de la correlación Chl–SST");
{
  const rows = [[TH("Régimen", { align: "left" }), TH("Índice anual núcleo / resto (°C)"), TH("3 meses más fuertes núcleo / resto"), TH("r(Chl, SST) núcleo / resto"), TH("Spearman(índice, recurrencia)")]];
  REG.forEach((r) => {
    const c = D.cores_sst.find((x) => x.regime === r && x.definition === "B Gi* hotspot" && x.set === "core");
    const re = D.cores_sst.find((x) => x.regime === r && x.definition === "B Gi* hotspot" && x.set === "rest");
    rows.push([regCell(r), TD(`${f(c.ui_sst_median)} / ${f(re.ui_sst_median)}`), TD(`${f(c.ui_sst_top3_median)} / ${f(re.ui_sst_top3_median)}`),
      TD(`${f(c.r_chl_sst_median)} / ${f(re.r_chl_sst_median)}`), TD(f(c.spearman_ui_recurrence_regime))]);
  });
  s.addTable(rows, TABLE({ x: 0.5, y: 4.95, w: 8.0, colW: [1.9, 1.6, 1.7, 1.5, 1.3], rowH: 0.42, fontSize: 11 }));
}
card(s, 8.75, 1.3, 4.1, 5.5);
textBox(s, [
  head("NOAA OISST v2.1, mensual 0,25°"),
  ...bullets([
    "Ya estaba en /data/mgg/Satelite/SST (1981–2025)",
    "Índice = SST 5° mar adentro − SST en la celda (positivo = costa fría)",
    "≈ 22 píxeles de clorofila por celda: medianas, sin valores p",
  ], 12.5, 4),
  { text: " ", options: { fontSize: 6, breakLine: true } },
  head("Lectura"),
  ...bullets([
    { text: "C0: el núcleo es el agua fría (afloramiento)", options: { color: RC.C0, bold: true } },
    { text: "C1: el núcleo es más cálido que mar adentro → plataforma turbia, no afloramiento", options: { color: RC.C1, bold: true } },
    { text: "C2: sin diferencia a 0,25° (no se puede juzgar)", options: { color: RC.C2, bold: true } },
  ], 12.5, 4),
], { x: 8.9, y: 1.45, w: 3.85, h: 5.25 });
source(s, "results/17_cores_sst_P95.csv · figures/P95/17_cores_sst_P95.png");
s.addNotes("La correlación mensual Chl–SST es más débil en el núcleo que en el resto en los tres regímenes: la clorofila del núcleo es alta casi todo el tiempo.");

// ---------------- 7. detección: comparación ----------------
pres.addSection({ title: "¿Qué detección?" });
s = content("¿Qué detección del núcleo es mejor? Cuatro candidatas a P95", "¿Qué detección?");
{
  const defs = ["GMM core (11)", "A two-level GMM", "B Gi* hotspot", "P97.5 threshold"];
  const lab = { "GMM core (11)": "GMM core (11/13)", "A two-level GMM": "A (GMM k = 2)", "B Gi* hotspot": "B (Gi*)", "P97.5 threshold": "Umbral P97,5" };
  const rows = [[TH("Criterio", { align: "left" }), ...defs.map((d) => TH(lab[d]))]];
  const add = (label, fn, o = {}) => rows.push([TD(label, { align: "left", bold: !!o.bold }), ...defs.map((d) => TD(fn(det[d]), o.cell ? o.cell(det[d]) : {}))]);
  add("% de los píxeles P95", (r) => pct(r.pct_of_P95));
  add("Parches conectados (0,15°)", (r) => r.n_patches);
  ["C0", "C1", "C2"].forEach((c) => add(`${c}: distancia a costa núcleo / resto (km)`, (r) => r[`${c} dist core/rest km`]));
  ["C0", "C1", "C2"].forEach((c) => add(`${c}: AUC agua fría (OISST)`, (r) => f(r[`${c} AUC UI_SST`]),
    { cell: (r) => ({ bold: r[`${c} AUC UI_SST`] >= 0.8, color: r[`${c} AUC UI_SST`] >= 0.8 ? C.accent1 : r[`${c} AUC UI_SST`] < 0.4 ? C.accent3 : C.text1 }) }));
  ["C0", "C1", "C2"].forEach((c) => add(`${c}: AUC log Chl`, (r) => f(r[`${c} AUC logChl`])));
  s.addTable(rows, TABLE({ x: 0.5, y: 1.3, w: 8.6, colW: [3.0, 1.4, 1.4, 1.4, 1.4], rowH: 0.4, fontSize: 11.5 }));
}
card(s, 9.35, 1.3, 3.5, 5.5);
textBox(s, [
  head("Sin verdad de referencia"),
  { text: "AUC = probabilidad de que un píxel del núcleo tenga más valor que uno del resto del mismo régimen (0,5 = sin diferencia). La SST es independiente de la clorofila.", options: { fontSize: 12, breakLine: true, paraSpaceAfter: 8 } },
  head("Lectura"),
  ...bullets([
    { text: "GMM core no es un núcleo: en C0 tiene menos Chl y está más lejos de costa", options: { color: C.accent3 } },
    "A, B y P97,5 rinden igual donde se puede comprobar (C0)",
    "B da los parches más compactos",
  ], 12, 4),
], { x: 9.5, y: 1.45, w: 3.2, h: 5.25 });
source(s, "results/19_core_detection_P95.csv · notebooks/19_core_detection_comparison.py");
s.addNotes("Consecuencia: las 'tendencias de núcleo' del notebook 13 son tendencias de cada régimen sin los píxeles de transición, no de un núcleo de afloramiento.");

// ---------------- 8. estabilidad ----------------
s = content("A y B son relativos: su núcleo cambia con el percentil", "¿Qué detección?");
{
  const lab = { "GMM core (11)": "GMM core (11/13)", "A two-level GMM": "A (GMM k = 2)", "B Gi* hotspot": "B (Gi*)" };
  const rows = [[TH("Detección", { align: "left" }), TH("Comparación"), TH("% núcleo en el 1.º"), TH("% núcleo en el 2.º"), TH("Jaccard"), TH("Acuerdo")]];
  D.stability.forEach((r, i) => rows.push([i % 3 === 0 ? TD(lab[r.definition], { align: "left", bold: true }) : TD(""),
    TD(r.pair.replace(/P97\.5/g, "P97,5")), TD(pct(r.core_pct_a)), TD(pct(r.core_pct_b)),
    TD(f(r.jaccard), { bold: r.pair === "P90 vs P97.5", color: r.pair === "P90 vs P97.5" && r.jaccard < 0.5 ? C.accent3 : C.text1 }), TD(pct(r.agreement_pct))]));
  s.addTable(rows, TABLE({ x: 0.5, y: 1.3, w: 8.0, colW: [1.9, 1.4, 1.25, 1.25, 1.0, 1.2], rowH: 0.42, fontSize: 11.5 }));
}
card(s, 8.75, 1.3, 4.1, 5.5);
textBox(s, [
  head(`Sobre los ${(5461).toLocaleString("es-ES")} píxeles comunes a P90, P95 y P97,5`),
  ...bullets([
    "A y B marcan como núcleo ~75–79 % de esos píxeles a P90 y solo ~27–33 % a P97,5",
    "Son “el tercio superior de lo que se les dé”: núcleo relativo",
    "El GMM core es estable, pero porque cubre casi todo",
    { text: "Un umbral fijo (P95 → P97,5 → P99) es absoluto y anidado por construcción", options: { bold: true, color: C.accent1 } },
  ], 13, 6),
  { text: " ", options: { fontSize: 6, breakLine: true } },
  head("Propuesta"),
  { text: "Núcleo = percentil fijo superior dentro de cada régimen (+ máscara SST); B como limpieza espacial; descartar A.", options: { fontSize: 13 } },
], { x: 8.9, y: 1.45, w: 3.85, h: 5.25 });
source(s, "results/19_core_stability.csv · notebook 17 a P90, P95 y P97,5");
s.addNotes("El número de píxeles comunes (5 461) es el dominio P97,5, que está contenido en P95 y P90.");

// ---------------- 9. Chl × OISST ----------------
pres.addSection({ title: "Clorofila × SST" });
s = content("Núcleo combinado: clorofila alta y agua fría", "Clorofila × SST");
const uiCold = D.chlsst_classes[0].ui_cold_threshold;
fitImage(s, path.join(FIG, "17_cores_chlsst_P95.png"), { x: 0.4, y: 1.2, w: 8.2, h: 4.1 },
  "Mapa de las cuatro clases clorofila × SST y barras del porcentaje de cada clase por régimen");
{
  const CL = [["upwelling core (high Chl, cold)", "Núcleo (alta Chl + frío)"], ["high Chl, not cold", "Alta Chl, no fría"],
    ["cold, lower Chl", "Fría, menos Chl"], ["neither", "Ninguna"]];
  const rows = [[TH("Régimen", { align: "left" }), ...CL.map((c) => TH(c[1])), TH("Sin OISST")]];
  D.chlsst_classes.forEach((r) => rows.push([regCell(r.regime), ...CL.map(([c]) => TD(pct(r[`pct ${c}`], 1),
    c.startsWith("upwelling") ? { bold: true, color: C.text2 } : c === "high Chl, not cold" && r[`pct ${c}`] > 10 ? { bold: true, color: C.accent3 } : {})), TD(pct(r.pct_no_sst, 1))]));
  s.addTable(rows, TABLE({ x: 0.5, y: 5.4, w: 8.1, colW: [1.9, 1.35, 1.25, 1.25, 1.1, 1.25], rowH: 0.36, fontSize: 11 }));
}
card(s, 8.85, 1.3, 4.0, 5.5);
textBox(s, [
  head("Reglas fijadas antes de ejecutar"),
  ...bullets([
    "Alta Chl: píxel dentro del dominio B0 P97,5",
    `Frío: índice OISST de los 3 meses más fuertes ≥ ${uiCold.toFixed(2).replace(".", ",")} °C`,
    "Ese umbral es el P95 del mismo índice en celdas a 300–600 km de la costa (nivel de ruido, sin afloramiento costero)",
  ], 12.5, 4),
  { text: " ", options: { fontSize: 6, breakLine: true } },
  head("Lectura"),
  ...bullets([
    "Al norte de ~12,5°N casi todo P95 es “frío” a 0,25°",
    { text: "La SST solo elimina la plataforma cálida de Bijagós/Guinea", options: { bold: true } },
    "Núcleo combinado ≈ píxeles P97,5 sin esa plataforma",
  ], 12.5, 4),
], { x: 9.0, y: 1.45, w: 3.75, h: 5.25 });
source(s, "results/17_cores_chlsst_classes_P95.csv · figures/P95/17_cores_chlsst_P95.png");
s.addNotes("Con OISST a 0,25° no se puede separar núcleo y periferia en el norte (C2); para eso hace falta la SST MODIS a 4 km (script de descarga preparado).");

// ---------------- 10. tendencias núcleo combinado ----------------
s = content("Tendencias por clase clorofila × SST", "Clorofila × SST");
{
  const CL = [["upwelling core (high Chl, cold)", "Núcleo"], ["high Chl, not cold", "Alta Chl, no fría"], ["cold, lower Chl", "Fría, menos Chl"], ["neither", "Ninguna"]];
  const M = [["annual_mean", "Media"], ["peak_mean", "Pico"], ["background_mean", "Fondo"], ["seasonal_amplitude", "Amplitud"]];
  const rows = [[TH("Régimen", { align: "left" }), TH("Clase", { align: "left" }), TH("Años"), ...M.map((m) => TH(m[1]))]];
  REG.forEach((r) => CL.forEach(([c, cl], i) => {
    const t0 = D.chlsst_trends.find((x) => x.regime === r && x.class === c && x.metric === "annual_mean");
    if (!t0) return;
    const few = t0.n_years < 15;
    rows.push([i === 0 || !rows.some((row) => row[0].text === (RNAME[r])) ? regCell(r) : TD(""),
      TD(cl + (few ? " (pocos años)" : ""), { align: "left", color: few ? C.accent5 : C.text1, bold: c.startsWith("upwelling") }),
      TD(t0.n_years, { color: few ? C.accent5 : C.text1 }),
      ...M.map(([m]) => { const t = D.chlsst_trends.find((x) => x.regime === r && x.class === c && x.metric === m);
        return few ? TD("—", { color: C.accent5 }) : trendCell(t.slope_pct_per_decade, t.mk_p, t.mk_q); })]);
  }));
  s.addTable(rows, TABLE({ x: 0.5, y: 1.3, w: 8.6, colW: [1.9, 2.0, 0.6, 1.025, 1.025, 1.025, 1.025], rowH: 0.43, fontSize: 11 }));
}
card(s, 9.35, 1.3, 3.5, 5.5);
const c1g = D.cores_trends.find((x) => x.definition === "B Gi* hotspot" && x.regime === "C1 south winter" && x.set === "core" && x.metric === "peak_mean");
const c1c = D.chlsst_trends.find((x) => x.regime === "C1 south winter" && x.class === "upwelling core (high Chl, cold)" && x.metric === "peak_mean");
textBox(s, [
  head("Qué cambia"),
  ...bullets([
    { text: `C1: la caída del pico con Gi* (${sgn(c1g.slope_pct_per_decade)} %, p ${pf(c1g.mk_p)}) casi desaparece en la parte fría (${sgn(c1c.slope_pct_per_decade)} %): venía de la plataforma cálida`, options: { color: RC.C1 } },
    { text: "C2: sube la periferia fría, el núcleo es estable", options: { color: RC.C2 } },
    { text: "C0: el núcleo mantiene la mayor caída de pico y amplitud, pero más débil", options: { color: RC.C0 } },
    "Nada pasa FDR; clases con < 15 años completos sin tendencia",
  ], 12.5, 6),
], { x: 9.5, y: 1.45, w: 3.2, h: 5.25 });
source(s, "results/17_cores_chlsst_trends_P95.csv");
s.addNotes("% por década; · p < 0,1, * p < 0,05, † FDR q < 0,05 (familia: regímenes × clases × pico/fondo/amplitud). Las clases pequeñas y nubosas de C0 (4 y 9 años completos) siguen en la familia FDR pero no se interpretan.");

// ---------------- 11. viento: datos ----------------
pres.addSection({ title: "Viento (notebook 18)" });
s = content("Viento in situ: aeropuertos junto a los parches de núcleo", "Viento (notebook 18)");
{
  const rows = [[TH("Aeropuerto", { align: "left" }), TH("Lat"), TH("Registro"), TH("Años válidos"), TH("2003–2024"), TH("Franjas UTC"), TH("Eje costa")]];
  const st = [...D.wind_stations].sort((a, b) => b.lat - a.lat);
  st.forEach((r) => rows.push([TD(`${r.station} ${r.name}`, { align: "left" }), TD(r.lat.toFixed(1)),
    TD(`${r.first_year}–${r.last_year}`), TD(r.valid_years), TD(r.valid_years_2003_2024, { bold: r.valid_years_2003_2024 >= 15, color: r.valid_years_2003_2024 >= 15 ? C.accent1 : C.text1 }),
    TD(r.daytime_only ? "solo día" : "24 h", { color: r.daytime_only ? C.accent3 : C.text1 }), TD(`${r.coast_angle_deg.toFixed(0)}°`)]));
  s.addTable(rows, TABLE({ x: 0.5, y: 1.3, w: 8.4, colW: [2.4, 0.7, 1.2, 1.1, 1.0, 1.0, 1.0], rowH: 0.42, fontSize: 11.5 }));
}
card(s, 9.15, 1.3, 3.7, 5.5);
textBox(s, [
  head("Iowa Environmental Mesonet (METAR)"),
  ...bullets([
    "Archivo completo de cada estación hasta hoy (172 MB)",
    "Aeropuertos a ≤ 30 km de cada parche de núcleo B (≥ 100 píxeles) + el más cercano",
    "Nouakchott cambia de aeropuerto en 2016 (GQNN → GQNO); IEM sitúa GQNO en el desierto: corregido con OurAirports",
    "Años válidos: ≥ 10 meses con ≥ 15 días completos",
  ], 12, 4),
], { x: 9.3, y: 1.45, w: 3.4, h: 5.25 });
source(s, "results/18_wind_stations.csv · /data/mgg/InSitu/IEM_ASOS/download_log_P95.csv");
s.addNotes("Eje costa = rumbo hacia el ecuador del eje principal de la costa (Natural Earth 10 m) en 150 km. Dakhla y Bissau solo informan de día: incluyen brisa marina y su nivel no es comparable.");

// ---------------- 12. viento: climatología ----------------
s = content("Índice de afloramiento: ciclo estacional", "Viento (notebook 18)");
fitImage(s, path.join(FIG, "18_wind_ui_climatology.png"), { x: 0.4, y: 1.2, w: 8.6, h: 5.75 },
  "Mapa de aeropuertos y parches; barras del índice mensual por aeropuerto con la clorofila del parche más cercano");
card(s, 9.25, 1.3, 3.6, 5.5);
textBox(s, [
  head("Índice tipo Bakun"),
  ...bullets([
    "τ = ρa·Cd·|U|·U por informe; media de franjas de 3 h; día válido solo con todas sus franjas",
    "UI = τ a lo largo de la costa / (ρw·f), m³ s⁻¹ por 100 m; positivo = transporte de Ekman hacia mar adentro",
  ], 12, 4),
  { text: " ", options: { fontSize: 6, breakLine: true } },
  head("Lectura"),
  ...bullets([
    { text: "Sur (Dakar, St-Louis): máximo mar–may, ~0 jul–sep; la clorofila de C0 sigue el mismo ciclo", options: { color: RC.C0 } },
    { text: "Norte (Nouadhibou, Dakhla): positivo todo el año, máximo jun–jul; la clorofila culmina sep–oct", options: { color: RC.C2 } },
  ], 12, 4),
], { x: 9.4, y: 1.45, w: 3.3, h: 5.25 });
source(s, "figures/P95/18_wind_ui_climatology.png · notebook 18");
s.addNotes("Cd = 1,3·10⁻³, ρa = 1,22 kg m⁻³, ρw = 1025 kg m⁻³. Barras: media ± desviación típica del índice mensual 2003–2024.");

// ---------------- 13. viento: tendencias ----------------
s = content("Tendencias del índice de afloramiento", "Viento (notebook 18)");
fitImage(s, path.join(FIG, "18_wind_ui_annual.png"), { x: 0.4, y: 1.2, w: 7.4, h: 5.75 },
  "Series anuales del índice por aeropuerto con tendencias 2003–2024 y del registro completo");
{
  const rows = [[TH("Aeropuerto", { align: "left" }), TH("Periodo"), TH("Años"), TH("Media"), TH("Pendiente / década"), TH("IC 95 %")]];
  D.wind_trends.filter((r) => r.metric === "ui_mean" && r.mk_p !== null).forEach((r) => {
    const st = D.wind_stations.find((x) => x.station === r.station);
    rows.push([TD(`${r.station} ${st.name}`, { align: "left" }), TD(`${r.first_year}–${r.last_year}`), TD(r.n_years), TD(r.mean.toFixed(0)),
      trendCell(r.slope_per_decade, r.mk_p, r.mk_q), TD(`${sgn(r.slope_lo_per_decade)} a ${sgn(r.slope_hi_per_decade)}`)]);
  });
  s.addTable(rows, TABLE({ x: 7.95, y: 1.3, w: 4.9, colW: [1.35, 0.95, 0.5, 0.55, 0.85, 0.7], rowH: 0.5, fontSize: 10.5 }));
}
textBox(s, [
  { text: "Media anual del índice, m³ s⁻¹ por 100 m. Resto de aeropuertos: menos de 15 años válidos.", options: { fontSize: 11, color: C.accent5, breakLine: true, paraSpaceAfter: 6 } },
  { text: "Las direcciones coinciden con la clorofila (norte sube, sur baja), pero nada pasa FDR.", options: { fontSize: 13, bold: true, color: C.text2, breakLine: true, paraSpaceAfter: 6 } },
  { text: "Dakar: solo 1944–45 antes del hueco hasta 1979, y valores bajos 1995–2002 que parecen cambio de instrumento (sin comprobar).", options: { fontSize: 11.5, color: C.accent3 } },
], { x: 7.95, y: 4.3, w: 4.9, h: 2.5 });
source(s, "results/18_wind_ui_trends.csv");
s.addNotes("Theil–Sen + Mann–Kendall (Hamed–Rao); BH-FDR sobre estaciones × 2 métricas en cada periodo.");

// ---------------- 14. viento vs clorofila ----------------
s = content("¿Explica el viento la clorofila de los núcleos?", "Viento (notebook 18)");
fitImage(s, path.join(FIG, "18_wind_chl_links.png"), { x: 0.4, y: 1.2, w: 8.4, h: 3.6 },
  "Correlaciones entre la clorofila de cada parche de núcleo y el índice de su aeropuerto");
{
  const rows = [[TH("Parche – aeropuerto más cercano", { align: "left" }), TH("Meses"), TH("r lag 0"), TH("r Chl +1 mes"), TH("Años"), TH("ρ anual")]];
  D.wind_links.filter((r) => r.closest).forEach((r) => {
    const cell = (v, p) => (v === null ? TD("—", { color: C.accent5 }) : TD(`${f(v)} (p ${pf(p)})`, { bold: p < 0.05, color: p < 0.05 ? C.accent1 : C.text1 }));
    rows.push([TD(`${r.patch} – ${r.station}`, { align: "left", color: RC[r.patch.slice(0, 2)], bold: true }), TD(r.n_months),
      cell(r.r_anom_lag0, r.p_lag0), cell(r.r_anom_chl_lag1, r.p_lag1), TD(r.n_years), cell(r.rho_annual_mean, r.p_annual_mean)]);
  });
  s.addTable(rows, TABLE({ x: 0.5, y: 4.9, w: 8.3, colW: [2.6, 0.7, 1.45, 1.45, 0.65, 1.45], rowH: 0.27, fontSize: 9.5 }));
}
card(s, 9.05, 1.3, 3.8, 5.5);
const lC0 = D.wind_links.find((r) => r.closest && r.station === "GOOY");
textBox(s, [
  head("Lectura"),
  ...bullets([
    { text: `C0 – Dakar: r = ${f(lC0.r_anom_lag0)} (p ${pf(lC0.p_lag0)}) en anomalías mensuales; ρ anual ${f(lC0.rho_annual_mean)} (p ${pf(lC0.p_annual_mean)})`, options: { color: RC.C0, bold: true } },
    { text: "C2 (Nouadhibou, Dakhla): correlación nula o negativa; la clorofila del núcleo norte no sigue al viento local", options: { color: RC.C2 } },
    "La mayoría de enlaces tiene pocos años completos de viento y clorofila a la vez",
    "Viento de aeropuerto = viento costero sobre tierra: índice aproximado, no transporte de Ekman medido",
  ], 12, 6),
], { x: 9.2, y: 1.45, w: 3.5, h: 5.25 });
source(s, "results/18_wind_chl_links.csv · figures/P95/18_wind_chl_links.png");
s.addNotes("p de las anomalías mensuales con n efectivo a partir de las autocorrelaciones de lag 1. Spearman anual solo con ≥ 10 años comunes.");

// ---------------- 15. conclusiones ----------------
pres.addSection({ title: "Cierre" });
s = pres.addSlide({ masterName: "CLOSING", sectionTitle: "Cierre" });
s.addText("Conclusiones y próximos pasos", { placeholder: "title" });
const concl = [
  ["Núcleo", "Definirlo con un percentil fijo superior dentro de cada régimen, con máscara SST; Gi* como limpieza espacial; descartar A. Renombrar las “tendencias de núcleo” del notebook 13."],
  ["Tendencias", "Patrón de signo coherente en todos los análisis: el norte sube en la periferia, el núcleo norte es estable; en el sur cae el pico del núcleo de primavera. Nada pasa FDR."],
  ["SST", "OISST separa afloramiento de plataforma cálida (C1), pero no núcleo y periferia en el norte: hace falta SST MODIS a 4 km (descarga preparada, ~23 GB)."],
  ["Viento", "Explica la clorofila solo en C0 (Dakar). Pendiente: homogeneidad de las series (Dakar 1995–2002, Nouakchott 2016) y comparar con ERA5."],
];
concl.forEach(([t, b], i) => {
  const x = 0.8 + (i % 2) * 6.0, y = 1.85 + Math.floor(i / 2) * 2.55;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 5.7, h: 2.3, rectRadius: 0.1, fill: { color: C.background1, transparency: 88 },
    line: { color: C.accent6, width: 0.75 }, objectName: nm("card") });
  textBox(s, [{ text: t, options: { bold: true, fontSize: 18, color: C.accent6, breakLine: true, paraSpaceAfter: 6 } },
    { text: b, options: { fontSize: 14, color: C.background1 } }], { x: x + 0.2, y: y + 0.15, w: 5.3, h: 2.0 });
});
textBox(s, [{ text: `Datos: results/ de los notebooks 17–19 (git ${D.git_head}${D.uncommitted ? " + cambios sin commit" : ""}) · /data/mgg/InSitu/IEM_ASOS · /data/mgg/Satelite/SST`,
  options: { fontSize: 10, color: C.accent6, italic: true } }], { x: 0.8, y: 7.0, w: 11, h: 0.3, margin: 0 });
s.addNotes("Decisión pendiente con el director: definición del núcleo para el manuscrito.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("Wrote " + OUT + " (" + pres._slides.length + " slides)");
})();
