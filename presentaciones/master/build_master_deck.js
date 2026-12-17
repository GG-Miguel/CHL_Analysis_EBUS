// Master deck: every result of the Canary EBUS chlorophyll analysis in one presentation (Spanish).
// Joins the content of build.js (P90/P97.5 thresholds and clusters), build_cluster_decks.js
// (notebook-16 regional series, as an annex) and build_new_results_deck.js (cores, SST, wind),
// and adds pixel trends (10), the alternative regionalisations and method comparison (11, 12, 15),
// the GMM core trends and MODIS vs ESA-CCI drift (13, 14) and the 4 km SST classes (20).
// Every number comes from master/data.json (collect_master_data.py); figures are the notebook PNGs.
//
// Usage (from presentaciones/):
//   python ../presentaciones/master/collect_master_data.py   # after the two older collectors
//   NODE_PATH=<dir with pptxgenjs> node master/build_master_deck.js
// APPLY_THEME=<path to the pptx skill's scripts/apply_theme.js> overrides the search for it.
const fs = require("fs");
const os = require("os");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { imageSize } = require("../imgsize");

function findApplyTheme() {
  if (process.env.APPLY_THEME) return process.env.APPLY_THEME;
  const base = path.join(os.homedir(), ".claude", "remote", "plugins");
  for (const a of fs.existsSync(base) ? fs.readdirSync(base) : []) {
    for (const b of fs.readdirSync(path.join(base, a))) {
      const f = path.join(base, a, b, "skills", "pptx", "scripts", "apply_theme.js");
      if (fs.existsSync(f)) return f;
    }
  }
  throw new Error("apply_theme.js not found: set APPLY_THEME");
}
const { applyTheme } = require(findApplyTheme());

const ROOT = path.resolve(__dirname, "..", "..");
const FIG = path.join(ROOT, "figures");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "data.json"), "utf8"));
const N = D.new;
const OUT = path.join(__dirname, "resultados_completos_EBUS_Canarias.pptx");
const DATE = "dic 2026";

const THEME = {
  name: "Afloramiento Canarias",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2631", lt1: "FFFFFF", dk2: "0E2F3D", lt2: "EAF2F1",
    accent1: "1F7A8C", accent2: "3BB273", accent3: "C8553D",
    accent4: "F4A259", accent5: "5C6B73", accent6: "BFD7EA",
    hlink: "1F7A8C", folHlink: "5C6B73",
  },
};
// regime colours of notebook 17; cluster colours of notebook 16 (noise = grey)
const RC = { C0: "D62728", C1: "1F77B4", C2: "2CA02C" };
const CL = { C0: "D62728", C1: "1F77B4", C2: "2CA02C", C3: "FF7F0E", C4: "9467BD", C5: "8C564B",
  C6: "E377C2", noise: "737373" };
const RNAME = { "C0 south spring": "C0 sur primavera", "C1 south winter": "C1 sur invierno",
  "C2 north permanent": "C2 norte permanente" };
const REGIME_ES = { "south spring": "sur primavera", "south winter": "sur invierno", "south autumn": "sur otoño",
  "Cape Blanc early summer": "Cabo Blanco, inicio de verano", "north permanent": "norte permanente" };
const REG = ["C0 south spring", "C1 south winter", "C2 north permanent"];

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Clorofila en el EBUS de Canarias: resultados completos";
pres.author = "Oceanografía Física, ULPGC";
const C = pres.SchemeColor;

// ---------------- layouts ----------------
pres.defineSlideMaster({
  title: "TITULO", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.6, w: 11.7, h: 2.1,
      fontFace: THEME.headFontFace, fontSize: 42, bold: true, color: C.background1, valign: "bottom", align: "left" },
      text: "Título" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.95, w: 11.7, h: 2.3,
      fontFace: THEME.bodyFontFace, fontSize: 20, color: C.accent6, valign: "top", align: "left" }, text: "Subtítulo" } },
  ],
});
pres.defineSlideMaster({
  title: "SECCION", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 2.3, y: 2.3, w: 10.2, h: 1.5,
      fontFace: THEME.headFontFace, fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left" },
      text: "Sección" } },
    { placeholder: { options: { name: "body", type: "body", x: 2.3, y: 3.95, w: 10.2, h: 1.6,
      fontFace: THEME.bodyFontFace, fontSize: 20, color: C.accent6, valign: "top", align: "left" }, text: "Detalle" } },
  ],
  slideNumber: { x: 12.3, y: 7.05, w: 0.55, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent6, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENIDO", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 12.3, h: 0.85,
      fontFace: THEME.headFontFace, fontSize: 28, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 },
      text: "Título" } },
    { text: { text: "Canary EBUS · clorofila-a MODIS-Aqua 8 días · resultados completos",
      options: { x: 0.5, y: 7.05, w: 6, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 7.05, w: 0.55, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent5, align: "right" },
});
pres.defineSlideMaster({
  title: "CIERRE", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.5, w: 11.7, h: 1.0,
      fontFace: THEME.headFontFace, fontSize: 34, bold: true, color: C.background1, valign: "bottom", align: "left" },
      text: "Cierre" } },
  ],
  slideNumber: { x: 12.3, y: 7.05, w: 0.55, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent6, align: "right" },
});

// ---------------- formatting ----------------
let objN = 0;
const nm = (p) => `${p}_${++objN}`;
const num = (v, d = 1) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(d).replace(".", ",");
const sgn = (v, d = 1) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d).replace(".", ",");
const pf = (p) => (p < 0.001 ? "<0,001" : p.toFixed(3).replace(".", ","));
const pct = (v, d = 0) => num(v, d) + " %";
const int = (n) => String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ".");
const P = (p) => `P${p}`;
const sigMark = (p, q) => (q !== null && q !== undefined && q < 0.05 ? " †" : p < 0.05 ? " *" : p < 0.1 ? " ·" : "");
const MONTHS = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"];
const doyMonth = (doy) => MONTHS[Math.min(11, Math.floor((doy - 1) / 30.44))];

// ---------------- drawing helpers ----------------
function fitImage(slide, file, box, alt) {
  const full = path.isAbsolute(file) ? file : path.join(FIG, file);
  const { width, height } = imageSize(full);
  const r = width / height;
  let w = box.w, h = box.w / r;
  if (h > box.h) { h = box.h; w = box.h * r; }
  const x = box.align === "left" ? box.x : box.x + (box.w - w) / 2;
  const y = box.valign === "top" ? box.y : box.y + (box.h - h) / 2;
  slide.addImage({ path: full, x, y, w, h, altText: alt, objectName: nm("fig") });
  return { x, y, w, h };
}
function textBox(slide, runs, opts) {
  slide.addText(runs, Object.assign({ isTextBox: true, fontFace: THEME.bodyFontFace, color: C.text1,
    valign: "top", margin: 0.06, objectName: nm("txt") }, opts));
}
function card(slide, x, y, w, h, fill = C.background2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: fill },
    line: { color: fill, width: 0 }, objectName: nm("card") });
}
const bullets = (items, size = 14, after = 5) => items.map((t, i) => ({
  text: typeof t === "string" ? t : t.text,
  options: Object.assign({ bullet: { indent: 14 }, fontSize: size, paraSpaceAfter: after, breakLine: i < items.length - 1 },
    typeof t === "string" ? {} : t.options || {}),
}));
const head = (t, size = 16) => ({ text: t, options: { bold: true, fontSize: size, color: C.text2, breakLine: true, paraSpaceAfter: 6 } });
const gap = { text: " ", options: { fontSize: 6, breakLine: true } };
// card with a bold header and bullets (or plain lines)
function noteCard(slide, x, y, w, h, header, lines, o = {}) {
  card(slide, x, y, w, h, o.fill || C.background2);
  const runs = [{ text: header, options: { bold: true, fontSize: o.headSize || 16, color: o.headColor || C.text2,
    breakLine: lines.length > 0, paraSpaceAfter: 4 } }];
  if (lines.length) runs.push(...(o.bullets ? bullets(lines, o.size || 14, 4)
    : lines.map((l, i) => ({ text: l, options: { fontSize: o.size || 14, breakLine: i < lines.length - 1, paraSpaceAfter: 4 } }))));
  textBox(slide, runs, { x: x + 0.15, y: y + 0.12, w: w - 0.3, h: h - 0.24 });
}
function numCircle(slide, x, y, n, color = C.accent1, d = 0.5) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { color, width: 0 }, objectName: nm("num") });
  slide.addText(String(n), { x, y, w: d, h: d, isTextBox: true, align: "center", valign: "middle", margin: 0,
    fontFace: THEME.headFontFace, fontSize: d > 0.8 ? 30 : 18, bold: true, color: C.background1, objectName: nm("numtxt") });
}
function stat(slide, x, y, w, big, label, color = C.accent1) {
  textBox(slide, [{ text: big, options: { fontFace: THEME.headFontFace, fontSize: 40, bold: true, color } }],
    { x, y, w, h: 0.85, margin: 0, valign: "bottom" });
  textBox(slide, [{ text: label, options: { fontSize: 14, color: C.text1 } }], { x, y: y + 0.9, w, h: 0.9, margin: 0 });
}
function chip(slide, x, y, w, h, title, value, note, color = C.accent1) {
  card(slide, x, y, w, h);
  textBox(slide, [
    { text: title, options: { fontSize: 12, color: C.accent5, breakLine: true } },
    { text: value, options: { fontSize: 20, bold: true, color, breakLine: true } },
    { text: note, options: { fontSize: 12, color: C.text1 } },
  ], { x: x + 0.12, y: y + 0.08, w: w - 0.24, h: h - 0.16 });
}
function source(slide, txt) {
  // Right of the layout footer (ends ~5.0"), left of the slide number (12.3"); long paths drop to 8 pt to stay on one line.
  const fs = txt.length > 100 ? 8 : 9;
  textBox(slide, [{ text: "Fuente: " + txt, options: { fontSize: fs, color: C.accent5, italic: true } }],
    { x: 5.3, y: 7.05, w: 6.9, h: 0.3, align: "right", margin: 0 });
}
function content(title, section) {
  const s = pres.addSlide({ masterName: "CONTENIDO", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
let partN = 0;
function divider(section, title, detail, notes) {
  pres.addSection({ title: section });
  const s = pres.addSlide({ masterName: "SECCION", sectionTitle: section });
  numCircle(s, 0.8, 2.75, ++partN, C.accent1, 1.05);
  s.addText(title, { placeholder: "title" });
  s.addText(detail, { placeholder: "body" });
  if (notes) s.addNotes(notes);
  return s;
}
const TH = (t, o = {}) => ({ text: t, options: Object.assign({ bold: true, color: C.background1,
  fill: { color: C.text2 }, align: "center", valign: "middle" }, o) });
const TD = (t, o = {}) => ({ text: String(t), options: Object.assign({ align: "center", valign: "middle" }, o) });
const regCell = (r) => ({ text: RNAME[r] || r, options: { bold: true, color: RC[r.slice(0, 2)] || C.text1, align: "left", valign: "middle" } });
function trendCell(slope, p, q, o = {}) {
  if (slope === null || slope === undefined || Number.isNaN(slope)) return TD("—", { color: C.accent5 });
  const strong = p < 0.05;
  return { text: [
    { text: sgn(slope) + sigMark(p, q), options: { bold: strong, color: strong ? (slope < 0 ? C.accent3 : C.accent1) : (o.muted ? C.accent5 : C.text1), breakLine: true } },
    { text: `p ${pf(p)}`, options: { fontSize: 9, color: C.accent5 } },
  ], options: { align: "center", valign: "middle" } };
}
const TABLE = (o) => Object.assign({ fontFace: THEME.bodyFontFace, fontSize: 11, color: C.text1,
  border: { type: "solid", pt: 0.5, color: "C9D3D6" }, fill: { color: "FFFFFF" }, margin: 0.04, objectName: nm("tbl") }, o);
const MARKS = "% por década, Theil–Sen; p Mann–Kendall. · p < 0,1  * p < 0,05  † FDR q < 0,05.";

// ---------------- data lookups ----------------
const areaT = (m, p) => D.area_trends.find((r) => r.metric === `${m}_p${p}`);
const t09 = (key, cl, metric) => D.cluster_trends_09[key].find((r) => r.cluster === cl && r.metric === metric);
const m09 = (key) => D.cluster_metrics_09[key];
const csum = (p, method) => D.cluster_summary.filter((r) => String(r.percentile) === String(parseFloat(p)) && r.method === method);
const nPix = (p) => csum(p, "K-means").reduce((a, r) => a + r.n_pixels, 0);
const noisePct = (p) => 100 * D.hdbscan_noise[p].n / D.hdbscan_noise[p].total;
const coreT = (prod, reg, set, met) => D.core_trends_13.find((r) => r.product === prod && r.region === reg && r.set === set && r.metric === met);
const giT = (reg, set, met) => N.cores_trends.find((r) => r.definition === "B Gi* hotspot" && r.regime === reg && r.set === set && r.metric === met);
const s20 = D.sst4km["95"];
const t20 = (reg, cls, met) => s20.trends.find((r) => r.regime === reg && r.class === cls && r.metric === met);
const pixBand = (metric, band) => D.pixel_regions.find((r) => r.metric === metric && r.band === band);
const fdrCount = (rows) => rows.filter((r) => r.mk_q !== null && r.mk_q !== undefined && r.mk_q < 0.05).length;
const methodSig = Object.fromEntries(Object.entries(D.method_trends).map(([p, rows]) => [p, rows.filter((r) => r.mk_p < 0.05)]));
const methodEs = (m) => m.replace("spatial Ward", "Ward espacial").replace("shape+amp", "forma+amp").replace("shape", "forma")
  .replace(", all", ", todos").replace(", core", ", núcleos").replace(" cycle", " ciclo");
const totalMethodTests = Object.values(D.method_counts).reduce((a, c) => a + c.tests, 0);
const totalMethodFdr = Object.values(D.method_counts).reduce((a, c) => a + c.q05, 0);
const driftHi = D.drift_ratio.find((r) => r.group === ">5");
const drift25 = D.drift_ratio.find((r) => r.group === "2.5–5");

// =====================================================================
// INTRODUCCIÓN
// =====================================================================
pres.addSection({ title: "Introducción" });
let s = pres.addSlide({ masterName: "TITULO", sectionTitle: "Introducción" });
s.addText("Clorofila en el EBUS de Canarias: resultados completos", { placeholder: "title" });
s.addText([
  { text: "Umbrales, regímenes estacionales, tendencias, núcleos de afloramiento, SST y viento", options: { breakLine: true } },
  { text: `MODIS-Aqua L3b 8 días · 2002–2025 (tendencias en años completos 2003–2024) · Oceanografía Física, ULPGC · ${DATE}`,
    options: { fontSize: 16 } },
], { placeholder: "body" });
s.addNotes("Presentación conjunta de todos los resultados del análisis (notebooks 02–22). Sustituye a los decks parciales: resultados P90/P97.5, series de clusters por percentil y núcleos/SST/viento. El cuerpo sigue el hilo del análisis; las series regionales de las nueve regionalizaciones en P90, P95 y P97.5 van en el anexo. Todos los números salen de presentaciones/master/data.json, generado desde los CSV de results/.");

// ---- mensaje principal
s = content("El mensaje principal", "Introducción");
const nPixSigN = methodSig["95"].filter((r) => r.regime === "north permanent" && r.slope_pct_per_decade > 0).length;
stat(s, 0.7, 1.35, 3.7, "3", "regímenes estacionales que aparecen con todos los métodos y percentiles", C.accent1);
stat(s, 4.8, 1.35, 3.7, `0 de ${totalMethodTests}`, "tendencias regionales MODIS que pasan FDR (11 regionalizaciones × 3 percentiles)", C.accent3);
stat(s, 8.9, 1.35, 3.8, `${sgn(driftHi.ratio_trend_pct_per_decade, 0)} %/déc`, "deriva de la razón ESA-CCI / MODIS en Chl > 5 mg m⁻³: ESA-CCI no vale para tendencias de núcleo", C.accent4);
noteCard(s, 0.7, 3.95, 3.85, 2.85, "Lo robusto", [
  "Sur ~12–17°N: máximo en primavera (feb–may)",
  "Cabo Blanco ~18–21°N: pulso de inicio de verano",
  "Norte ~21–26°N: afloramiento casi permanente, máximo en otoño",
], { bullets: true, size: 13 });
noteCard(s, 4.75, 3.95, 3.85, 2.85, "Un patrón de signo, no de significación", [
  "Sur: el pico de primavera baja ~10–15 %/década",
  "Norte: fondo y media suben ~7–13 %/década, sobre todo en la periferia",
  "Igual en píxeles, regiones, núcleos y SST 4 km; nada pasa FDR",
], { bullets: true, size: 13 });
noteCard(s, 8.8, 3.95, 3.85, 2.85, "Núcleo de afloramiento", [
  "Los clusters separan cuándo florece, no núcleo y periferia",
  "Mejor núcleo: percentil fijo alto + agua fría (SST)",
  "La SST a 4 km confirma OISST pero no separa el núcleo norte",
], { bullets: true, size: 13, headColor: C.accent3 });
source(s, "results/15_method_trends_P*.csv · results/14_ratio_by_class.csv · secciones 3–9");
s.addNotes(`Tres ideas. (1) La estructura de los ciclos estacionales es el resultado más sólido: sur de primavera, Cabo Blanco de inicio de verano y norte permanente salen con K-means, HDBSCAN, GMM, Ward espacial y SOM. (2) Ninguna tendencia regional pasa la corrección FDR (0 de ${totalMethodTests} tests del notebook 15), pero el signo es coherente en todos los análisis: baja el pico del sur, sube el fondo del norte. (3) ESA-CCI muestra caídas fuertes y significativas, pero la razón ESA/MODIS cae ${num(Math.abs(driftHi.ratio_trend_pct_per_decade))} %/década en aguas con Chl > 5 mg m⁻³ (Pettitt ${driftHi.pettitt_break_first_year}): es deriva del producto.`);

// ---- agenda
s = content("Qué contiene esta presentación", "Introducción");
const parts = [
  ["Dominio completo", "02–05", "Área, intensidad y parches sobre umbrales fijos P85–P99"],
  ["Regímenes estacionales", "08–09", "Clusters de ciclo estacional en P90 y P97.5 y sus tendencias"],
  ["Tendencias por píxel", "10", "Mapas Theil–Sen con FDR; MODIS frente a ESA-CCI"],
  ["Regionalizaciones", "11, 12, 15", "GMM, Ward espacial, SOM y comparación de métodos"],
  ["MODIS frente a ESA-CCI", "13, 14", "Tendencias de núcleos GMM y deriva entre productos"],
  ["Núcleos de afloramiento", "17, 19", "Detección del núcleo dentro de cada régimen"],
  ["Clorofila × SST", "17, 20, 21", "Núcleo = Chl alta + agua fría (OISST y MODIS 4 km); α_UI"],
  ["Viento", "18, 22", "Índice de afloramiento: aeropuertos, ERA5 y CCMP"],
];
parts.forEach(([t, nb, d], i) => {
  const col = i % 4, row = Math.floor(i / 4);
  const x = 0.5 + col * 3.1, y = 1.4 + row * 2.75;
  card(s, x, y, 2.9, 2.5);
  numCircle(s, x + 0.2, y + 0.2, i + 1, C.accent1, 0.55);
  textBox(s, [{ text: `notebooks ${nb}`, options: { fontSize: 12, color: C.accent5 } }], { x: x + 0.9, y: y + 0.3, w: 1.9, h: 0.35 });
  textBox(s, [head(t, 16), { text: d, options: { fontSize: 13 } }], { x: x + 0.15, y: y + 0.9, w: 2.6, h: 1.5 });
});
s.addNotes("Ocho bloques en el orden del análisis, seguidos de una síntesis y de un anexo con las series regionales de las nueve regionalizaciones en P90, P95 y P97.5 (notebook 16).");

// ---- método
s = content("Cómo se obtienen los resultados", "Introducción");
const steps = [
  ["Píxeles válidos", "Conectados al océano y con ≥ 25 % de datos"],
  ["Umbral fijo (B0)", "Pxx de la media 2002–2025 del campo completo"],
  ["Ciclo estacional", "45 periodos de 8 días por píxel"],
  ["Regiones", "HDBSCAN, K-means, GMM, Ward, SOM"],
  ["Métricas anuales", "Fondo, pico y amplitud por región"],
  ["Tendencias", "Theil–Sen + Mann–Kendall + BH-FDR"],
];
const sw = 1.95;
steps.forEach(([h, dd], i) => {
  const x = 0.6 + i * (sw + 0.08);
  numCircle(s, x + sw / 2 - 0.25, 1.4, i + 1, i < 2 ? C.accent5 : C.accent1);
  textBox(s, [{ text: h, options: { bold: true, fontSize: 15, color: C.text2, breakLine: true } },
    { text: dd, options: { fontSize: 13 } }], { x, y: 2.0, w: sw, h: 1.3, align: "center" });
});
{
  const pcts = ["90", "95", "97.5"];
  const rows = [[TH(""), ...pcts.map((p) => TH(P(p)))],
    [TD("Umbral (media 2002–2025)", { bold: true, align: "left" }), ...pcts.map((p) => TD(`${num(D.thresholds[p], 2)} mg m⁻³`))],
    [TD("Píxeles seleccionados", { bold: true, align: "left" }), ...pcts.map((p) => TD(`${int(nPix(p))} (${num(100 - parseFloat(p), 1)} %)`))],
    [TD("Clusters HDBSCAN-PCA (ruido)", { bold: true, align: "left" }), ...pcts.map((p) => TD(`${D.hdbscan_noise[p].k} (${pct(noisePct(p))})`))],
    [TD("Clusters K-means", { bold: true, align: "left" }), ...pcts.map((p) => TD(csum(p, "K-means").length))],
  ];
  s.addTable(rows, TABLE({ x: 1.6, y: 3.6, w: 10.1, colW: [3.8, 2.1, 2.1, 2.1], rowH: 0.48, fontSize: 14 }));
}
source(s, "results/threshold_area_metrics.csv · results/cluster_summary_seasonal.csv · results/08_cluster_labels_P*.npz");
s.addNotes("Pipeline: (1) solo píxeles de océano con suficiente cobertura; (2) umbral fijo B0 = percentil de la clorofila media de todo el periodo sobre el campo válido completo, el mismo cada año, de modo que el área puede crecer o encogerse; (3) ciclo climatológico de 8 días por píxel; (4) se agrupan los píxeles por su ciclo con varios métodos; (5) para cada región y año completo (2003–2024): fondo (media de los 3 meses más bajos), pico (máximo mensual) y amplitud (pico − fondo); (6) Theil–Sen y Mann–Kendall con corrección Benjamini–Hochberg dentro de cada familia.");

// ---- fondo, pico y amplitud
s = content("Fondo, pico y amplitud: cómo se miden", "Introducción");
fitImage(s, "P97.5/09_decomposition_hdbscan_cluster1_P97.5.png", { x: 0.5, y: 1.35, w: 6.9, h: 5.45 },
  "Descomposición STL del cluster sur de P97.5: serie original, tendencia, componente estacional y tendencia más residuo");
noteCard(s, 7.8, 1.45, 5.0, 2.05, "Tres métricas por año completo", [
  "Fondo: media de los 3 meses más bajos", "Pico: máximo mensual", "Amplitud: pico − fondo",
], { bullets: true });
noteCard(s, 7.8, 3.65, 5.0, 1.55, "STL solo como diagnóstico", [
  "Tendencia + residuo tiene la misma media anual que la serie: no es un fondo",
]);
noteCard(s, 7.8, 5.35, 5.0, 1.45, "Solo años completos", [
  "2002 y 2025 quedan fuera de las tendencias regionales",
], { headColor: C.accent3 });
source(s, "figures/P97.5/09_decomposition_hdbscan_cluster1_P97.5.png");
s.addNotes("Ejemplo: cluster sur de P97.5 (~14°N). El fondo es el nivel fuera de la estación de afloramiento (media de los tres meses más bajos de cada año), 2–4 veces menor que la media anual. La amplitud es pico − fondo. Solo se usan años con los 12 meses (2003–2024).");

// =====================================================================
// 1. DOMINIO COMPLETO (02–05)
// =====================================================================
const SEC1 = "Dominio completo";
divider(SEC1, "Dominio completo: área sobre umbrales fijos", `Notebooks 02–05 · umbral B0 P85–P99 · ${D.area_years[0]}–${D.area_years[1]}`);

s = content("El área sobre el umbral no cambia; solo P85 gana parches", SEC1);
{
  const pcts = ["85", "90", "95", "97.5", "99"];
  const M = [["area_km2", "Área"], ["mean_chl", "Chl media en parches"], ["n_patches", "Nº de parches"], ["largest_patch", "Parche mayor"]];
  const rows = [[TH("Umbral", { align: "left" }), TH("mg m⁻³"), ...M.map((m) => TH(m[1]))]];
  pcts.forEach((p) => rows.push([TD(P(p), { bold: true, align: "left" }), TD(num(D.thresholds[p], 2)),
    ...M.map(([m]) => { const t = areaT(m, p); return trendCell(t.slope_pct_per_decade, t.mk_p, t.mk_q); })]));
  s.addTable(rows, TABLE({ x: 0.5, y: 1.35, w: 8.4, colW: [0.9, 0.9, 1.65, 1.65, 1.65, 1.65], rowH: 0.62, fontSize: 13 }));
  textBox(s, [{ text: MARKS + ` FDR sobre las ${D.area_trends.length} métricas de área (incluidas las de percentil anual B1).`, options: { fontSize: 11, color: C.accent5 } }],
    { x: 0.5, y: 5.2, w: 8.4, h: 0.6 });
}
const np85 = areaT("n_patches", "85"), a975 = areaT("area_km2", "97.5");
noteCard(s, 9.2, 1.35, 3.65, 5.45, "Lectura", [
  `Ningún umbral cambia de área de forma significativa; P97.5 llega a ${sgn(a975.slope_pct_per_decade)} %/déc (p ${pf(a975.mk_p)}, q ${pf(a975.mk_q)})`,
  `Solo el número de parches de P85 pasa FDR: ${sgn(np85.slope_pct_per_decade)} %/déc (q ${pf(np85.mk_q)}): más fragmentación, no más área`,
  "La intensidad media dentro de los parches no cambia",
  { text: `Estas series aún incluyen ${D.area_years[0]} y ${D.area_years[1]} (años incompletos)`, options: { color: C.accent3, bold: true } },
], { bullets: true, size: 13 });
source(s, "results/trend_significance.csv (notebook 05)");
s.addNotes(`Métricas de parche por año sobre umbrales fijos B0 (n = ${areaT("area_km2", "90").n} años, ${D.area_years[0]}–${D.area_years[1]}). El aumento del número de parches en P85 es el único resultado que pasa el FDR; en los años completos 2003–2024 baja a +17 %/década (benchmark/diagnostics). El área P97.5 está justo en p = 0,05 y hay que repetirla sin 2002 ni 2025: el máximo de la serie es 2025, año incompleto.`);

s = content("P90 y P97.5: series de área, intensidad y parches", SEC1);
fitImage(s, "P90/05_trends_p90.png", { x: 0.4, y: 1.3, w: 6.2, h: 3.9 }, "Métricas de parche por año sobre el umbral P90 con tendencias");
fitImage(s, "P97.5/05_trends_p97.5.png", { x: 6.75, y: 1.3, w: 6.2, h: 3.9 }, "Métricas de parche por año sobre el umbral P97.5 con tendencias");
[["90", 0.4], ["97.5", 6.75]].forEach(([p, x]) => {
  const a = areaT("area_km2", p), n = areaT("n_patches", p);
  chip(s, x + 0.1, 5.4, 2.9, 1.3, `Área ${P(p)}`, `${sgn(a.slope_pct_per_decade)} %/déc`, `p ${pf(a.mk_p)} · q ${pf(a.mk_q)}`, a.mk_p <= 0.05 ? C.accent2 : C.accent1);
  chip(s, x + 3.2, 5.4, 2.9, 1.3, `Nº de parches ${P(p)}`, `${sgn(n.slope_pct_per_decade)} %/déc`, `p ${pf(n.mk_p)} · q ${pf(n.mk_q)}`, C.accent4);
});
source(s, "figures/P90/05_trends_p90.png · figures/P97.5/05_trends_p97.5.png");
s.addNotes("Con el umbral fijo de P90 (1,06 mg m⁻³) el área ronda 450.000 km² y no tiene tendencia. Con P97.5 (4,61 mg m⁻³) el área de los núcleos más intensos pasa de ~100.000 a ~125.000 km² según la línea de Theil–Sen; el valor de 2025 es el máximo de la serie y es un año incompleto.");

// =====================================================================
// 2. REGÍMENES ESTACIONALES (08–09)
// =====================================================================
const SEC2 = "Regímenes P90 y P97.5";
divider(SEC2, "Regímenes estacionales en P90 y P97.5", "Notebooks 08–09 · HDBSCAN-PCA y K-means sobre el ciclo de 8 días");

// P90
const k90 = csum("90", "K-means"), h90 = csum("90", "HDBSCAN-PCA");
s = content("P90: tres regímenes estacionales en la costa", SEC2);
fitImage(s, "P90/08_seasonal_map_kmeans_P90.png", { x: 0.4, y: 1.3, w: 4.4, h: 5.5 }, "Mapa de clusters K-means en P90");
fitImage(s, "P90/08_seasonal_map_hdbscan_P90.png", { x: 4.85, y: 1.3, w: 4.4, h: 5.5 }, "Mapa de clusters HDBSCAN-PCA en P90");
noteCard(s, 9.45, 1.4, 3.45, 2.75, "K-means (izquierda)", [
  `Azul: sur, ~${num(k90[1].center_lat, 0)}°N`, `Verde: Cabo Blanco, ~${num(k90[2].center_lat, 0)}°N`, `Rojo: norte ~${num(k90[0].center_lat, 0)}°N e Iberia`,
], { bullets: true });
noteCard(s, 9.45, 4.3, 3.45, 2.5, "HDBSCAN-PCA (derecha)", [
  "Solo el núcleo Senegal–Cabo Blanco", `${pct(noisePct("90"))} de los píxeles queda como ruido`,
], { bullets: true, headColor: C.accent3 });
source(s, "figures/P90/08_seasonal_map_*_P90.png · results/cluster_summary_seasonal.csv");
s.addNotes(`K-means asigna todos los píxeles a uno de tres grupos: sur (C1, ${int(k90[1].n_pixels)} píxeles), Cabo Blanco (C2, ${int(k90[2].n_pixels)}) y norte (C0, ${int(k90[0].n_pixels)}, que incluye la costa ibérica y parte de Guinea porque comparten forma de ciclo). HDBSCAN solo agrupa las zonas densas: C0 ~${num(h90[0].center_lat)}°N (${int(h90[0].n_pixels)}), C1 ~${num(h90[1].center_lat)}°N (${int(h90[1].n_pixels)}) y C2 ~${num(h90[2].center_lat)}°N (${int(h90[2].n_pixels)}).`);

s = content("P90: el sur florece en primavera, el norte en otoño", SEC2);
fitImage(s, "P90/08_seasonal_cycles_kmeans_P90.png", { x: 0.5, y: 1.35, w: 7.6, h: 5.4 }, "Ciclos estacionales medios de los clusters K-means en P90");
noteCard(s, 8.5, 1.45, 4.35, 1.6, "Sur (azul, C1)", ["~6 mg m⁻³ de febrero a mayo; casi nada en verano"]);
noteCard(s, 8.5, 3.2, 4.35, 1.6, "Cabo Blanco (verde, C2)", ["Pulso corto en junio–julio (~6,5 mg m⁻³)"]);
noteCard(s, 8.5, 4.95, 4.35, 1.8, "Norte (rojo, C0)", ["Más constante; máximo en septiembre–noviembre (~6 mg m⁻³)"]);
source(s, "figures/P90/08_seasonal_cycles_kmeans_P90.png");
s.addNotes("Bandas: ±1 desviación estándar entre píxeles del cluster. Lo que distingue a los clusters es el momento del máximo: afloramiento de invierno–primavera en el sur, pulso de inicio de verano en Cabo Blanco y máximo otoñal en el norte.");

s = content("P90: ninguna tendencia de cluster supera la corrección FDR", SEC2);
fitImage(s, "P90/09_background_vs_seasonal_kmeans_P90.png", { x: 0.4, y: 1.3, w: 12.5, h: 4.15 }, "Fondo y amplitud estacional por año para los clusters K-means de P90");
{
  const b2 = t09("kmeans_P90", 2, "background_mean"), a1 = t09("kmeans_P90", 1, "seasonal_amplitude");
  const all = [...D.cluster_trends_09.kmeans_P90, ...D.cluster_trends_09.hdbscan_P90];
  chip(s, 0.6, 5.6, 3.9, 1.2, `Fondo · C2 Cabo Blanco (${num(b2.center_lat)}°N)`, `${sgn(b2.slope_per_decade, 2)} mg m⁻³/déc`, `p ${pf(b2.mk_p)} · q ${pf(b2.mk_q)}`);
  chip(s, 4.72, 5.6, 3.9, 1.2, `Amplitud · C1 sur (${num(a1.center_lat)}°N)`, `${sgn(a1.slope_per_decade, 2)} mg m⁻³/déc`, `p ${pf(a1.mk_p)} · q ${pf(a1.mk_q)}`);
  chip(s, 8.84, 5.6, 3.9, 1.2, "Tests con p < 0,05", `${all.filter((r) => r.mk_p < 0.05).length} de ${all.length}`, "K-means y HDBSCAN, 2003–2024", C.accent3);
}
source(s, "results/09_cluster_trends_{kmeans,hdbscan}_P90.csv");
s.addNotes("Figura K-means; líneas discontinuas = Theil–Sen. El fondo medio es ~1,0 mg m⁻³ en el sur (C1), ~1,4 en Cabo Blanco (C2) y ~3,0 en el norte (C0), frente a picos de 5–6 mg m⁻³. El más cercano a la significación es un ligero aumento del fondo en Cabo Blanco.");

// P97.5
const h975 = csum("97.5", "HDBSCAN-PCA"), k975 = csum("97.5", "K-means");
s = content("P97.5: dos núcleos, Senegal–Mauritania y Cabo Blanco–norte", SEC2);
fitImage(s, "P97.5/08_seasonal_map_hdbscan_P97.5.png", { x: 0.4, y: 1.3, w: 4.4, h: 5.5 }, "Mapa de clusters HDBSCAN-PCA en P97.5");
fitImage(s, "P97.5/08_seasonal_map_kmeans_P97.5.png", { x: 4.85, y: 1.3, w: 4.4, h: 5.5 }, "Mapa de clusters K-means en P97.5");
noteCard(s, 9.45, 1.4, 3.45, 2.75, "HDBSCAN-PCA (izquierda)", [
  `Azul: sur, ~${num(h975[1].center_lat)}°N`, `Rojo: Cabo Blanco y norte, ~${num(h975[0].center_lat)}°N`, `Solo ${pct(noisePct("97.5"))} de ruido`,
], { bullets: true });
noteCard(s, 9.45, 4.3, 3.45, 2.5, "K-means (derecha)", [
  "Mismos dos núcleos", `Añade un grupo intermedio, ~${num(k975[0].center_lat)}°N`,
], { bullets: true });
source(s, "figures/P97.5/08_seasonal_map_*_P97.5.png · results/cluster_summary_seasonal.csv");
s.addNotes(`En P97.5 la selección se concentra en la franja costera más productiva. HDBSCAN separa dos grupos: C1 sur (${int(h975[1].n_pixels)} píxeles) y C0 Cabo Blanco–norte (${int(h975[0].n_pixels)}). K-means coincide y añade un grupo intermedio (C0, ${int(k975[0].n_pixels)} píxeles) con máximo en junio.`);

s = content("P97.5: el sur y el norte están en antifase", SEC2);
fitImage(s, "P97.5/08_seasonal_cycles_hdbscan_P97.5.png", { x: 0.5, y: 1.35, w: 7.6, h: 5.4 }, "Ciclos estacionales medios de los clusters HDBSCAN-PCA en P97.5");
noteCard(s, 8.5, 1.45, 4.35, 2.0, "Sur (azul, C1)", ["10–13 mg m⁻³ de febrero a mayo", "Cae por debajo de 2 en verano"], { bullets: true });
noteCard(s, 8.5, 3.6, 4.35, 2.0, "Norte (rojo, C0)", ["4–5 mg m⁻³ en invierno", "Máximo de 10–11 en septiembre–noviembre"], { bullets: true });
noteCard(s, 8.5, 5.75, 4.35, 1.0, "Cruce en junio (día ~170)", []);
source(s, "figures/P97.5/08_seasonal_cycles_hdbscan_P97.5.png");
s.addNotes("Cuando el sur está en su máximo (primavera), el norte está en su mínimo, y al revés en otoño: coherente con la migración estacional del afloramiento a lo largo de la costa africana.");

s = content("P97.5: sin tendencias tras FDR; el sur tiende a bajar", SEC2);
fitImage(s, "P97.5/09_background_vs_seasonal_hdbscan_P97.5.png", { x: 0.4, y: 1.3, w: 12.5, h: 4.15 }, "Fondo y amplitud estacional por año para los clusters HDBSCAN-PCA de P97.5");
{
  const a1 = t09("hdbscan_P97.5", 1, "seasonal_amplitude"), pk = t09("kmeans_P97.5", 2, "peak_mean");
  const bgN = m09("hdbscan_P97.5").filter((r) => r.cluster === 0 && r.year >= 2023);
  const bgNm = bgN.reduce((a, r) => a + r.background_mean, 0) / bgN.length;
  chip(s, 0.6, 5.6, 3.9, 1.2, `Amplitud · C1 sur (${num(a1.center_lat)}°N)`, `${sgn(a1.slope_per_decade, 2)} mg m⁻³/déc`, `p ${pf(a1.mk_p)} · q ${pf(a1.mk_q)}`);
  chip(s, 4.72, 5.6, 3.9, 1.2, `Pico · K-means sur (${num(pk.center_lat)}°N)`, `${sgn(pk.slope_per_decade, 2)} mg m⁻³/déc`, `p ${pf(pk.mk_p)} · q ${pf(pk.mk_q)}`);
  chip(s, 8.84, 5.6, 3.9, 1.2, "Fondo · C0 norte, 2023–24", `~${num(bgNm)} mg m⁻³`, "máximo de la serie; por confirmar", C.accent3);
}
source(s, "results/09_cluster_{trends,metrics}_{hdbscan,kmeans}_P97.5.csv");
s.addNotes("Figura HDBSCAN-PCA, años completos 2003–2024. El fondo es ~1,7 mg m⁻³ en el sur (C1) y ~4,1 en el norte (C0), donde el afloramiento es casi permanente. En el sur el pico y la amplitud bajan ~10–14 % por década; en K-means el mismo núcleo sur llega a p ≈ 0,03–0,05, pero nada pasa el FDR. El fondo del norte sube en 2023–2024 al máximo de la serie; ESA-CCI no sirve para confirmarlo (ver deriva, sección 5).");

s = content("P90 frente a P97.5", SEC2);
{
  const cnt = (p) => { const a = [...D.cluster_trends_09[`kmeans_P${p}`], ...D.cluster_trends_09[`hdbscan_P${p}`]]; return `${fdrCount(a)} de ${a.length}`; };
  const a90 = areaT("area_km2", "90"), n90 = areaT("n_patches", "90"), n975 = areaT("n_patches", "97.5");
  const rows = [[TH(""), TH("P90"), TH("P97.5")],
    ["Píxeles y umbral", `${int(nPix("90"))} · ${num(D.thresholds["90"], 2)} mg m⁻³`, `${int(nPix("97.5"))} · ${num(D.thresholds["97.5"], 2)} mg m⁻³`],
    ["Clusters HDBSCAN-PCA", `${D.hdbscan_noise["90"].k}, con ${pct(noisePct("90"))} de ruido`, `${D.hdbscan_noise["97.5"].k}, con ${pct(noisePct("97.5"))} de ruido`],
    ["Regiones identificadas", "Sur, Cabo Blanco, norte", "Sur y Cabo Blanco–norte"],
    ["Tendencias de cluster (FDR)", cnt("90"), cnt("97.5")],
    ["Área sobre el umbral", `${sgn(a90.slope_pct_per_decade)} %/déc (p ${pf(a90.mk_p)})`, `${sgn(a975.slope_pct_per_decade)} %/déc (p ${pf(a975.mk_p)})`],
    ["Número de parches", `${sgn(n90.slope_pct_per_decade)} %/déc (p ${pf(n90.mk_p)})`, `${sgn(n975.slope_pct_per_decade)} %/déc (p ${pf(n975.mk_p)})`],
  ].map((r, i) => (i === 0 ? r : r.map((c, j) => TD(c, { bold: j === 0, align: j === 0 ? "left" : "center", fill: { color: i % 2 ? "EAF2F1" : "FFFFFF" } }))));
  s.addTable(rows, TABLE({ x: 0.6, y: 1.45, w: 8.3, colW: [3.1, 2.6, 2.6], rowH: 0.6, fontSize: 14, border: { type: "none" } }));
}
noteCard(s, 9.2, 1.45, 3.6, 4.35, "Lectura", [
  "P97.5 da clusters más limpios y fáciles de interpretar",
  "P90 cubre más superficie, pero HDBSCAN deja fuera la mayoría de píxeles",
  "Ninguno de los dos muestra tendencias robustas",
], { bullets: true });
source(s, "results/09_cluster_trends_*.csv · results/trend_significance.csv");
s.addNotes("P97.5 ofrece una separación más clara (dos núcleos en antifase, poco ruido). P90 describe mejor la extensión del sistema. Para P95, el percentil de los notebooks 11–20, ver las secciones siguientes y el anexo.");

// =====================================================================
// 3. TENDENCIAS POR PÍXEL (10)
// =====================================================================
const SEC3 = "Tendencias por píxel";
divider(SEC3, "Tendencias por píxel", "Notebook 10 · Theil–Sen + Mann–Kendall por celda de 0,25°, FDR sobre cada mapa");

s = content("Por píxel: el sur baja y el norte sube, pero nada pasa FDR", SEC3);
fitImage(s, "pixel_trends/10_modis_025_trend_maps.png", { x: 0.4, y: 1.25, w: 7.9, h: 5.6 }, "Mapas de tendencia MODIS 2003–2024 en celdas de 0,25° para fondo, pico, amplitud y media anual");
{
  const bands = ["12–17°N south", "17–21.5°N Cape Blanc", "21.5–26°N north", "26–32°N Morocco", "32–45°N Gulf of Cadiz–Iberia"];
  const bandEs = { "12–17°N south": "12–17°N sur", "17–21.5°N Cape Blanc": "17–21,5°N C. Blanco", "21.5–26°N north": "21,5–26°N norte",
    "26–32°N Morocco": "26–32°N Marruecos", "32–45°N Gulf of Cadiz–Iberia": "32–45°N Cádiz–Iberia" };
  const M = [["background_mean", "Fondo"], ["peak_mean", "Pico"], ["annual_mean", "Media"]];
  const rows = [[TH("Banda (dominio ≥ P85)", { align: "left" }), ...M.map((m) => TH(m[1]))]];
  bands.forEach((b) => rows.push([TD(bandEs[b], { align: "left" }), ...M.map(([m]) => {
    const v = pixBand(m, b).median_pct_per_decade;
    return TD(sgn(v), { bold: Math.abs(v) >= 9, color: v <= -9 ? C.accent3 : v >= 9 ? C.accent1 : C.text1 });
  })]));
  s.addTable(rows, TABLE({ x: 8.5, y: 1.35, w: 4.35, colW: [1.95, 0.8, 0.8, 0.8], rowH: 0.38, fontSize: 11 }));
}
{
  const allArea = D.pixel_regions.filter((r) => r.band === "all (10–45°N)");
  const maxFdr = Math.max(...allArea.map((r) => r.pct_area_fdr_pos + r.pct_area_fdr_neg));
  noteCard(s, 8.5, 3.85, 4.35, 2.95, "Lectura", [
    "Mediana de la tendencia (% por década) de las celdas de cada banda",
    "Sur: pico y amplitud −12 %/déc; norte (21,5–26°N): +11 %/déc en fondo, pico y media",
    { text: `Área con FDR q < 0,05: ${num(maxFdr)} % en todas las métricas`, options: { bold: true, color: C.accent3 } },
  ], { bullets: true, size: 12 });
}
source(s, "results/10_pixel_trends_regions.csv · figures/pixel_trends/10_modis_025_trend_maps.png");
s.addNotes("Celdas de 0,25° (MODIS agregado). Puntos en el mapa: BH-FDR q < 0,05 sobre cada mapa; no hay ninguno. Con q < 0,10 aparece un 3,4 % del área en el fondo y un 6 % en la media anual. El patrón espacial (sur negativo, norte positivo) es el mismo que en las regiones.");

s = content("MODIS y ESA-CCI no coinciden dentro del afloramiento", SEC3);
fitImage(s, "pixel_trends/10_peak_mean_modis_vs_esa_025.png", { x: 0.4, y: 1.25, w: 5.6, h: 5.6 }, "Tendencia del pico por celda: MODIS frente a ESA-CCI en celdas de 0,25°");
{
  const M = [["background_mean", "Fondo"], ["peak_mean", "Pico"], ["seasonal_amplitude", "Amplitud"], ["annual_mean", "Media"]];
  const pc = (m, scope) => D.pixel_products.find((r) => r.pair === "modis_025 vs esa_025" && r.metric === m && r.scope === scope);
  const rows = [[TH("Métrica", { align: "left" }), TH("Todas las celdas\nr · signo igual"), TH("Afloramiento (≥ P85)\nr · signo igual"), TH("Mediana afloramiento\nMODIS / ESA")]];
  M.forEach(([m, l]) => {
    const a = pc(m, "all bins"), u = pc(m, "upwelling domain (MODIS P85)");
    rows.push([TD(l, { align: "left", bold: true }), TD(`${num(a.pearson_r, 2)} · ${pct(a.sign_agreement_pct)}`),
      TD(`${num(u.pearson_r, 2)} · ${pct(u.sign_agreement_pct)}`, { bold: true, color: C.accent3 }),
      TD(`${sgn(u.median_modis)} / ${sgn(u.median_esa)}`)]);
  });
  s.addTable(rows, TABLE({ x: 6.25, y: 1.35, w: 6.6, colW: [1.3, 1.8, 1.9, 1.6], rowH: 0.5, fontSize: 12 }));
}
noteCard(s, 6.25, 4.2, 6.6, 2.6, "Lectura", [
  "En mar abierto (Chl baja) los dos productos dan el mismo mapa de tendencias",
  "En el afloramiento la correlación cae a ~0,4–0,5 y el signo coincide en ~60 % de las celdas: MODIS sube, ESA-CCI baja",
  "La sección 5 muestra que es deriva entre productos en aguas ricas",
], { bullets: true, size: 13 });
source(s, "results/10_pixel_trends_product_comparison.csv");
s.addNotes("Comparación celda a celda en la malla de 0,25° (6.772 celdas; 905 dentro del dominio MODIS ≥ P85). Mediana de tendencias en % por década.");

// =====================================================================
// 4. REGIONALIZACIONES (11, 12, 15)
// =====================================================================
const SEC4 = "Regionalizaciones";
divider(SEC4, "Otras regionalizaciones y comparación de métodos", "Notebooks 11, 12 y 15 · GMM, Ward espacial, SOM · P95");

s = content("GMM: tres regímenes con forma + amplitud (P95)", SEC4);
fitImage(s, "P95/11_gmm_map_cycles_shape_amp_P95.png", { x: 0.4, y: 1.25, w: 7.9, h: 5.6 }, "Mapa y ciclos estacionales de los tres regímenes GMM con forma y amplitud en P95");
{
  const g = D.gmm_summary.filter((r) => r.percentile === 95 && r.features === "shape+amp");
  const rows = [[TH("Régimen", { align: "left" }), TH("Píxeles"), TH("Lat °N"), TH("Máximo"), TH("Pico / valle mg m⁻³")]];
  g.forEach((r) => { const code = `C${r.cluster}`; const name = REG.find((x) => x.startsWith(code));
    rows.push([regCell(name), TD(int(r.n)), TD(num(r.lat_mean)), TD(doyMonth(r.peak_doy)), TD(`${num(r.peak_chl)} / ${num(r.trough_chl, 2)}`)]); });
  s.addTable(rows, TABLE({ x: 8.5, y: 1.35, w: 4.35, colW: [1.4, 0.7, 0.6, 0.65, 1.0], rowH: 0.45, fontSize: 11 }));
  const kk = D.gmm_k.find((r) => r.percentile === 95 && r.features === "shape+amp" && r.chosen);
  noteCard(s, 8.5, 3.4, 4.35, 3.4, "Cómo se obtiene", [
    "Ciclo log10 suavizado con 3 armónicos (rellena huecos)",
    "PCA de la forma + amplitud estacional",
    `Mezcla gaussiana, k = ${kk ? kk.k : 3} por el codo del BIC`,
    "Base de los regímenes C0/C1/C2 de los notebooks 13 y 17–20",
  ], { bullets: true, size: 12 });
}
source(s, "results/11_gmm_summary.csv · figures/P95/11_gmm_map_cycles_shape_amp_P95.png");
s.addNotes("C0 sur primavera: valle muy bajo y pico en abril (afloramiento estacional fuerte). C1 sur invierno: máximo en febrero y valle alto (plataforma de Senegal–Guinea). C2 norte permanente: clorofila alta todo el año con máximo en otoño. Estos tres regímenes son los que se usan en los análisis de núcleos.");

s = content("Ward espacial y SOM encuentran las mismas regiones", SEC4);
fitImage(s, "P95/12_ward_k4_P95.png", { x: 0.4, y: 1.25, w: 6.2, h: 4.0 }, "Ward espacial k = 4 en P95: mapa y ciclos");
fitImage(s, "P95/12_som_shape_amp_P95.png", { x: 6.75, y: 1.25, w: 6.2, h: 4.0 }, "SOM 4×5 con forma y amplitud en P95: mapa y ciclos");
{
  const e = D.ward_som_eval.filter((r) => r.percentile === 95);
  const w3 = e.find((r) => r.method === "spatial Ward" && r.features === "shape+amp" && r.k === 3);
  const so = e.find((r) => r.method.startsWith("SOM") && r.features === "shape+amp");
  noteCard(s, 0.5, 5.45, 6.0, 1.4, "Ward espacial (izquierda)", [
    `Solo une píxeles vecinos; forma + amplitud k = 3: ARI ${num(w3["ARI vs GMM (11)"], 2)} con GMM`,
  ], { size: 13 });
  noteCard(s, 6.85, 5.45, 6.0, 1.4, "SOM 4×5 → 3 grupos (derecha)", [
    `Forma + amplitud: ARI ${num(so["ARI vs GMM (11)"], 2)} con GMM y ${num(so["ARI vs K-means (08)"], 2)} con K-means`,
  ], { size: 13 });
}
source(s, "results/12_evaluation.csv · figures/P95/12_ward_k4_P95.png · figures/P95/12_som_shape_amp_P95.png");
s.addNotes("ARI = índice de Rand ajustado (1 = misma partición). Con las variables de forma + amplitud, Ward espacial y SOM reproducen los tres regímenes del GMM; con el ciclo log10 bruto aparecen Cabo Blanco como región propia y el norte se parte en dos.");

s = content("Los regímenes son los mismos con todos los métodos (P95)", SEC4);
{
  const regs = ["south spring", "south winter", "south autumn", "Cape Blanc early summer", "north permanent"];
  const rr = D.method_regions["95"];
  const methods = [...new Set(rr.map((r) => r.method))];
  const rows = [[TH("Método", { align: "left" }), ...regs.map((r) => TH(REGIME_ES[r]))]];
  methods.forEach((m) => rows.push([TD(methodEs(m), { align: "left" }), ...regs.map((g) => {
    const c = rr.filter((r) => r.method === m && r.regime === g);
    return c.length ? TD(c.map((r) => `${num(r.lat_mean)}°N`).join(" · "), { color: g === "north permanent" ? RC.C2 : g === "south spring" ? RC.C0 : C.text1 })
      : TD("—", { color: C.accent5 });
  })]));
  s.addTable(rows, TABLE({ x: 0.5, y: 1.3, w: 12.35, colW: [3.35, 1.7, 1.7, 1.7, 2.0, 1.9], rowH: 0.4, fontSize: 11 }));
}
textBox(s, [{ text: "Latitud media de cada región, asignada a un régimen por latitud y mes del máximo. Sur primavera y norte permanente aparecen en los 11 métodos.", options: { fontSize: 12, color: C.accent5 } }],
  { x: 0.5, y: 6.35, w: 12.3, h: 0.5 });
source(s, "results/15_method_regions_P95.csv");
s.addNotes("Notebook 15 empareja las regiones de cada método por régimen (sur primavera, sur invierno, sur otoño, Cabo Blanco inicio de verano, norte permanente) a partir de la latitud y el mes del máximo. Esto permite comparar tendencias entre métodos.");

s = content("Mismo procedimiento, 11 regionalizaciones: nada pasa FDR", SEC4);
fitImage(s, "P95/15_method_trends_P95.png", { x: 0.4, y: 1.25, w: 8.3, h: 5.6 }, "Tendencias MODIS 2003–2024 de las regiones de P95 por método con intervalos de confianza");
{
  const rows = [[TH("Percentil"), TH("Tests"), TH("p < 0,05"), TH("q < 0,05")]];
  ["90", "95", "97.5"].forEach((p) => { const c = D.method_counts[p];
    rows.push([TD(P(p), { bold: true }), TD(c.tests), TD(c.p05), TD(c.q05, { bold: true, color: C.accent3 })]); });
  s.addTable(rows, TABLE({ x: 8.9, y: 1.35, w: 3.95, colW: [1.0, 0.95, 1.0, 1.0], rowH: 0.42, fontSize: 12 }));
  const all = Object.values(methodSig).flat().filter((r) => r.in_family);
  const nN = all.filter((r) => r.regime === "north permanent" && r.slope_pct_per_decade > 0).length;
  const nS = all.filter((r) => r.regime.startsWith("south") && r.slope_pct_per_decade < 0).length;
  noteCard(s, 8.9, 3.25, 3.95, 3.55, "Los p < 0,05 (dentro de la familia)", [
    { text: `${nN}: subida del fondo del norte permanente (+6 a +13 %/déc)`, options: { color: RC.C2 } },
    { text: `${nS}: bajada del pico o la amplitud del sur (−12 a −23 %/déc)`, options: { color: RC.C0 } },
    `Ninguno con el signo contrario`,
  ], { bullets: true, size: 13 });
}
source(s, "results/15_method_trends_P{90,95,97.5}.csv · figures/P95/15_method_trends_P95.png");
s.addNotes("FDR dentro de cada método sobre regiones × (fondo, pico, amplitud); la media anual se informa pero queda fuera de la familia. Los métodos comparten píxeles, así que sus tests no son independientes: el resultado es la coherencia del signo, no su número.");

// =====================================================================
// 5. MODIS vs ESA-CCI (13, 14)
// =====================================================================
const SEC5 = "MODIS frente a ESA-CCI";
divider(SEC5, "MODIS frente a ESA-CCI", "Notebooks 13 y 14 · tendencias de los núcleos GMM y deriva entre productos");

s = content("Núcleos GMM: MODIS sin tendencias, ESA-CCI con caídas fuertes", SEC5);
fitImage(s, "P95/13_core_trends_P95.png", { x: 0.4, y: 1.25, w: 6.6, h: 5.6 }, "Series anuales de fondo, pico y amplitud de los núcleos GMM, MODIS y ESA-CCI");
{
  const M = [["peak_mean", "Pico"], ["background_mean", "Fondo"], ["seasonal_amplitude", "Amplitud"]];
  const rows = [[TH("Régimen", { align: "left" }), TH("Métrica"), TH("MODIS\n2003–2024"), TH("ESA-CCI\n2003–2024"), TH("ESA-CCI\n1998–2024")]];
  REG.forEach((r) => M.forEach(([m, l], i) => {
    const a = coreT("MODIS-Aqua", r, "core", m), b = coreT("ESA-CCI 2003-2024", r, "core", m), c = coreT("ESA-CCI 1998-2024", r, "core", m);
    rows.push([i === 0 ? regCell(r) : TD(""), TD(l), trendCell(a.slope_pct_per_decade, a.mk_p, a.mk_q),
      trendCell(b.slope_pct_per_decade, b.mk_p, b.mk_q), trendCell(c.slope_pct_per_decade, c.mk_p, c.mk_q)]);
  }));
  s.addTable(rows, TABLE({ x: 7.2, y: 1.3, w: 5.65, colW: [1.45, 0.85, 1.1, 1.1, 1.15], rowH: 0.47, fontSize: 11 }));
  textBox(s, [{ text: MARKS, options: { fontSize: 10, color: C.accent5 } }], { x: 7.2, y: 6.45, w: 5.65, h: 0.45 });
}
source(s, "results/13_core_trends_P95.csv");
s.addNotes("Núcleos GMM de P95 (ruido excluido). ESA-CCI en las mismas regiones (píxel MODIS más cercano). MODIS: nada significativo. ESA-CCI: caídas de pico y amplitud de −16 a −36 %/década que pasan FDR en los tres regímenes. Además, el notebook 19 mostró que el 'GMM core' cubre el 93 % de P95: son tendencias del régimen, no de un núcleo de afloramiento.");

s = content("La caída de ESA-CCI es deriva del producto en aguas ricas", SEC5);
fitImage(s, "comparison/14_modis_esa_drift.png", { x: 0.4, y: 1.25, w: 7.6, h: 3.3 }, "Razón ESA-CCI/MODIS por clase de clorofila, fracción de datos válidos y tendencias por producto");
{
  const rows = [[TH("Clase MODIS (mg m⁻³)", { align: "left" }), TH("Razón media"), TH("Tendencia razón"), TH("Ruptura")]];
  D.drift_ratio.forEach((r) => {
    const isCore = r.group.startsWith("core");
    rows.push([TD(isCore ? RNAME[r.group.replace("core ", "")].replace(/^C\d /, (m) => "núcleo " + m) : r.group.replace(".", ","),
      { align: "left", bold: isCore, color: isCore ? RC[r.group.slice(5, 7)] : C.text1 }),
      TD(num(r.mean_ratio, 2)), trendCell(r.ratio_trend_pct_per_decade, r.mk_p, null),
      TD(r.pettitt_p < 0.05 ? `${r.pettitt_break_first_year}` : "—", { color: r.pettitt_p < 0.05 ? C.text1 : C.accent5 })]);
  });
  s.addTable(rows, TABLE({ x: 8.2, y: 1.3, w: 4.65, colW: [1.75, 0.85, 1.15, 0.9], rowH: 0.44, fontSize: 10.5 }));
}
noteCard(s, 0.5, 4.75, 7.5, 2.05, "Lectura", [
  `ESA/MODIS es ~1 en aguas pobres y estable; con Chl > 2,5 mg m⁻³ la razón cae ${num(Math.abs(drift25.ratio_trend_pct_per_decade), 0)}–${num(Math.abs(driftHi.ratio_trend_pct_per_decade), 0)} %/década, con ruptura en ${drift25.pettitt_break_first_year} (fin de MERIS)`,
  { text: "Con la misma muestra, MODIS no tiene tendencia y ESA-CCI cae: ESA-CCI no sirve para tendencias de núcleo", options: { bold: true, color: C.accent3 } },
], { bullets: true, size: 13 });
source(s, "results/14_ratio_by_class.csv · figures/comparison/14_modis_esa_drift.png");
s.addNotes("Celda-mes emparejadas en 0,25°. Ruptura = primer año tras el cambio de Pettitt (p < 0,05). El paso de la versión de procesado de MODIS en 2021 no es significativo en ninguna clase. Las caídas de ESA-CCI de la diapositiva anterior coinciden con esta deriva: se deben al producto combinado (cambio de sensores tras 2012), no al océano.");

// =====================================================================
// 6. NÚCLEOS DE AFLORAMIENTO (17, 19)
// =====================================================================
const SEC6 = "Núcleos de afloramiento";
divider(SEC6, "Núcleos de afloramiento", `Notebooks 17 y 19 · núcleo dentro de cada régimen GMM · P95 (${num(D.thresholds["95"], 2)} mg m⁻³)`);

s = content("Cómo se detecta el núcleo dentro de cada régimen", SEC6);
card(s, 0.5, 1.35, 6.1, 5.45);
textBox(s, [
  head("Variables por píxel (8 días, 2003–2024, umbral B0 P95)"),
  ...bullets(["Persistencia: fracción de imágenes con Chl ≥ umbral",
    "Recurrencia: fracción de imágenes en un parche de alta Chl conectado a la costa",
    "Meses de temporada al año; log10 de la mediana y del P90"], 13, 4),
  gap,
  head("Dos definiciones (fijadas antes de ejecutar)"),
  ...bullets(["A: GMM con k = 2 dentro de cada régimen; núcleo = componente con más recurrencia",
    "B: puntos calientes Getis–Ord Gi* de la recurrencia (radio 0,15°, BH-FDR q < 0,05)",
    "Regímenes: GMM forma+amplitud P95 (C0 sur primavera, C1 sur invierno, C2 norte permanente)"], 13, 4),
], { x: 0.7, y: 1.5, w: 5.75, h: 5.2 });
fitImage(s, "P95/17_cores_features_P95.png", { x: 6.85, y: 1.35, w: 6.0, h: 5.45 },
  "Recurrencia frente a log10 de la mediana de Chl por régimen, núcleo A en color, resto en gris, Gi* marcado");
source(s, "notebooks/17_upwelling_cores.py · figures/P95/17_cores_features_P95.png");
s.addNotes("Los clusters estacionales separan el momento de la floración; núcleo y periferia a la misma latitud comparten ese momento. Por eso el núcleo se define por intensidad y persistencia dentro de cada régimen.");

s = content("Núcleos A y B: estructura a través de la plataforma", SEC6);
fitImage(s, "P95/17_cores_maps_P95.png", { x: 0.4, y: 1.25, w: 6.3, h: 5.7 }, "Mapas de persistencia, recurrencia, núcleo A y núcleo B");
{
  const rows = [[TH("Régimen", { align: "left" }), TH("Píxeles"), TH("Núcleo A"), TH("Núcleo B"), TH("Jaccard A–B"), TH("k BIC")]];
  N.cores_summary.forEach((r) => rows.push([regCell(r.regime), TD(int(r.n_pixels)), TD(pct(r.core_A_pct, 1)),
    TD(pct(r.core_B_pct, 1)), TD(num(r.jaccard_A_B, 2)), TD(r.bic_best_k)]));
  s.addTable(rows, TABLE({ x: 6.95, y: 1.35, w: 5.9, colW: [1.75, 0.8, 0.85, 0.85, 0.95, 0.7], rowH: 0.42, fontSize: 11 }));
}
const bicK = [...new Set(N.cores_summary.map((r) => r.bic_best_k))];
noteCard(s, 6.95, 3.35, 5.9, 3.45, "Lectura", [
  "B (Gi*) hace lo esperado: banda interna 15–18,5°N, Cabo Blanco–Banc d’Arguin y franja costera hasta 25°N, plataforma de Bijagós/Guinea",
  { text: "A no: el GMM k = 2 separa por forma de la distribución, no por intensidad", options: { color: C.accent3 } },
  bicK.length === 1 ? `BIC prefiere k = ${bicK[0]} en los tres regímenes: k = 2 está impuesto` : `BIC prefiere k = ${bicK.join("/")}: k = 2 está impuesto`,
], { bullets: true, size: 13 });
source(s, "results/17_cores_summary_P95.csv · figures/P95/17_cores_maps_P95.png");
s.addNotes("Persistencia y recurrencia son casi idénticas a P95 porque el dominio P95 está pegado a la costa.");

s = content("Tendencias núcleo frente a resto (Gi*, definición B)", SEC6);
fitImage(s, "P95/17_cores_trends_B_P95.png", { x: 0.4, y: 1.25, w: 7.0, h: 5.7 }, "Series anuales núcleo y resto por régimen con tendencias Theil–Sen, definición B");
{
  const M = [["annual_mean", "Media"], ["peak_mean", "Pico"], ["background_mean", "Fondo"], ["seasonal_amplitude", "Amplitud"]];
  const rows = [[TH("Régimen", { align: "left" }), TH(""), ...M.map((m) => TH(m[1]))]];
  REG.forEach((r) => ["core", "rest"].forEach((st) => rows.push([st === "core" ? regCell(r) : TD(""),
    TD(st === "core" ? "núcleo" : "resto", { color: C.accent5 }),
    ...M.map(([m]) => { const t = giT(r, st, m); return trendCell(t.slope_pct_per_decade, t.mk_p, t.mk_q); })])));
  s.addTable(rows, TABLE({ x: 7.6, y: 1.35, w: 5.25, colW: [1.45, 0.7, 0.775, 0.775, 0.775, 0.775], rowH: 0.5, fontSize: 11 }));
}
textBox(s, [
  { text: MARKS + (fdrCount(N.cores_trends) ? "" : " Ninguna pasa FDR."), options: { fontSize: 10.5, color: C.accent5, breakLine: true } },
  { text: "Norte: sube la periferia, el núcleo es estable. Sur: el pico cae más en el núcleo.", options: { fontSize: 13, bold: true, color: C.text2 } },
], { x: 7.6, y: 5.0, w: 5.25, h: 1.6 });
source(s, "results/17_cores_trends_P95.csv");
s.addNotes("FDR por definición sobre regímenes × núcleo/resto × (pico, fondo, amplitud); la media anual queda fuera de la familia. La caída del pico en C1 se revisa con la SST: viene de la plataforma cálida, no del afloramiento.");

s = content("¿Qué detección del núcleo es mejor? Cuatro candidatas a P95", SEC6);
const det = Object.fromEntries(N.detection.map((r) => [r.definition, r]));
{
  const defs = ["GMM core (11)", "A two-level GMM", "B Gi* hotspot", "P97.5 threshold"];
  const lab = { "GMM core (11)": "GMM core (11/13)", "A two-level GMM": "A (GMM k = 2)", "B Gi* hotspot": "B (Gi*)", "P97.5 threshold": "Umbral P97.5" };
  const rows = [[TH("Criterio", { align: "left" }), ...defs.map((dd) => TH(lab[dd]))]];
  const add = (label, fn, o = {}) => rows.push([TD(label, { align: "left" }), ...defs.map((dd) => TD(fn(det[dd]), o.cell ? o.cell(det[dd]) : {}))]);
  add("% de los píxeles P95", (r) => pct(r.pct_of_P95));
  add("Parches conectados (0,15°)", (r) => r.n_patches);
  ["C0", "C1", "C2"].forEach((c) => add(`${c}: distancia a costa núcleo / resto (km)`, (r) => r[`${c} dist core/rest km`]));
  ["C0", "C1", "C2"].forEach((c) => add(`${c}: AUC agua fría (OISST)`, (r) => num(r[`${c} AUC UI_SST`], 2),
    { cell: (r) => ({ bold: r[`${c} AUC UI_SST`] >= 0.8, color: r[`${c} AUC UI_SST`] >= 0.8 ? C.accent1 : r[`${c} AUC UI_SST`] < 0.4 ? C.accent3 : C.text1 }) }));
  ["C0", "C1", "C2"].forEach((c) => add(`${c}: AUC log Chl`, (r) => num(r[`${c} AUC logChl`], 2)));
  s.addTable(rows, TABLE({ x: 0.5, y: 1.3, w: 8.6, colW: [3.0, 1.4, 1.4, 1.4, 1.4], rowH: 0.4, fontSize: 11.5 }));
}
card(s, 9.35, 1.3, 3.5, 5.5);
textBox(s, [
  head("Sin verdad de referencia"),
  { text: "AUC = probabilidad de que un píxel del núcleo tenga más valor que uno del resto del mismo régimen (0,5 = sin diferencia). La SST es independiente de la clorofila.", options: { fontSize: 12, breakLine: true, paraSpaceAfter: 8 } },
  head("Lectura"),
  ...bullets([{ text: "GMM core no es un núcleo: en C0 tiene menos Chl y está más lejos de costa", options: { color: C.accent3 } },
    "A, B y P97.5 rinden igual donde se puede comprobar (C0)", "B da los parches más compactos"], 12, 4),
], { x: 9.5, y: 1.45, w: 3.2, h: 5.25 });
source(s, "results/19_core_detection_P95.csv");
s.addNotes("Consecuencia: las 'tendencias de núcleo' del notebook 13 son tendencias de cada régimen sin los píxeles de transición, no de un núcleo de afloramiento.");

s = content("A y B son relativos: su núcleo cambia con el percentil", SEC6);
{
  const lab = { "GMM core (11)": "GMM core (11/13)", "A two-level GMM": "A (GMM k = 2)", "B Gi* hotspot": "B (Gi*)" };
  const rows = [[TH("Detección", { align: "left" }), TH("Comparación"), TH("% núcleo en el 1.º"), TH("% núcleo en el 2.º"), TH("Jaccard"), TH("Acuerdo")]];
  N.stability.forEach((r, i) => rows.push([i % 3 === 0 ? TD(lab[r.definition], { align: "left", bold: true }) : TD(""),
    TD(r.pair), TD(pct(r.core_pct_a)), TD(pct(r.core_pct_b)),
    TD(num(r.jaccard, 2), { bold: r.pair === "P90 vs P97.5", color: r.pair === "P90 vs P97.5" && r.jaccard < 0.5 ? C.accent3 : C.text1 }), TD(pct(r.agreement_pct))]));
  s.addTable(rows, TABLE({ x: 0.5, y: 1.3, w: 8.0, colW: [1.9, 1.4, 1.25, 1.25, 1.0, 1.2], rowH: 0.42, fontSize: 11.5 }));
}
card(s, 8.75, 1.3, 4.1, 5.5);
textBox(s, [
  head(`Sobre los ${int(nPix("97.5"))} píxeles comunes a P90, P95 y P97.5`),
  ...bullets(["A y B marcan como núcleo la mayoría de esos píxeles a P90 y solo un tercio a P97.5",
    "Son “el tercio superior de lo que se les dé”: núcleo relativo", "El GMM core es estable, pero porque cubre casi todo",
    { text: "Un umbral fijo (P95 → P97.5 → P99) es absoluto y anidado por construcción", options: { bold: true, color: C.accent1 } }], 13, 6),
  gap, head("Propuesta"),
  { text: "Núcleo = percentil fijo superior dentro de cada régimen (+ máscara SST); B como limpieza espacial; descartar A.", options: { fontSize: 13 } },
], { x: 8.9, y: 1.45, w: 3.85, h: 5.25 });
source(s, "results/19_core_stability.csv");
s.addNotes("El número de píxeles comunes es el dominio P97.5, que está contenido en P95 y P90.");

// =====================================================================
// 7. CLOROFILA × SST (17, 20, 21)
// =====================================================================
const SEC7 = "Clorofila × SST";
divider(SEC7, "Clorofila × SST: núcleo = Chl alta y agua fría", "Notebooks 17 (NOAA OISST 0,25°), 20 (MODIS-Aqua SST 4 km, 8 días) y 21 (α_UI, tendencia costa–mar adentro)");

s = content("Comprobación con OISST: ¿el núcleo es agua fría?", SEC7);
fitImage(s, "P95/17_cores_sst_P95.png", { x: 0.4, y: 1.2, w: 8.0, h: 3.6 }, "Índice de afloramiento OISST con núcleo B, y cajas núcleo/resto del índice y de la correlación Chl–SST");
{
  const rows = [[TH("Régimen", { align: "left" }), TH("Índice anual núcleo / resto (°C)"), TH("3 meses más fuertes núcleo / resto"), TH("r(Chl, SST) núcleo / resto"), TH("Spearman(índice, recurrencia)")]];
  REG.forEach((r) => {
    const c = N.cores_sst.find((x) => x.regime === r && x.definition === "B Gi* hotspot" && x.set === "core");
    const re = N.cores_sst.find((x) => x.regime === r && x.definition === "B Gi* hotspot" && x.set === "rest");
    rows.push([regCell(r), TD(`${num(c.ui_sst_median, 2)} / ${num(re.ui_sst_median, 2)}`), TD(`${num(c.ui_sst_top3_median, 2)} / ${num(re.ui_sst_top3_median, 2)}`),
      TD(`${num(c.r_chl_sst_median, 2)} / ${num(re.r_chl_sst_median, 2)}`), TD(num(c.spearman_ui_recurrence_regime, 2))]);
  });
  s.addTable(rows, TABLE({ x: 0.5, y: 4.95, w: 8.0, colW: [1.9, 1.6, 1.7, 1.5, 1.3], rowH: 0.42, fontSize: 11 }));
}
card(s, 8.75, 1.3, 4.1, 5.5);
textBox(s, [
  head("NOAA OISST v2.1, mensual 0,25°"),
  ...bullets(["Índice = SST 5° mar adentro − SST en la celda (positivo = costa fría)",
    "≈ 22 píxeles de clorofila por celda: medianas, sin valores p"], 12.5, 4),
  gap, head("Lectura"),
  ...bullets([{ text: "C0: el núcleo es el agua fría (afloramiento)", options: { color: RC.C0, bold: true } },
    { text: "C1: el núcleo es más cálido que mar adentro → plataforma turbia, no afloramiento", options: { color: RC.C1, bold: true } },
    { text: "C2: sin diferencia a 0,25° (no se puede juzgar)", options: { color: RC.C2, bold: true } }], 12.5, 4),
], { x: 8.9, y: 1.45, w: 3.85, h: 5.25 });
source(s, "results/17_cores_sst_P95.csv · figures/P95/17_cores_sst_P95.png");
s.addNotes("La correlación mensual Chl–SST es más débil en el núcleo que en el resto en los tres regímenes: la clorofila del núcleo es alta casi todo el tiempo.");

s = content("Núcleo combinado: clorofila alta y agua fría (OISST)", SEC7);
fitImage(s, "P95/17_cores_chlsst_P95.png", { x: 0.4, y: 1.2, w: 8.2, h: 4.1 }, "Mapa de las cuatro clases clorofila × SST y porcentaje de cada clase por régimen");
const CLS = [["upwelling core (high Chl, cold)", "Núcleo (alta Chl + frío)"], ["high Chl, not cold", "Alta Chl, no fría"],
  ["cold, lower Chl", "Fría, menos Chl"], ["neither", "Ninguna"]];
{
  const rows = [[TH("Régimen", { align: "left" }), ...CLS.map((c) => TH(c[1])), TH("Sin OISST")]];
  N.chlsst_classes.forEach((r) => rows.push([regCell(r.regime), ...CLS.map(([c]) => TD(pct(r[`pct ${c}`], 1),
    c.startsWith("upwelling") ? { bold: true, color: C.text2 } : c === "high Chl, not cold" && r[`pct ${c}`] > 10 ? { bold: true, color: C.accent3 } : {})), TD(pct(r.pct_no_sst, 1))]));
  s.addTable(rows, TABLE({ x: 0.5, y: 5.4, w: 8.1, colW: [1.9, 1.35, 1.25, 1.25, 1.1, 1.25], rowH: 0.36, fontSize: 11 }));
}
card(s, 8.85, 1.3, 4.0, 5.5);
textBox(s, [
  head("Reglas fijadas antes de ejecutar"),
  ...bullets(["Alta Chl: píxel dentro del dominio B0 P97.5",
    `Frío: índice OISST de los 3 meses más fuertes ≥ ${num(N.chlsst_classes[0].ui_cold_threshold, 2)} °C`,
    "Ese umbral es el P95 del mismo índice a 300–600 km de la costa (nivel de ruido)"], 12.5, 4),
  gap, head("Lectura"),
  ...bullets(["Al norte de ~12,5°N casi todo P95 es “frío” a 0,25°",
    { text: "La SST solo elimina la plataforma cálida de Bijagós/Guinea", options: { bold: true } },
    "Núcleo combinado ≈ píxeles P97.5 sin esa plataforma"], 12.5, 4),
], { x: 9.0, y: 1.45, w: 3.75, h: 5.25 });
source(s, "results/17_cores_chlsst_classes_P95.csv · figures/P95/17_cores_chlsst_P95.png");
s.addNotes("Con OISST a 0,25° no se puede separar núcleo y periferia en el norte (C2). Por eso se repitió con la SST MODIS a 4 km (notebook 20, diapositivas siguientes).");

s = content("SST MODIS a 4 km: mismas clases que con OISST", SEC7);
fitImage(s, "P95/20_chlsst4km_P95.png", { x: 0.4, y: 1.2, w: 5.2, h: 5.75 }, "Índice de afloramiento SST 4 km, clases con OISST y con MODIS 4 km, zooms y porcentajes por régimen");
{
  const rows = [[TH("Régimen", { align: "left" }), TH("Núcleo"), TH("Alta Chl, no fría"), TH("Fría, menos Chl"), TH("Ninguna"), TH("Igual que OISST"), TH("Igual 2003–2018")]];
  s20.classes.forEach((r) => {
    const ag = s20.agreement_oisst.find((x) => x.regime === r.regime), v = s20.version.find((x) => x.regime === r.regime);
    rows.push([regCell(r.regime), ...CLS.map(([c]) => TD(pct(r[`pct ${c}`], 1), c.startsWith("upwelling") ? { bold: true, color: C.text2 } : {})),
      TD(pct(ag.pct, 1), { bold: true, color: C.accent1 }), TD(pct(v.agreement_pct, 1))]);
  });
  s.addTable(rows, TABLE({ x: 5.85, y: 1.3, w: 7.0, colW: [1.6, 0.85, 0.95, 0.95, 0.8, 0.95, 0.9], rowH: 0.5, fontSize: 11 }));
}
noteCard(s, 5.85, 3.55, 7.0, 3.25, "Lectura", [
  `SST diurna de 8 días en los mismos bins que la clorofila; umbral de frío ${num(s20.classes[0].ui_cold_threshold, 2)} °C (P95 a 300–600 km de la costa)`,
  `La clase de ${pct(Math.min(...s20.agreement_oisst.map((x) => x.pct)))}–${pct(Math.max(...s20.agreement_oisst.map((x) => x.pct)))} de los píxeles coincide con OISST: el resultado de 0,25° se mantiene`,
  "El cambio de procesado de 2019 no afecta: recalculado solo con 2003–2018 coincide en > 99,5 %",
  { text: "C1 sigue teniendo ~20 % de alta Chl sin frío (plataforma de Bijagós/Guinea)", options: { color: RC.C1, bold: true } },
], { bullets: true, size: 13 });
source(s, "results/20_chlsst4km_{classes,vs_oisst,version_check}_P95.csv");
s.addNotes("MODIS-Aqua SST 4 km de ERDDAP (procesado antiguo hasta 2018, R2019.0 desde 2019; desfase medio −0,09 °C en 2019). 'Igual que OISST' = porcentaje de píxeles con la misma clase en las dos versiones, por régimen.");

s = content("A 4 km el norte sigue sin separar núcleo y periferia", SEC7);
{
  const rows = [[TH("Régimen", { align: "left" }), TH("SST"), TH("AUC frío → alta Chl"), TH("ρ con recurrencia"), TH("ρ con log P90 Chl")]];
  s20.discrimination.forEach((r) => rows.push([regCell(r.regime), TD(r.sst.replace("0.25", "0,25")),
    TD(num(r.auc_high_chl_vs_rest, 2), { bold: true, color: r.auc_high_chl_vs_rest >= 0.8 ? C.accent1 : r.auc_high_chl_vs_rest < 0.55 ? C.accent3 : C.text1 }),
    TD(num(r.spearman_vs_recurrence, 2)), TD(num(r.spearman_vs_log_p90, 2))]));
  s.addTable(rows, TABLE({ x: 0.5, y: 1.3, w: 6.9, colW: [1.9, 1.2, 1.3, 1.25, 1.25], rowH: 0.42, fontSize: 11.5 }));
}
{
  const cs = s20.cross_shore.filter((r) => r.regime === "C2 north permanent");
  const rows = [[TH("C2: distancia a costa", { align: "left" }), TH("Píxeles"), TH("Índice SST 4 km °C"), TH("Chl P90"), TH("% núcleo 4 km")]];
  cs.forEach((r) => rows.push([TD(r.dist_km.replace("(", "").replace("]", "").replace(", ", "–") + " km", { align: "left" }), TD(int(r.n_pixels)),
    TD(num(r.ui_top3_4km_median, 2)), TD(num(r.chl_p90_median)), TD(pct(r.pct_core_4km))]));
  s.addTable(rows, TABLE({ x: 0.5, y: 4.4, w: 6.9, colW: [1.9, 1.1, 1.4, 1.1, 1.4], rowH: 0.36, fontSize: 11 }));
}
noteCard(s, 7.7, 1.3, 5.15, 5.5, "Lectura", [
  { text: "C0 sur primavera: el agua fría coincide con la Chl alta (AUC 0,93 a 4 km): el núcleo es afloramiento", options: { color: RC.C0 } },
  { text: "C1 sur invierno: relación más débil (AUC ~0,7); la Chl alta costera no es la más fría", options: { color: RC.C1 } },
  { text: "C2 norte permanente: toda la franja de 0–100 km es fría (> 3 °C); la Chl alta no está en el agua más fría (AUC < 0,5)", options: { color: RC.C2, bold: true } },
  "En el norte la SST no define el núcleo, ni siquiera a 4 km: queda el criterio de clorofila (percentil fijo / Gi*)",
], { bullets: true, size: 13 });
source(s, "results/20_chlsst4km_{discrimination,cross_shore}_P95.csv");
s.addNotes("AUC = probabilidad de que un píxel con Chl alta (dominio P97.5) tenga un índice SST mayor que uno sin ella, dentro del régimen. ρ = Spearman entre el índice SST y la recurrencia o el log del P90 de clorofila. La tabla inferior es el perfil a través de la plataforma en C2 (medianas por banda de distancia a la costa).");

s = content("Tendencias por clase clorofila × SST (4 km)", SEC7);
{
  const M = [["annual_mean", "Media"], ["peak_mean", "Pico"], ["background_mean", "Fondo"], ["seasonal_amplitude", "Amplitud"]];
  const rows = [[TH("Régimen", { align: "left" }), TH("Clase", { align: "left" }), TH("Años"), ...M.map((m) => TH(m[1]))]];
  REG.forEach((r) => { let first = true; CLS.forEach(([c, cl]) => {
    const t0 = t20(r, c, "annual_mean"); if (!t0) return;
    rows.push([first ? regCell(r) : TD(""), TD(cl, { align: "left", bold: c.startsWith("upwelling") }), TD(t0.n_years),
      ...M.map(([m]) => { const t = t20(r, c, m); return trendCell(t.slope_pct_per_decade, t.mk_p, t.mk_q); })]);
    first = false; }); });
  s.addTable(rows, TABLE({ x: 0.5, y: 1.3, w: 8.6, colW: [1.9, 2.0, 0.6, 1.025, 1.025, 1.025, 1.025], rowH: 0.47, fontSize: 11 }));
}
{
  const c2p = t20("C2 north permanent", "cold, lower Chl", "background_mean"), c2c = t20("C2 north permanent", "upwelling core (high Chl, cold)", "background_mean");
  const c0c = t20("C0 south spring", "upwelling core (high Chl, cold)", "peak_mean");
  noteCard(s, 9.35, 1.3, 3.5, 5.5, "Qué se mantiene", [
    { text: `C2: sube la periferia fría (fondo ${sgn(c2p.slope_pct_per_decade)} %, p ${pf(c2p.mk_p)}); el núcleo sube menos (${sgn(c2c.slope_pct_per_decade)} %)`, options: { color: RC.C2 } },
    { text: `C0: el pico del núcleo baja (${sgn(c0c.slope_pct_per_decade)} %, p ${pf(c0c.mk_p)})`, options: { color: RC.C0 } },
    `Nada pasa FDR (${fdrCount(s20.trends)} de ${s20.trends.filter((x) => x.in_family).length} tests)`,
    "Mismo patrón que con OISST y con Gi*",
  ], { bullets: true, size: 13 });
}
source(s, "results/20_chlsst4km_trends_P95.csv");
s.addNotes(`${MARKS} Clases con ≥ 50 píxeles; FDR sobre regímenes × clases × (pico, fondo, amplitud). Las tendencias con OISST (notebook 17) son equivalentes y están en results/17_cores_chlsst_trends_P95.csv.`);

// ---- 21: α_UI (angular upwelling intensification index, Gutiérrez-Guerra et al., 2024)
const AU = D.alpha_ui;
const degCell = (a, e, o = {}) => {
  const out = Math.abs(a) > e;
  return TD(`${sgn(a)}° ± ${num(e)}`, Object.assign({ bold: out, color: out ? (a < 0 ? C.accent3 : C.accent1) : C.text1 }, o));
};
const degTxt = (a) => TD(`${sgn(a)}°`, { color: a < 0 ? C.accent3 : C.text1 });
s = content("α_UI: la costa se calienta menos que mar adentro, sobre todo a 21,5–26°N", SEC7);
fitImage(s, path.join(ROOT, "figures/21_alpha_ui_profile.png"), { x: 0.4, y: 1.2, w: 6.5, h: 5.7, align: "left" },
  "Perfil latitudinal de α_UI a lo largo de la costa de Canarias, OISST 1982–2025 y 2003–2024, referencias OC1 fija y misma latitud");
noteCard(s, 7.15, 1.25, 5.7, 2.35, "Índice α_UI (Gutiérrez-Guerra et al., 2024)", [
  "Ángulo entre las tendencias de SST desestacionalizada en la costa y mar adentro (°C/década)",
  "α > 0: la costa se calienta más despacio que el océano abierto → afloramiento relativo intensificado",
  "Referencias: OC1 fija del artículo (29,75°N 16°W) o banda a 5° al oeste en la misma latitud",
], { bullets: true, size: 12, headSize: 15 });
{
  const [pa, pb] = AU.profile;
  const bands = pa.bands.map((b) => b.band);
  const bandOf = (p, b) => p.bands.find((x) => x.band === b);
  const rows = [
    [TH("66 puntos costeros", { align: "left" }), TH(`${pa.period}\nOC1`), TH(`${pa.period}\nmisma lat`), TH(`${pb.period}\nOC1`), TH(`${pb.period}\nmisma lat`)],
    ...bands.map((b) => [TD(b, { align: "left" }), degTxt(bandOf(pa, b).alpha_oc1), degTxt(bandOf(pa, b).alpha_same_lat),
      degTxt(bandOf(pb, b).alpha_oc1), degTxt(bandOf(pb, b).alpha_same_lat)]),
    [TD("Mediana", { align: "left", bold: true }), ...[pa.med_oc1, pa.med_same, pb.med_oc1, pb.med_same].map((v) => TD(`${sgn(v)}°`, { bold: true }))],
    [TD("|α| > error MC", { align: "left" }), ...[[pa.sig_oc1, pa.n], [pa.sig_same, pa.n], [pb.sig_oc1, pb.n], [pb.sig_same, pb.n]].map(([a, n]) => TD(`${a} de ${n}`))],
  ];
  s.addTable(rows, TABLE({ x: 7.15, y: 3.75, w: 5.7, colW: [1.5, 1.05, 1.05, 1.05, 1.05], rowH: 0.32, fontSize: 11 }));
  textBox(s, [{ text: `Mediana por banda de latitud. Error MC típico ±${num(pa.err_oc1)}° (1982–2025) y ±${num(pb.err_oc1)}° (2003–2024).`,
    options: { fontSize: 10, color: C.accent5 } }], { x: 7.15, y: 6.65, w: 5.7, h: 0.35 });
  s.addNotes(`Notebook 21, parte A. OISST v2.1 mensual (fichero del artículo, CanUS). La versión Python reproduce Figure1a.m del artículo con diferencias < 1e-13°. ` +
    `OC1 se calienta ${num(pa.m_oc1, 2)} °C/década en ${pa.period} y ${num(pb.m_oc1, 2)} en ${pb.period}. ` +
    pa.points.map((p) => `${p.point} (${num(p.up_lat, 1)}°N): ${sgn(p.alpha_oc1)}° ± ${num(p.err_oc1)} en ${pa.period}`).join("; ") + ". " +
    "Las cruces de la figura (a) son los puntos donde la celda más cercana es tierra y el código MATLAB da pendiente costera nula; aquí se usa la celda oceánica más próxima. " +
    "La banda 17–21,5°N (Mauritania, sur de Cabo Blanco) es la única con α negativo: allí la costa se calienta más que mar adentro.");
}
source(s, "results/21_alpha_ui_profile.csv · figures/21_alpha_ui_profile.png");

s = content("α_UI por régimen: solo el norte (C2) se intensifica con todos los cálculos", SEC7);
fitImage(s, path.join(ROOT, "figures/P95/21_alpha_ui_maps_P95.png"), { x: 0.4, y: 1.2, w: 5.6, h: 5.75, align: "left" },
  "Mapas de α_UI 2003–2024 en los píxeles P95 con OISST y MODIS 4 km, α_UI por régimen y correlación con las tendencias de clorofila");
{
  const rows = [[TH("Régimen", { align: "left" }), TH("SST"), TH("Costa\n°C/déc"), TH("Misma lat\n°C/déc"), TH("α misma lat"), TH("OC1\n°C/déc"), TH("α OC1")]];
  REG.forEach((r) => { let first = true; ["OISST 0.25°", "MODIS 4 km"].forEach((prod) => {
    const g = (ref) => AU.regimes.find((x) => x.regime === r && x.product === prod && x.reference === ref);
    const sl = g("same lat"), oc = g("OC1 fixed");
    rows.push([first ? regCell(r) : TD(""), TD(prod.startsWith("OISST") ? "OISST" : "4 km"), TD(sgn(sl.m_up, 2)), TD(sgn(sl.m_oc, 2)),
      degCell(sl.alpha, sl.err_mc), TD(sgn(oc.m_oc, 2)), degCell(oc.alpha, oc.err_mc)]);
    first = false; }); });
  s.addTable(rows, TABLE({ x: 6.2, y: 1.3, w: 6.65, colW: [1.75, 0.6, 0.7, 0.8, 1.15, 0.6, 1.05], rowH: 0.4, fontSize: 10.5 }));
  const c2 = AU.regimes.filter((x) => x.regime === "C2 north permanent");
  const south = AU.regimes.filter((x) => x.regime !== "C2 north permanent");
  const oc1 = (prod) => AU.regimes.find((x) => x.product === prod && x.reference === "OC1 fixed").m_oc;
  const mn = (a, k) => Math.min(...a.map((x) => x[k])), mx = (a, k) => Math.max(...a.map((x) => x[k]));
  noteCard(s, 6.2, 4.4, 6.65, 2.45, "Lectura (serie media de cada régimen, 2003–2024)", [
    { text: `C2: la costa no se calienta (${sgn(mn(c2, "m_up"), 2)} a ${sgn(mx(c2, "m_up"), 2)} °C/déc) y mar adentro sí: α ${sgn(mn(c2, "alpha"), 0)} a ${sgn(mx(c2, "alpha"), 0)}°, fuera del error en los 4 cálculos`, options: { color: RC.C2, bold: true } },
    `C0 y C1, misma lat: |α| ≤ ${num(Math.max(...south.filter((x) => x.reference === "same lat").map((x) => Math.abs(x.alpha))), 0)}°, dentro del error. Con OC1: ±${num(Math.min(...south.filter((x) => x.reference === "OC1 fixed").map((x) => Math.abs(x.alpha))), 0)}–${num(Math.max(...south.filter((x) => x.reference === "OC1 fixed").map((x) => Math.abs(x.alpha))), 0)}°, pero de signo opuesto en OISST y 4 km`,
    `OC1 se calienta menos a 4 km (${sgn(oc1("MODIS 4 km"), 2)}) que en OISST (${sgn(oc1("OISST 0.25°"), 2)} °C/déc): con OC1 fija el sur sale negativo a 4 km`,
  ], { bullets: true, size: 12, headSize: 14 });
}
source(s, "results/21_alpha_ui_regimes_P95.csv · figures/P95/21_alpha_ui_maps_P95.png");
s.addNotes("Notebook 21, partes B y C. α_UI de la serie media de cada régimen P95 (media de la SST mensual desestacionalizada de sus píxeles) frente a la referencia; error por Monte Carlo (10 000 realizaciones). " +
  "En negrita: |α| mayor que el error MC. 'Misma lat' es la banda a 5° al oeste del índice UI_SST de los notebooks 17 y 20; para tendencias pequeñas α ≈ 57,3 × (tendencia mar adentro − tendencia costa), es decir, la tendencia de ese índice en grados. " +
  "MODIS 4 km: media mensual de los compuestos de 8 días (≥ 2 por mes), bins con ≥ 70 % de meses válidos.");

s = content("α_UI y clorofila: relación débil, y la señal del norte viene de 2019–2024", SEC7);
{
  const MET = [["background_mean", "Fondo"], ["peak_mean", "Pico"], ["seasonal_amplitude", "Amplitud"], ["annual_mean", "Media"]];
  const rows = [[TH("ρ píxel α (misma lat) vs tendencia Chl", { align: "left" }), TH("SST"), TH("Píxeles"), ...MET.map((m) => TH(m[1]))]];
  REG.forEach((r) => { let first = true; ["OISST 0.25°", "MODIS 4 km"].forEach((prod) => {
    const g = (m) => AU.vs_chl.find((x) => x.regime === r && x.product === prod && x.reference === "same lat" && x.chl_metric === m);
    rows.push([first ? regCell(r) : TD(""), TD(prod.replace("0.25", "0,25")), TD(int(g("annual_mean").n_pixels)),
      ...MET.map(([m]) => { const v = g(m).spearman; return TD(num(v, 2), { bold: Math.abs(v) >= 0.3, color: v <= -0.3 ? C.accent3 : v >= 0.3 ? C.accent1 : C.text1 }); })]);
    first = false; }); });
  s.addTable(rows, TABLE({ x: 0.5, y: 1.3, w: 8.0, colW: [2.6, 1.1, 0.9, 0.85, 0.85, 0.85, 0.85], rowH: 0.36, fontSize: 11 }));
}
{
  const per = AU.products.map((x) => x.period).filter((v, i, a) => a.indexOf(v) === i);
  const rows = [[TH("Mediana α píxel", { align: "left" }), TH("Referencia"), TH(`${per[0]}\n4 km / OISST`), TH(`${per[1]}\n4 km / OISST`), TH(`ρ 4 km–OISST\n${per[0]}`)]];
  REG.forEach((r) => { let first = true; ["same lat", "OC1 fixed"].forEach((ref) => {
    const g = (p) => AU.products.find((x) => x.period === p && x.regime === r && x.reference === ref);
    const a = g(per[0]), b = g(per[1]);
    rows.push([first ? regCell(r) : TD(""), TD(ref === "same lat" ? "misma lat" : "OC1"),
      TD(`${sgn(a.median_4km)}° / ${sgn(a.median_oisst)}°`), TD(`${sgn(b.median_4km)}° / ${sgn(b.median_oisst)}°`), TD(num(a.spearman_4km_vs_oisst, 2))]);
    first = false; }); });
  s.addTable(rows, TABLE({ x: 0.5, y: 4.15, w: 8.0, colW: [2.6, 1.1, 1.55, 1.55, 1.2], rowH: 0.36, fontSize: 11 }));
  const c2 = AU.products.filter((x) => x.regime === "C2 north permanent");
  const c2new = c2.filter((x) => x.period === per[0]), c2old = c2.filter((x) => x.period === per[1]);
  const lo = (a) => Math.min(...a.flatMap((x) => [x.median_4km, x.median_oisst])), hi = (a) => Math.max(...a.flatMap((x) => [x.median_4km, x.median_oisst]));
  const rC2 = AU.vs_chl.filter((x) => x.regime === "C2 north permanent" && x.reference === "same lat" && ["peak_mean", "seasonal_amplitude"].includes(x.chl_metric)).map((x) => x.spearman);
  const rC1 = AU.vs_chl.filter((x) => x.regime === "C1 south winter" && x.product === "OISST 0.25°").map((x) => x.spearman);
  noteCard(s, 8.75, 1.3, 4.1, 5.55, "Lectura", [
    { text: `C2: más intensificación ↔ más subida del pico y la amplitud de Chl (ρ ${num(Math.min(...rC2), 2)}–${num(Math.max(...rC2), 2)}); el fondo no`, options: { color: RC.C2 } },
    { text: `C1: relación negativa con OISST (ρ hasta ${num(Math.min(...rC1), 2)}), débil a 4 km`, options: { color: RC.C1 } },
    { text: `C0: |ρ| ≤ ${num(Math.max(...AU.vs_chl.filter((x) => x.regime === "C0 south spring").map((x) => Math.abs(x.spearman))), 2)} y el signo depende de la referencia`, options: { color: RC.C0 } },
    { text: `Con ${per[1]} el α de C2 baja de ${sgn(lo(c2new), 0)}…${sgn(hi(c2new), 0)}° a ${sgn(lo(c2old), 0)}…${sgn(hi(c2old), 0)}°: la señal del norte viene sobre todo de 2019–2024, también en OISST (no es el cambio de procesado de MODIS)`, options: { color: C.accent3, bold: true } },
    "Sin p-valores: píxeles autocorrelacionados (~22 píxeles de Chl por celda OISST)",
  ], { bullets: true, size: 12 });
}
source(s, "results/21_alpha_ui_{vs_chl_trends,products}_P95.csv");
s.addNotes("Notebook 21, parte C. Arriba: Spearman entre el α_UI de cada píxel P95 (referencia misma latitud) y la tendencia de clorofila del píxel (notebook 10, % por década). Con OC1 fija los valores son parecidos en C2 (0,24–0,25 en pico, amplitud y media) y cambian en C0. " +
  "Abajo: medianas de α por píxel con las dos SST y los dos periodos; 2003–2018 es un único procesado de MODIS SST (el cambio de 2019 fue de −0,09 °C, notebook 20). " +
  "Cruce con el viento (sección 8): ERA5 no muestra un aumento del índice de afloramiento en 2003–2024 en ningún aeropuerto, tampoco en el norte.");

// =====================================================================
// 8. VIENTO (18, 22)
// =====================================================================
const SEC8 = "Viento";
const WNAME = { GMMI: "Essaouira", GMAT: "Tan-Tan", GCFV: "Fuerteventura", GMML: "El Aaiún", GMMH: "Dakhla",
  GQPP: "Nouadhibou", GQNO: "Nouakchott-Oumtounsy", GQNN: "Nouakchott (antiguo)", GOSS: "Saint-Louis",
  GOOY: "Dakar-Yoff", GOBD: "Diass (AIBD)", GBYD: "Banjul", GOGS: "Cap Skirring", GGOV: "Bissau" };
const wName = (sid) => WNAME[sid] || sid;
const WST = [...N.wind_stations].sort((a, b) => b.lat - a.lat);
const wTr = (sid, period) => N.wind_trends.find((r) => r.station === sid && r.period === period && r.metric === "ui_mean");
const wAg = (sid, prod) => N.wind_products_agreement.find((r) => r.station === sid && r.product === prod && r.point === "coast");
const wHom = (sid, prod) => N.wind_products_homogeneity.find((r) => r.station === sid && r.product === prod);
const wWin = (sid, prod, win) => N.wind_products_windows.find((r) => r.station === sid && r.product === prod && r.point === "coast" && r.window === win);
const SOUTH = ["GOSS", "GOOY", "GOBD", "GBYD", "GOGS"];                       // 12–16°N, C0/C1 coast
const LV_OK = ["GQPP", "GMMH", "GMML", "GMAT", "GOBD"], LV_LOW = ["GOSS", "GOOY", "GBYD", "GOGS", "GMMI"];   // level vs ERA5
const NORTH = ["GQPP", "GMMH", "GMML", "GCFV", "GMAT", "GMMI"];               // north of 20°N
const vals = (ids, prod, win) => ids.map((x) => wWin(x, prod, win)).filter(Boolean).map((r) => r.trend_pct_dec);
const rngTxt = (v, d = 0) => `${sgn(Math.min(...v), d)} a ${sgn(Math.max(...v), d)}`;
divider(SEC8, "Viento: aeropuertos, ERA5 y CCMP", "Notebooks 18 y 22 · METAR (Iowa Environmental Mesonet), reanálisis ERA5 y CCMP v3.1");

s = content(`Viento in situ: ${WST.length} aeropuertos de ${num(WST[WST.length - 1].lat, 1)} a ${num(WST[0].lat, 1)}°N`, SEC8);
{
  const rows = [[TH("Aeropuerto", { align: "left" }), TH("Lat"), TH("Registro"), TH("Años válidos"), TH("2003–2024"), TH("Franjas UTC"), TH("Eje costa")]];
  WST.forEach((r) => rows.push([TD(`${r.station} ${wName(r.station)}`, { align: "left" }), TD(num(r.lat)),
    TD(r.first_year ? `${r.first_year}–${r.last_year}` : "—"), TD(r.valid_years ?? 0),
    TD(r.valid_years_2003_2024 ?? 0, { bold: r.valid_years_2003_2024 >= 18, color: r.valid_years_2003_2024 >= 18 ? C.accent1 : C.text1 }),
    TD(r.daytime_only ? "solo día" : "24 h", { color: r.daytime_only ? C.accent3 : C.text1 }), TD(`${num(r.coast_angle_deg, 0)}°`)]));
  s.addTable(rows, TABLE({ x: 0.5, y: 1.3, w: 8.4, colW: [2.6, 0.65, 1.2, 1.05, 0.95, 0.95, 1.0], rowH: 0.355, fontSize: 10.5 }));
}
noteCard(s, 9.15, 1.3, 3.7, 5.5, "METAR, posiciones y criterios", [
  "Aeropuertos a ≤ 30 km de cada parche de núcleo B + el más cercano; además El Aaiún, Tan-Tan, Fuerteventura y Essaouira, sin parche",
  "Posición: punto de referencia de OurAirports. En IEM Banjul está 15 km al sur, Essaouira en la ciudad y Nouakchott-Oumtounsy en el desierto",
  "Nouakchott cambia de aeropuerto en 2016 (GQNN → GQNO)",
  "Mes válido: regla OMM 11/5; año válido: ≥ 10 meses",
  "Eje costa: costa continental suavizada en 150 km; Dakar con la Grande Côte",
], { bullets: true, size: 11.5 });
source(s, "results/18_wind_stations.csv · scripts/data_prep/download_iem_asos_wind.py");
s.addNotes("Eje costa = rumbo hacia el ecuador del eje principal (PCA) de la costa continental de Natural Earth 10 m, simplificada a 0,2° y remuestreada cada 2 km, en 150 km alrededor del aeropuerto. Sensibilidad: con el eje girado ±15° el índice cambia unos pocos %. Tan-Tan solo informa de día.");

s = content("Índice de afloramiento: ciclo estacional", SEC8);
fitImage(s, "P95/18_wind_ui_climatology.png", { x: 0.4, y: 1.2, w: 8.6, h: 5.75 }, "Mapa de aeropuertos y parches; índice mensual por aeropuerto con la clorofila del parche más cercano");
noteCard(s, 9.25, 1.3, 3.6, 5.5, "Índice tipo Bakun, en SI", [
  "τ = ρa·Cd·|U|·U por parte METAR; valor diario = media de todos los partes del día (dato crudo)",
  "UI = τ a lo largo de la costa / (ρw·f), en m² s⁻¹: transporte de Ekman por metro de costa; positivo = hacia mar adentro (×100 = m³ s⁻¹ por 100 m)",
  { text: "Sur (Dakar, Saint-Louis): máximo mar–may, ~0 jul–sep; la Chl de C0 sigue el mismo ciclo", options: { color: RC.C0 } },
  { text: "Norte (Nouadhibou, Dakhla): positivo todo el año, máximo jun–jul; la Chl culmina sep–oct", options: { color: RC.C2 } },
], { bullets: true, size: 12 });
source(s, "figures/P95/18_wind_ui_climatology.png");
s.addNotes("Cd = 1,3·10⁻³, ρa = 1,22 kg m⁻³, ρw = 1025 kg m⁻³, velocidad METAR en nudos pasada a m s⁻¹ (1 kt = 0,514444 m s⁻¹). Calmas y dirección variable = esfuerzo nulo. Barras: media ± desviación típica del índice mensual 2003–2024.");

s = content("Tendencias del índice en los aeropuertos", SEC8);
fitImage(s, "P95/18_wind_ui_annual.png", { x: 0.4, y: 1.2, w: 6.3, h: 5.75 }, "Series anuales del índice por aeropuerto con tendencias");
{
  const rows = [[TH("Aeropuerto", { align: "left" }), TH("Periodo"), TH("Años"), TH("Media\nm² s⁻¹"), TH("% / década")]];
  const tw = N.wind_trends.filter((r) => r.metric === "ui_mean" && r.valid && r.mk_p !== null);
  tw.forEach((r) => rows.push([TD(wName(r.station), { align: "left" }), TD(`${r.first_year}–${r.last_year}`), TD(r.n_years),
    TD(num(r.mean, 2)), trendCell(r.pct_of_mean_per_decade, r.mk_p, r.mk_q)]));
  s.addTable(rows, TABLE({ x: 6.95, y: 1.3, w: 5.9, colW: [1.75, 1.15, 0.6, 0.95, 1.45], rowH: 0.36, fontSize: 10.5 }));
}
{
  const nAll = N.wind_trends.filter((r) => r.metric === "ui_mean" && r.mk_p !== null).length;
  const nVal = N.wind_trends.filter((r) => r.metric === "ui_mean" && r.valid && r.mk_p !== null).length;
  textBox(s, [
    { text: `Solo series válidas (${nVal} de ${nAll}): ≥ 80 % de los años, huecos ≤ 3 años y sin salto en la fracción de calmas + dirección variable.`, options: { fontSize: 11, color: C.accent5, breakLine: true, paraSpaceAfter: 6 } },
    { text: "Las bajadas fuertes del sur coinciden con saltos frente a ERA5: no son tendencias del viento (siguientes diapositivas).", options: { fontSize: 13, bold: true, color: C.accent3 } },
  ], { x: 6.95, y: 5.55, w: 5.9, h: 1.4 });
}
source(s, "results/18_wind_ui_trends.csv");
s.addNotes("Theil–Sen + Mann–Kendall (Hamed–Rao, con respaldo de 3 retardos si la varianza sale negativa); BH-FDR sobre las series válidas de cada periodo. Registro completo = el tramo más largo de años válidos sin huecos de más de 3 años.");

s = content("Aeropuertos frente a ERA5 y CCMP: misma variabilidad, distinto nivel", SEC8);
{
  const rows = [[TH("Aeropuerto", { align: "left" }), TH("r diario"), TH("r anomalías\nmensuales"), TH("r ciclo\nestacional"), TH("Nivel\naerop. / ERA5"), TH("Nivel\naerop. / CCMP")]];
  WST.forEach((r) => {
    const e = wAg(r.station, "ERA5"), c = wAg(r.station, "CCMP");
    if (!e) return;
    const lv = (x) => TD(num(x.level_ratio, 2), { color: x.level_ratio < 0.6 ? C.accent3 : C.text1 });
    rows.push([TD(wName(r.station), { align: "left" }), TD(num(e.r_daily, 2)),
      TD(num(e.r_monthly_anom, 2), { bold: e.r_monthly_anom >= 0.7, color: e.r_monthly_anom < 0.5 ? C.accent3 : C.text1 }),
      TD(num(e.r_seasonal_cycle, 2)), lv(e), c ? lv(c) : TD("—")]);
  });
  s.addTable(rows, TABLE({ x: 0.5, y: 1.3, w: 8.4, colW: [2.4, 1.1, 1.25, 1.15, 1.25, 1.25], rowH: 0.355, fontSize: 10.5 }));
}
{
  const r = WST.map((x) => wAg(x.station, "ERA5")).filter(Boolean);
  const north = r.filter((x) => NORTH.includes(x.station)), south = r.filter((x) => SOUTH.includes(x.station));
  const rg = (a, k) => `${num(Math.min(...a.map((x) => x[k])), 2)}–${num(Math.max(...a.map((x) => x[k])), 2)}`;
  noteCard(s, 9.15, 1.3, 3.7, 5.5, "Lectura", [
    `Ciclo estacional casi idéntico (r ${rg(r, "r_seasonal_cycle")}) y r diario ${rg(r, "r_daily")}`,
    `Anomalías mensuales: r ${rg(north, "r_monthly_anom")} al norte de 20°N, ${rg(south, "r_monthly_anom")} en el sur`,
    { text: `Nivel aeropuerto / ERA5: ${rg(r.filter((x) => LV_OK.includes(x.station)), "level_ratio")} en Nouadhibou, Dakhla, El Aaiún, Tan-Tan y Diass; ${rg(r.filter((x) => LV_LOW.includes(x.station)), "level_ratio")} en Saint-Louis, Dakar-Yoff, Banjul, Cap Skirring y Essaouira (tierra adentro): viento frenado sobre tierra`, options: { color: C.accent3 } },
    "Celda ERA5 / CCMP: la celda oceánica más cercana (máscara tierra–mar de ERA5 < 0,5)",
  ], { bullets: true, size: 12 });
}
source(s, "results/22_wind_products_agreement.csv (celda costera, 2003–2024)");
s.addNotes("ERA5 no asimila el viento a 10 m de los aeropuertos sobre tierra, así que es una referencia casi independiente; CCMP v3.1 combina ERA5 con escaterómetros y radiómetros sobre el océano. El índice de los productos se calcula con el mismo eje de costa y solo en las horas UTC que informa cada aeropuerto. Nivel = media del aeropuerto / media del producto en los días comunes.");

s = content("Saltos en las series de los aeropuertos", SEC8);
fitImage(s, "22_wind_products_annual.png", { x: 0.4, y: 1.2, w: 8.5, h: 5.75 }, "Anomalías anuales del índice: aeropuerto, ERA5, CCMP y diferencia aeropuerto − ERA5 con sus rupturas");
{
  const br = WST.map((x) => wHom(x.station, "ERA5")).filter((h) => h && h.break_flag);
  const rows = [[TH("Aeropuerto", { align: "left" }), TH("Año"), TH("Salto")]];
  br.forEach((h) => rows.push([TD(wName(h.station), { align: "left" }), TD(h.break_year), TD(`${sgn(h.step_pct, 0)} %`, { bold: true, color: h.step_pct < 0 ? C.accent3 : C.accent1 })]));
  s.addTable(rows, TABLE({ x: 9.15, y: 1.3, w: 3.7, colW: [1.9, 0.8, 1.0], rowH: 0.32, fontSize: 10.5 }));
  textBox(s, [
    { text: "Ruptura de Pettitt en aeropuerto − ERA5 (p < 0,05 y salto ≥ 5 % del nivel medio).", options: { fontSize: 11, color: C.accent5, breakLine: true, paraSpaceAfter: 6 } },
    { text: "Coinciden con cambios de instrumento, de práctica (partes en m s⁻¹, redondeo a 5 kt, dirección variable) o de emplazamiento. El Aaiún: además un salto en 2005 (p ≈ 0,1) y una deriva posterior frente a ERA5.", options: { fontSize: 12, color: C.text1 } },
  ], { x: 9.15, y: 1.45 + 0.32 * (br.length + 1), w: 3.7, h: 5.4 - 0.32 * (br.length + 1) });
}
source(s, "results/22_wind_products_homogeneity.csv · figures/22_wind_products_annual.png");
s.addNotes("Anomalías anuales relativas (% del nivel medio) con el producto muestreado en los mismos días que el aeropuerto. Diferencia D = aeropuerto − ERA5 en la celda costera. Saltos sin p < 0,05 (p. ej. El Aaiún 2005, p ≈ 0,1) no entran en la tabla.");

s = content("Tendencias del viento: ERA5 y CCMP", SEC8);
{
  const cols = [["ERA5", "1940–2025"], ["ERA5", "1980–2025"], ["ERA5", "2003–2024"], ["CCMP", "1997–2025"], ["CCMP", "2003–2024"]];
  const rows = [[TH("Aeropuerto", { align: "left" }), ...cols.map(([p, w]) => TH(`${p}\n${w}`)), TH("Aeropuerto\n2003–2024")]];
  WST.forEach((r) => {
    const one = (v, pv) => (v === null || v === undefined || Number.isNaN(v) ? TD("—", { color: C.accent5 })
      : TD(sgn(v) + sigMark(pv, null), { bold: pv < 0.05, color: pv < 0.05 ? (v < 0 ? C.accent3 : C.accent1) : C.text1 }));
    const cells = cols.map(([p, w]) => { const t = wWin(r.station, p, w); return t ? one(t.trend_pct_dec, t.p) : TD("—", { color: C.accent5 }); });
    const a = wTr(r.station, "2003–2024");
    const ac = !a || a.mk_p === null ? TD("—", { color: C.accent5 })
      : a.valid ? one(a.pct_of_mean_per_decade, a.mk_p) : TD("n.v.", { color: C.accent5, fill: { color: "F2F2F2" } });
    rows.push([TD(wName(r.station), { align: "left" }), ...cells, ac]);
  });
  s.addTable(rows, TABLE({ x: 0.5, y: 1.3, w: 8.6, colW: [1.9, 1.1, 1.1, 1.1, 1.1, 1.1, 1.2], rowH: 0.34, fontSize: 10.5 }));
}
noteCard(s, 9.35, 1.3, 3.5, 5.5, "Lectura", [
  `ERA5 1940–2025: ${rngTxt(vals(NORTH, "ERA5", "1940–2025"), 1)} %/década al norte de 20°N y ${rngTxt(vals(SOUTH, "ERA5", "1940–2025"), 1)} en el sur`,
  { text: `Desde 1980 el sur se debilita: ${rngTxt(vals(SOUTH, "ERA5", "1980–2025"), 1)} %/década en ERA5`, options: { color: RC.C0, bold: true } },
  `2003–2024: ERA5 ≈ 0 (${rngTxt(vals([...SOUTH, ...NORTH], "ERA5", "2003–2024"), 1)}); CCMP ${rngTxt(vals(SOUTH, "CCMP", "2003–2024"), 1)} en el sur, pero ${rngTxt(vals(SOUTH, "CCMP", "1997–2025"), 1)} en 1997–2025: posible efecto de los escaterómetros`,
  { text: "Aeropuertos (n.v. = serie no válida): saltos, no clima", options: { color: C.accent5 } },
  { text: "No apoya una intensificación del viento en 2003–2024 (contrasta con α_UI en C2)", options: { color: C.accent3, bold: true } },
  { text: "%/década · * p < 0,05 · · p < 0,1", options: { color: C.accent5, fontSize: 10 } },
], { bullets: true, size: 11.5 });
source(s, "results/22_wind_products_windows.csv · results/22_wind_products_trends.csv");
s.addNotes("Tendencias relativas (% del nivel medio por década) de las anomalías anuales del índice en la celda costera de cada aeropuerto, con todos los días del producto (ERA5 desde 1940, CCMP desde 1997). Theil–Sen; p de Mann–Kendall con corrección Hamed–Rao. Las celdas vecinas comparten viento: no son tests independientes.");

s = content("¿Explica el viento la clorofila de los núcleos?", SEC8);
fitImage(s, "P95/18_wind_chl_links.png", { x: 0.4, y: 1.2, w: 8.4, h: 3.3 }, "Correlaciones entre la clorofila de cada parche de núcleo y el índice de su aeropuerto");
{
  const rows = [[TH("Parche – aeropuerto más cercano", { align: "left" }), TH("Meses"), TH("r lag 0"), TH("r Chl +1 mes"), TH("Años"), TH("ρ anual")]];
  const cell = (v, p) => (v === null || v === undefined ? TD("—", { color: C.accent5 }) : TD(`${num(v, 2)} (p ${pf(p)})`, { bold: p < 0.05, color: p < 0.05 ? C.accent1 : C.text1 }));
  N.wind_links.filter((r) => r.closest).forEach((r) => rows.push([TD(`${r.patch} – ${wName(r.station)}`, { align: "left", color: RC[r.patch.slice(0, 2)], bold: true }),
    TD(r.n_months), cell(r.r_anom_lag0, r.p_lag0), cell(r.r_anom_chl_lag1, r.p_lag1), TD(r.n_years), cell(r.rho_annual_mean, r.p_annual_mean)]));
  s.addTable(rows, TABLE({ x: 0.5, y: 4.6, w: 8.3, colW: [2.6, 0.7, 1.45, 1.45, 0.65, 1.45], rowH: 0.3, fontSize: 10 }));
}
{
  const l = N.wind_links.find((r) => r.closest && r.station === "GOOY");
  const qs = N.wind_links.flatMap((r) => ["q_lag0", "q_lag1", "q_annual_mean", "q_top3_vs_peak"].map((k) => r[k])).filter((q) => q !== null && q !== undefined);
  const nq = qs.filter((q) => q < 0.05).length;
  noteCard(s, 9.05, 1.3, 3.8, 5.5, "Lectura", [
    { text: `${nq} de ${qs.length} correlaciones pasan FDR`, options: { bold: true, color: C.accent3 } },
    { text: `C0 – Dakar: r = ${num(l.r_anom_lag0, 2)} (p ${pf(l.p_lag0)}) en anomalías mensuales; con la Chl un mes después r = ${num(l.r_anom_chl_lag1, 2)} (p ${pf(l.p_lag1)})`, options: { color: RC.C0 } },
    { text: "C2 (Nouadhibou, Dakhla): correlación nula o negativa; la clorofila del núcleo norte no sigue al viento local", options: { color: RC.C2 } },
    "Viento de aeropuerto = viento costero sobre tierra: índice aproximado",
  ], { bullets: true, size: 12 });
}
source(s, "results/18_wind_chl_links.csv · figures/P95/18_wind_chl_links.png");
s.addNotes("p de las anomalías mensuales con n efectivo a partir de las autocorrelaciones de lag 1. Spearman anual solo con ≥ 10 años comunes. BH-FDR sobre los pares parche–aeropuerto: una familia para los dos retardos mensuales y otra para las dos métricas anuales.");

// =====================================================================
// 9. SÍNTESIS
// =====================================================================
const SEC9 = "Síntesis";
divider(SEC9, "Síntesis", "Qué es robusto, qué no y qué falta");

s = content("Un mismo patrón de signo en todos los análisis", SEC9);
{
  const h975S = t09("hdbscan_P97.5", 1, "peak_mean"), h975N = t09("hdbscan_P97.5", 0, "background_mean");
  const pxS = pixBand("peak_mean", "12–17°N south"), pxN = pixBand("background_mean", "21.5–26°N north");
  const m95 = D.method_trends["95"];
  const rng = (rows) => { const v = rows.map((r) => r.slope_pct_per_decade); return `${sgn(Math.min(...v), 0)} a ${sgn(Math.max(...v), 0)}`; };
  const mS = m95.filter((r) => r.regime === "south spring" && r.metric === "peak_mean");
  const mN = m95.filter((r) => r.regime === "north permanent" && r.metric === "background_mean");
  const c13S = coreT("MODIS-Aqua", "C0 south spring", "core", "peak_mean"), c13N = coreT("MODIS-Aqua", "C2 north permanent", "core", "background_mean");
  const giS = giT("C0 south spring", "core", "peak_mean"), giN = giT("C2 north permanent", "rest", "background_mean");
  const k4S = t20("C0 south spring", "upwelling core (high Chl, cold)", "peak_mean"), k4N = t20("C2 north permanent", "cold, lower Chl", "background_mean");
  const cellP = (t) => TD(`${sgn(t.slope_pct_per_decade)} (p ${pf(t.mk_p)})`, { bold: t.mk_p < 0.05, color: t.slope_pct_per_decade < 0 ? C.accent3 : C.accent1 });
  const rows = [[TH("Análisis", { align: "left" }), TH("Sur: pico de primavera\n% por década"), TH("Norte: fondo\n% por década"), TH("FDR")],
    [TD("Clusters HDBSCAN P97.5 (09)", { align: "left" }), cellP(h975S), cellP(h975N), TD("no")],
    [TD("Píxeles 0,25°, mediana de banda (10)", { align: "left" }), TD(sgn(pxS.median_pct_per_decade), { color: C.accent3 }), TD(sgn(pxN.median_pct_per_decade), { color: C.accent1 }), TD("0 % del área")],
    [TD("11 regionalizaciones P95 (15)", { align: "left" }), TD(rng(mS), { color: C.accent3 }), TD(rng(mN), { color: C.accent1 }), TD(`0 de ${D.method_counts["95"].tests}`)],
    [TD("Núcleos GMM, MODIS (13)", { align: "left" }), cellP(c13S), cellP(c13N), TD("no")],
    [TD("Gi*: núcleo sur / periferia norte (17)", { align: "left" }), cellP(giS), cellP(giN), TD("no")],
    [TD("Chl × SST 4 km: núcleo sur / periferia fría norte (20)", { align: "left" }), cellP(k4S), cellP(k4N), TD("no")],
  ];
  s.addTable(rows, TABLE({ x: 0.5, y: 1.3, w: 8.7, colW: [3.9, 1.9, 1.7, 1.2], rowH: 0.62, fontSize: 12 }));
}
noteCard(s, 9.45, 1.3, 3.4, 5.5, "Lectura", [
  "El signo se repite con cualquier región, escala o definición de núcleo",
  "La magnitud es ~10–15 %/década en 22 años, del orden de la variabilidad interanual",
  { text: "Ningún test pasa FDR: son patrones, no tendencias demostradas", options: { bold: true, color: C.accent3 } },
  "ESA-CCI no sirve para confirmarlo (deriva)",
], { bullets: true, size: 13 });
source(s, "results/09, 10, 13, 15, 17, 20 (P95 salvo 09)");
s.addNotes("Los análisis comparten píxeles y años, así que no son confirmaciones independientes: muestran que el signo no depende de las decisiones metodológicas (percentil, método de regionalización, escala, definición de núcleo).");

s = content("Precauciones antes de interpretar", SEC9);
const cautions = [
  ["Años incompletos", `Fuera de las tendencias regionales, pero aún dentro de las métricas de área (${D.area_years[0]} y ${D.area_years[1]})`],
  ["ESA-CCI", `Deriva de ${num(driftHi.ratio_trend_pct_per_decade, 0)} %/década frente a MODIS en Chl alta desde ~2012: no usarlo para tendencias de núcleo`],
  ["Ruido de HDBSCAN", `En P90 el ${pct(noisePct("90"))} de los píxeles no se asigna a ningún cluster`],
  ["Fondo del norte", "Máximo de la serie en 2023–2024 en P97.5: vigilar con los próximos años"],
  ["SST en el norte", "Ni OISST ni MODIS 4 km separan núcleo y periferia en C2: el núcleo norte se define solo con clorofila"],
  ["Viento", "Las series de aeropuerto tienen saltos de instrumento y de práctica: tendencias solo con ERA5. ERA5 y CCMP discrepan en el sur en 2003–2024"],
];
cautions.forEach(([h, dd], i) => {
  const col = i % 3, row = Math.floor(i / 3);
  const x = 0.5 + col * 4.15, y = 1.4 + row * 2.75;
  card(s, x, y, 3.95, 2.5);
  numCircle(s, x + 0.2, y + 0.25, i + 1, C.accent3, 0.5);
  textBox(s, [{ text: h, options: { bold: true, fontSize: 17, color: C.text2 } }], { x: x + 0.85, y: y + 0.25, w: 2.95, h: 0.5, valign: "middle" });
  textBox(s, [{ text: dd, options: { fontSize: 14 } }], { x: x + 0.2, y: y + 0.9, w: 3.55, h: 1.5 });
});
s.addNotes("Estas limitaciones afectan a la lectura de las tendencias; ninguna cambia la estructura de los regímenes estacionales.");

pres.addSection({ title: "Cierre" });
s = pres.addSlide({ masterName: "CIERRE", sectionTitle: "Cierre" });
s.addText("Conclusiones y próximos pasos", { placeholder: "title" });
const concl = [
  ["Regímenes", "Sur primavera, sur invierno, Cabo Blanco y norte permanente son robustos a percentil y método. Elegir el percentil principal (P95 para núcleos) y una regionalización de referencia."],
  ["Tendencias", "Patrón de signo coherente (sur baja, norte sube en la periferia) sin significación tras FDR. Excluir 2002 y 2025 de las métricas de área y repetir."],
  ["Núcleo y SST", `Núcleo = percentil fijo alto dentro de cada régimen + agua fría; Gi* como limpieza espacial; descartar A. En el norte, solo clorofila. α_UI: el norte se intensifica (${((a) => `${sgn(Math.min(...a), 0)} a ${sgn(Math.max(...a), 0)}°`)(AU.regimes.filter((x) => x.regime === "C2 north permanent").map((x) => x.alpha))}), sobre todo por 2019–2024.`],
  ["Producto y viento", "MODIS como producto principal; ESA-CCI solo para estructura. Viento: ERA5 como referencia (≈ 0 en 2003–2024; el sur se debilita desde 1980); aeropuertos solo para la variabilidad; revisar CCMP en el sur."],
];
concl.forEach(([t, b], i) => {
  const x = 0.8 + (i % 2) * 6.0, y = 1.85 + Math.floor(i / 2) * 2.55;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 5.7, h: 2.3, rectRadius: 0.1, fill: { color: C.background1, transparency: 88 },
    line: { color: C.accent6, width: 0.75 }, objectName: nm("card") });
  textBox(s, [{ text: t, options: { bold: true, fontSize: 18, color: C.accent6, breakLine: true, paraSpaceAfter: 6 } },
    { text: b, options: { fontSize: 14, color: C.background1 } }], { x: x + 0.2, y: y + 0.15, w: 5.3, h: 2.0 });
});
textBox(s, [{ text: `Datos: results/ (git ${D.git_head}${D.notebooks_uncommitted ? " + cambios sin commit en notebooks" : ""}) · /data/mgg/InSitu/IEM_ASOS · /data/mgg/Satelite/{SST,Wind}`,
  options: { fontSize: 10, color: C.accent6, italic: true } }], { x: 0.8, y: 7.0, w: 11, h: 0.3, margin: 0 });
s.addNotes("Decisiones pendientes para el manuscrito: percentil principal, regionalización de referencia y definición del núcleo.");

// =====================================================================
// ANEXO: series regionales por percentil (notebook 16)
// =====================================================================
const VT = { "hdbscan": "HDBSCAN-PCA", "gmm_shape_amp": "GMM, forma + amplitud (todos los píxeles)",
  "gmm_core": "GMM, forma + amplitud (núcleos; ruido aparte)", "som_cycle": "SOM 4×5 → 3 grupos, ciclo estacional",
  "som_shape_amp": "SOM 4×5 → 3 grupos, forma + amplitud", "ward_cycle": "Ward espacial k = K, ciclo estacional",
  "ward_shape_amp": "Ward espacial k = K, forma + amplitud" };
const VD = { "hdbscan": "3 PCs de los ciclos de 8 días estandarizados; selección leaf, min_cluster_size 500, min_samples 100; −1 = ruido",
  "gmm_shape_amp": "Mezcla gaussiana sobre la PCA del ciclo suavizado con armónicos + amplitud estacional; k por el codo del BIC",
  "gmm_core": "El mismo GMM; ruido = ambiguo (posterior < 0,8), atípico (log-densidad < P5) o aislado espacialmente",
  "som_cycle": "SOM por lotes sobre el ciclo log10 de 8 días; 20 nodos agrupados en 3 con Ward",
  "som_shape_amp": "SOM por lotes sobre las variables del notebook 11; 20 nodos agrupados en 3 con Ward",
  "ward_cycle": "Ward restringido a píxeles vecinos; ciclo log10 de 8 días",
  "ward_shape_amp": "Ward restringido a píxeles vecinos; variables del notebook 11" };
const vTitle = (v) => VT[v.source].replace("K", v.k);
const AM = [["annual_mean", "Media anual"], ["peak_mean", "Pico"], ["background_mean", "Fondo"], ["seasonal_amplitude", "Amplitud"]];
const trendCell16 = (m) => trendCell(m.pct, m.p, m.q);

divider("Anexo", "Anexo: series regionales por percentil", "Notebook 16 · nueve regionalizaciones en P90, P95 y P97.5");
s = content("Cómo leer las diapositivas de clusters", "Anexo");
noteCard(s, 0.5, 1.4, 6.0, 5.3, "Por cluster y año completo (12 meses)", [
  "Media regional de los píxeles del cluster en cada paso de 8 días, luego media mensual",
  "Media anual: media de los 12 meses", "Pico: mes más alto", "Fondo: media de los 3 meses más bajos", "Amplitud: pico − fondo",
  "Tendencia Theil–Sen en % de la media por década; p de Mann–Kendall",
  "BH-FDR dentro de cada regionalización sobre clusters × (pico, fondo, amplitud); el ruido queda fuera",
], { bullets: true, size: 14 });
noteCard(s, 6.85, 1.4, 6.0, 5.3, "Fuentes y avisos", [
  "Etiquetas: results/08_cluster_labels_P*.npz (HDBSCAN), 11_gmm_labels_P*.npz (GMM), 12_ward_som_P*.npz (SOM, Ward)",
  "Series, métricas y tendencias: notebooks/16_region_timeseries.py → results/16_{trends,regions}_*.csv, figures/P*/16_timeseries_*.png",
  "Tablas: · p < 0,1   * p < 0,05   † FDR q < 0,05",
  "Los números de cluster son solo etiquetas: el mismo color no es la misma región en dos métodos",
], { bullets: true, size: 14 });
s.addNotes("Definiciones de src/statistics/background.py (annual_baseline_metrics) y src/statistics/regional.py (trend_table). Algunos clusters tienen menos de 22 años completos por meses sin datos MODIS.");

["90", "95", "97.5"].forEach((p) => {
  const CD = D.clusters16[p];
  const sec = `Anexo ${P(p)}`;
  pres.addSection({ title: sec });
  s = content(`${P(p)}: las nueve regionalizaciones de un vistazo`, sec);
  const ov = [[TH("Regionalización", { align: "left" }), TH("Clusters"), TH("Píxeles"), TH("Píxeles de ruido"), TH("Tendencias p < 0,05"), TH("Tendencias q < 0,05")]];
  CD.variants.forEach((v) => {
    const regs = v.regions.filter((r) => r.region !== "noise");
    let n05 = 0, nq = 0;
    regs.forEach((r) => AM.forEach(([m]) => { if (r[m].p < 0.05) n05++; if (r[m].q !== null && r[m].q < 0.05) nq++; }));
    ov.push([TD(vTitle(v), { align: "left" }), TD(v.k), TD(int(v.n_pixels_total)),
      TD(v.n_noise ? `${int(v.n_noise)} (${pct(100 * v.n_noise / v.n_pixels_total, 1)})` : "—"),
      TD(`${n05} de ${regs.length * 4}`), TD(`${nq} de ${regs.length * 3}`)]);
  });
  s.addTable(ov, TABLE({ x: 0.5, y: 1.4, w: 12.3, colW: [5.0, 1.2, 1.3, 1.9, 1.5, 1.4], rowH: 0.47, fontSize: 13 }));
  textBox(s, [{ text: "p < 0,05 contado sobre 4 métricas por cluster (media anual incluida); q < 0,05 sobre las 3 métricas de la familia FDR. Ruido excluido.", options: { fontSize: 11, color: C.accent5 } }],
    { x: 0.5, y: 6.35, w: 12.3, h: 0.5 });
  source(s, `results/16_trends_*_P${p}.csv`);

  const sigRows = [];
  CD.variants.forEach((v) => {
    s = content(`${P(p)} · ${vTitle(v)}`, sec);
    const fb = fitImage(s, path.join(ROOT, v.figure), { x: 0.4, y: 1.25, w: 5.3, h: 5.6, align: "left" },
      `${vTitle(v)}: mapa de clusters y series regionales de clorofila con tendencias, ${P(p)}`);
    const tx = Math.max(0.4 + fb.w + 0.3, 6.0), tw = 12.85 - tx;
    const rows = [[TH("Cluster"), TH("Píxeles"), TH("Lat °N\nmedia (P10–P90)"), TH("Mes\npico"), TH("Años"), ...AM.map(([, t]) => TH(t))]];
    v.regions.forEach((r) => {
      rows.push([TD(r.region === "noise" ? "ruido" : r.region, { bold: true, color: CL[r.region] || C.text1 }), TD(int(r.n_pixels)),
        TD(`${num(r.lat_mean)} (${r.lat_p10}–${r.lat_p90})`), TD(r.peak_month), TD(r.n_years), ...AM.map(([m]) => trendCell16(r[m]))]);
      AM.forEach(([m, t]) => { if (r[m].p < 0.05) sigRows.push({ v: vTitle(v), r, m: t, t: r[m] }); });
    });
    const fixed = [0.75, 0.75, 1.15, 0.6, 0.55];
    const rest = (tw - fixed.reduce((a, b) => a + b, 0)) / 4;
    s.addTable(rows, TABLE({ x: tx, y: 1.3, w: tw, colW: [...fixed, rest, rest, rest, rest], fontSize: 11, margin: 0.03 }));
    const tblH = 0.62 + 0.55 * v.regions.length;
    textBox(s, [
      { text: "Tendencia: % de la media por década, 2003–2024. ", options: { fontSize: 12, bold: true, color: C.text2 } },
      { text: VD[v.source] + ".", options: { fontSize: 12 } },
    ], { x: tx, y: Math.min(1.3 + tblH + 0.25, 5.4), w: tw, h: 1.3 });
    source(s, `${v.trends_csv} · ${v.figure}`);
    s.addNotes(`${vTitle(v)}, ${P(p)}. ${VD[v.source]}. ` + (v.n_noise ? `${v.n_noise} de ${v.n_pixels_total} píxeles son ruido (panel gris, fuera de la familia FDR). ` : "") +
      v.regions.map((r) => `${r.region}: ${r.n_pixels} píxeles, ${r.lat_mean}°N, mes pico ${r.peak_month}, ${r.n_years} años completos (${r.years}).`).join(" "));
  });

  const PER = 11;
  for (let i = 0; i < Math.max(sigRows.length, 1); i += PER) {
    const ch = sigRows.slice(i, i + PER), nCh = Math.ceil(sigRows.length / PER);
    s = content(`${P(p)}: todas las tendencias de cluster con p < 0,05${nCh > 1 ? ` (${i / PER + 1}/${nCh})` : ""}`, sec);
    if (!sigRows.length) { textBox(s, [{ text: "Ninguna tendencia de cluster llega a p < 0,05 en este percentil.", options: { fontSize: 18 } }], { x: 0.5, y: 1.5, w: 12, h: 1 }); break; }
    const t = [[TH("Regionalización", { align: "left" }), TH("Cluster"), TH("Lat °N"), TH("Métrica"), TH("%/década"), TH("p"), TH("FDR q")]];
    ch.forEach((x) => t.push([TD(x.v, { align: "left" }), TD(x.r.region === "noise" ? "ruido" : x.r.region, { bold: true, color: CL[x.r.region] || C.text1 }),
      TD(num(x.r.lat_mean)), TD(x.m), TD(sgn(x.t.pct), { bold: true, color: x.t.pct < 0 ? C.accent3 : C.accent1 }),
      TD(pf(x.t.p)), TD(x.t.q === null ? "fuera de familia" : pf(x.t.q))]));
    s.addTable(t, TABLE({ x: 0.5, y: 1.3, w: 12.3, colW: [4.6, 1.0, 1.0, 1.6, 1.3, 1.1, 1.7], rowH: 0.42, fontSize: 13 }));
    textBox(s, [{ text: "La media anual y el ruido no están en la familia FDR. Las regionalizaciones comparten píxeles: estas filas no son independientes.", options: { fontSize: 11, color: C.accent5 } }],
      { x: 0.5, y: Math.min(1.3 + 0.42 * (ch.length + 1) + 0.15, 6.45), w: 12.3, h: 0.4 });
    source(s, `results/16_trends_*_P${p}.csv`);
  }
});

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("Wrote " + OUT + " (" + pres._slides.length + " slides)");
})();
