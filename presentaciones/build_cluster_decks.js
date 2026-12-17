// Decks: time series and trends of every cluster, one deck per percentile.
// All numbers come from cluster_decks/data_P{p}.json, written by
// collect_cluster_data.py from the notebook-16 CSV outputs.
// Usage: node build_cluster_decks.js 95   (from presentaciones/)
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { imageSize } = require("./imgsize");
const { applyTheme } = require("/home/mgg/.claude/remote/plugins/ba4e1350/a1f44bfdd2b3335f/skills/pptx/scripts/apply_theme.js");

const PCT = process.argv[2];
const ROOT = "/home/mgg/CHL_Analysis_EBUS";
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "cluster_decks", `data_P${PCT}.json`), "utf8"));
const OUT = path.join(__dirname, "cluster_decks", `clusters_trends_P${PCT}.pptx`);
const MODIS = "MODIS_AQUA_CHL_8D_timeseries_canary_ebus.nc";

const THEME = {
  name: "Canary upwelling clusters",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2631", lt1: "FFFFFF", dk2: "0E2F3D", lt2: "EAF2F1",
    accent1: "1F7A8C", accent2: "3BB273", accent3: "C8553D",
    accent4: "F4A259", accent5: "5C6B73", accent6: "BFD7EA",
    hlink: "1F7A8C", folHlink: "5C6B73",
  },
};
// cluster colours exactly as in notebooks/16_region_timeseries.py (COLORS; noise = 0.45 grey)
const CL = { C0: "D62728", C1: "1F77B4", C2: "2CA02C", C3: "FF7F0E", C4: "9467BD", C5: "8C564B",
  C6: "E377C2", noise: "737373" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = `Cluster time series and trends, P${PCT}`;
pres.author = "Physical Oceanography, ULPGC";
const C = pres.SchemeColor;

// ---------------- layouts ----------------
pres.defineSlideMaster({
  title: "TITLE", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.9, w: 11.7, h: 1.8,
      fontFace: THEME.headFontFace, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left" },
      text: "Title" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.95, w: 11.7, h: 2.0,
      fontFace: THEME.bodyFontFace, fontSize: 20, color: C.accent6, valign: "top", align: "left" }, text: "Subtitle" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 12.3, h: 0.85,
      fontFace: THEME.headFontFace, fontSize: 30, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 },
      text: "Title" } },
    { text: { text: `Canary EBUS · seasonal-cycle clusters · P${PCT}`,
      options: { x: 0.5, y: 7.0, w: 6, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.55, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent5, align: "right" },
});
pres.defineSlideMaster({
  title: "CLOSING", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.6, w: 11.7, h: 1.0,
      fontFace: THEME.headFontFace, fontSize: 36, bold: true, color: C.background1, valign: "bottom", align: "left" },
      text: "Title" } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.55, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent6, align: "right" },
});

// ---------------- helpers ----------------
let objN = 0;
const nm = (p) => `${p}_${++objN}`;
const fmt = (v, d = 1) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
const pf = (p) => (p < 0.001 ? "<0.001" : p.toFixed(3));
const fmtInt = (n) => n.toLocaleString("en-US");

function fitImage(slide, file, box, alt) {
  const { width, height } = imageSize(file);
  const r = width / height;
  let w = box.w, h = box.w / r;
  if (h > box.h) { h = box.h; w = box.h * r; }
  slide.addImage({ path: file, x: box.x, y: box.y + (box.h - h) / 2, w, h, altText: alt, objectName: nm("fig") });
  return w;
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
const TH = (t, o = {}) => ({ text: t, options: Object.assign({ bold: true, color: C.background1,
  fill: { color: C.text2 }, align: "center" }, o) });
const sigMark = (m) => (m.q !== null && m.q < 0.05 ? " †" : m.p < 0.05 ? " *" : m.p < 0.1 ? " ·" : "");
function trendCell(m) {
  const strong = m.p < 0.05;
  return { text: [
    { text: fmt(m.pct) + sigMark(m), options: { bold: strong, color: strong ? (m.pct < 0 ? C.accent3 : C.accent1) : C.text1, breakLine: true } },
    { text: `p ${pf(m.p)}`, options: { fontSize: 10, color: C.accent5 } },
  ], options: { align: "center" } };
}
const METRICS = [["annual_mean", "Annual mean"], ["peak_mean", "Peak"], ["background_mean", "Background"],
  ["seasonal_amplitude", "Amplitude"]];
const lastSlide = () => pres._slides.length;

// ---------------- 1. title ----------------
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
s.addText(`Cluster time series and trends: P${PCT}`, { placeholder: "title" });
s.addText([
  { text: "HDBSCAN · GMM · SOM · spatial Ward", options: { breakLine: true } },
  { text: `MODIS-Aqua 8-day chlorophyll-a, complete years 2003–2024 · Canary EBUS · pixels with long-term mean ≥ P${PCT}`,
    options: { fontSize: 16 } },
], { placeholder: "body" });
s.addNotes(`One deck per percentile. This deck: pixels whose 2002–2025 mean chlorophyll is at or above the P${PCT} of the full valid field. Each regionalisation gets one slide with its map, the monthly regional series and the annual metrics with Theil–Sen trends, plus a table with the exact numbers.`);

// ---------------- 2. how to read ----------------
s = content("How to read the cluster slides", "Introduction");
card(s, 0.5, 1.4, 6.0, 5.3);
textBox(s, [
  { text: "Per cluster and complete year (12 months)", options: { bold: true, fontSize: 16, color: C.text2, breakLine: true, paraSpaceAfter: 6 } },
  { text: "Regional mean of the cluster's pixels at each 8-day step, then monthly mean", options: { bullet: { indent: 14 }, fontSize: 14, breakLine: true, paraSpaceAfter: 4 } },
  { text: "Annual mean: mean of the 12 months", options: { bullet: { indent: 14 }, fontSize: 14, breakLine: true, paraSpaceAfter: 4 } },
  { text: "Peak: highest month", options: { bullet: { indent: 14 }, fontSize: 14, breakLine: true, paraSpaceAfter: 4 } },
  { text: "Background: mean of the 3 lowest months", options: { bullet: { indent: 14 }, fontSize: 14, breakLine: true, paraSpaceAfter: 4 } },
  { text: "Amplitude: peak − background", options: { bullet: { indent: 14 }, fontSize: 14, breakLine: true, paraSpaceAfter: 10 } },
  { text: "Trends", options: { bold: true, fontSize: 16, color: C.text2, breakLine: true, paraSpaceAfter: 6 } },
  { text: "Theil–Sen slope in % of the mean per decade; Mann–Kendall p", options: { bullet: { indent: 14 }, fontSize: 14, breakLine: true, paraSpaceAfter: 4 } },
  { text: "BH-FDR within each regionalisation over clusters × (peak, background, amplitude); the noise group is left out", options: { bullet: { indent: 14 }, fontSize: 14, breakLine: true, paraSpaceAfter: 4 } },
  { text: "Tables: · p < 0.1   * p < 0.05   † FDR q < 0.05", options: { bullet: { indent: 14 }, fontSize: 14 } },
], { x: 0.7, y: 1.55, w: 5.6, h: 5.0 });
card(s, 6.85, 1.4, 6.0, 5.3);
textBox(s, [
  { text: "Sources", options: { bold: true, fontSize: 16, color: C.text2, breakLine: true, paraSpaceAfter: 6 } },
  { text: `Chlorophyll: ${MODIS} (MODIS-Aqua L3b 8-day)`, options: { bullet: { indent: 14 }, fontSize: 14, breakLine: true, paraSpaceAfter: 4 } },
  { text: "Cluster labels: results/08_cluster_labels_P*.npz (HDBSCAN), results/11_gmm_labels_P*.npz (GMM), results/12_ward_som_P*.npz (SOM, Ward)", options: { bullet: { indent: 14 }, fontSize: 14, breakLine: true, paraSpaceAfter: 4 } },
  { text: "Series, metrics and trends: notebooks/16_region_timeseries.py → results/16_trends_*.csv, results/16_regions_*.csv, figures/P*/16_timeseries_*.png", options: { bullet: { indent: 14 }, fontSize: 14, breakLine: true, paraSpaceAfter: 4 } },
  { text: `Code: branch feature/upwelling-regions at ${D.git_head}${D.nb16_modified ? " + uncommitted notebook-16 changes (HDBSCAN source, noise panel, regions CSV)" : ""}`, options: { bullet: { indent: 14 }, fontSize: 14, breakLine: true, paraSpaceAfter: 4 } },
  { text: "Cluster numbers are labels only: the same colour does not mean the same region in two methods", options: { bullet: { indent: 14 }, fontSize: 14 } },
], { x: 7.05, y: 1.55, w: 5.6, h: 5.0 });
s.addNotes("Definitions are those of src/statistics/background.py (annual_baseline_metrics) and src/statistics/regional.py (trend_table). Only years with all 12 months are used, so some clusters have fewer than 22 years; the number of years is given for every cluster.");

// ---------------- 3. overview ----------------
s = content("The nine regionalisations at a glance", "Introduction");
const ov = [[TH("Regionalisation", { align: "left" }), TH("Clusters"), TH("Pixels"), TH("Noise pixels"),
  TH("Trends p < 0.05"), TH("Trends q < 0.05")]];
D.variants.forEach((v) => {
  const regs = v.regions.filter((r) => r.region !== "noise");
  let n05 = 0, nq = 0;
  regs.forEach((r) => METRICS.forEach(([m]) => { if (r[m].p < 0.05) n05++; if (r[m].q !== null && r[m].q < 0.05) nq++; }));
  ov.push([v.title, String(v.k), fmtInt(v.n_pixels_total),
    v.n_noise ? `${fmtInt(v.n_noise)} (${(100 * v.n_noise / v.n_pixels_total).toFixed(1)} %)` : "—",
    `${n05} of ${regs.length * 4}`, `${nq} of ${regs.length * 3}`]);
});
s.addTable(ov, { x: 0.5, y: 1.4, w: 12.3, colW: [5.0, 1.2, 1.3, 1.9, 1.5, 1.4], fontFace: THEME.bodyFontFace,
  fontSize: 14, color: C.text1, valign: "middle", align: "center", border: { type: "solid", pt: 0.5, color: "D5DDE0" },
  rowH: 0.47, objectName: nm("tbl") });
textBox(s, [{ text: "p < 0.05 counted over 4 metrics per cluster (annual mean included); q < 0.05 over the 3 FDR metrics. Noise groups excluded from both counts. Source: results/16_trends_*.csv.", options: { fontSize: 11, color: C.accent5 } }],
  { x: 0.5, y: 6.35, w: 12.3, h: 0.5 });
s.addNotes("Counts computed from the notebook-16 trend tables of this percentile.");

// ---------------- 4. one slide per regionalisation ----------------
const sigRows = [];
const SECTIONS = new Set();
D.variants.forEach((v) => {
  const section = v.title.split(/[ ,]/)[0] === "Spatial" ? "Spatial Ward" : v.title.split(/[ ,]/)[0];
  if (!SECTIONS.has(section)) { pres.addSection({ title: section }); SECTIONS.add(section); }
  s = content(v.title, section);
  const figW = fitImage(s, path.join(ROOT, v.figure), { x: 0.4, y: 1.25, w: 6.1, h: 5.6 },
    `${v.title}: map of clusters and regional chlorophyll time series with trends, P${PCT}`);
  const tx = Math.max(0.4 + figW + 0.3, 6.0), tw = 12.85 - tx;
  const rows = [[TH("Cluster"), TH("Pixels"), TH("Lat °N\nmean (P10–P90)"), TH("Peak\nmonth"), TH("Years"),
    ...METRICS.map(([, t]) => TH(t))]];
  v.regions.forEach((r) => {
    rows.push([
      { text: r.region, options: { bold: true, color: CL[r.region] || C.text1 } },
      fmtInt(r.n_pixels), `${r.lat_mean.toFixed(1)} (${r.lat_p10}–${r.lat_p90})`, String(r.peak_month), String(r.n_years),
      ...METRICS.map(([m]) => trendCell(r[m])),
    ]);
    METRICS.forEach(([m, t]) => { if (r[m].p < 0.05) sigRows.push({ v: v.title, r, m: t, t: r[m] }); });
  });
  const fixed = [0.75, 0.75, 1.15, 0.6, 0.55];
  const rest = (tw - fixed.reduce((a, b) => a + b, 0)) / 4;
  s.addTable(rows, { x: tx, y: 1.3, w: tw, colW: [...fixed, rest, rest, rest, rest], fontFace: THEME.bodyFontFace,
    fontSize: 12, color: C.text1, valign: "middle", align: "center", border: { type: "solid", pt: 0.5, color: "D5DDE0" },
    margin: 0.03, objectName: nm("tbl") });
  const tblH = 0.62 + 0.55 * v.regions.length;
  textBox(s, [
    { text: "Trend: % of the mean per decade, 2003–2024. ", options: { fontSize: 12, bold: true, color: C.text2 } },
    { text: v.description + ".", options: { fontSize: 12, breakLine: true, paraSpaceAfter: 6 } },
    { text: `Source: ${v.trends_csv}; ${v.regions_csv}; figure ${v.figure}; labels ${v.labels_file} (${v.notebook}); chlorophyll ${MODIS}.`,
      options: { fontSize: 10, color: C.accent5 } },
  ], { x: tx, y: Math.min(1.3 + tblH + 0.25, 5.2), w: tw, h: 1.65 });
  const noteRegs = v.regions.map((r) => `${r.region}: ${r.n_pixels} pixels, ${r.lat_mean}°N, peak month ${r.peak_month}, ${r.n_years} complete years (${r.years}); annual mean ${fmt(r.annual_mean.pct)} %/decade (p ${pf(r.annual_mean.p)}), peak ${fmt(r.peak_mean.pct)} (p ${pf(r.peak_mean.p)}), background ${fmt(r.background_mean.pct)} (p ${pf(r.background_mean.p)}), amplitude ${fmt(r.seasonal_amplitude.pct)} (p ${pf(r.seasonal_amplitude.p)}).`);
  s.addNotes(`${v.title}, P${PCT}. ${v.description}. ` + (v.n_noise ? `${v.n_noise} of ${v.n_pixels_total} pixels are noise (grey panel, not in the FDR family). ` : "") + noteRegs.join(" "));
});

// ---------------- 5. all p < 0.05 ----------------
pres.addSection({ title: "Summary" });
const PER = 11;
const chunks = [];
for (let i = 0; i < Math.max(sigRows.length, 1); i += PER) chunks.push(sigRows.slice(i, i + PER));
chunks.forEach((ch, ci) => {
  s = content(`Every cluster trend with p < 0.05${chunks.length > 1 ? ` (${ci + 1}/${chunks.length})` : ""}`, "Summary");
  if (!sigRows.length) {
    textBox(s, [{ text: "No cluster trend reaches p < 0.05 at this percentile.", options: { fontSize: 18 } }], { x: 0.5, y: 1.5, w: 12, h: 1 });
    return;
  }
  const t = [[TH("Regionalisation", { align: "left" }), TH("Cluster"), TH("Lat °N"), TH("Metric"), TH("%/decade"), TH("p"), TH("FDR q")]];
  ch.forEach((x) => t.push([x.v, { text: x.r.region, options: { bold: true, color: CL[x.r.region] || C.text1 } },
    x.r.lat_mean.toFixed(1), x.m, { text: fmt(x.t.pct), options: { bold: true, color: x.t.pct < 0 ? C.accent3 : C.accent1 } },
    pf(x.t.p), x.t.q === null ? "not in family" : pf(x.t.q)]));
  s.addTable(t, { x: 0.5, y: 1.3, w: 12.3, colW: [4.6, 1.0, 1.0, 1.6, 1.3, 1.1, 1.7], fontFace: THEME.bodyFontFace,
    fontSize: 13, color: C.text1, valign: "middle", align: "center", border: { type: "solid", pt: 0.5, color: "D5DDE0" },
    rowH: 0.42, objectName: nm("tbl") });
  textBox(s, [{ text: "Annual mean is reported but not in the FDR family (q shown as \"not in family\"). Source: results/16_trends_*.csv of each regionalisation.", options: { fontSize: 11, color: C.accent5 } }],
    { x: 0.5, y: 6.45, w: 12.3, h: 0.4 });
  s.addNotes("Listed straight from the trend tables; the same pixels appear in several regionalisations, so these rows are not independent.");
});

// ---------------- 6. closing: data notes ----------------
s = pres.addSlide({ masterName: "CLOSING", sectionTitle: "Summary" });
s.addText("Notes on these numbers", { placeholder: "title" });
const nq = sigRows.filter((x) => x.t.q !== null && x.t.q < 0.05).length;
const fewYears = [];
D.variants.forEach((v) => v.regions.forEach((r) => { if (r.n_years < 22) fewYears.push(`${v.title} ${r.region} (${r.n_years})`); }));
const hd = D.variants.find((v) => v.source === "hdbscan");
const notes = [
  `${sigRows.length} cluster × metric trends have p < 0.05 at P${PCT}; ${nq} of them pass BH-FDR (q < 0.05).`,
  `HDBSCAN labels ${fmtInt(hd.n_noise)} of ${fmtInt(hd.n_pixels_total)} pixels (${(100 * hd.n_noise / hd.n_pixels_total).toFixed(1)} %) as noise; its series is shown in grey.`,
  fewYears.length ? `Clusters with fewer than 22 complete years (months missing in MODIS): ${fewYears.slice(0, 6).join("; ")}${fewYears.length > 6 ? `; and ${fewYears.length - 6} more` : ""}.` : "Every cluster has all 22 complete years.",
  "The regionalisations share pixels, so their trends are not independent tests of the same question.",
];
textBox(s, notes.map((t, i) => ({ text: t, options: { bullet: { indent: 18 }, fontSize: 18, color: C.background1,
  breakLine: i < notes.length - 1, paraSpaceAfter: 12 } })), { x: 0.8, y: 1.9, w: 11.7, h: 4.8 });
s.addNotes("All statements on this slide are counts from the same trend and region tables.");

pres.writeFile({ fileName: OUT }).then(async () => {
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT, "slides:", lastSlide());
});
