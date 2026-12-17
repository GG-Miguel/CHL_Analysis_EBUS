// Deck: Canary EBUS chlorophyll results for P90 and P97.5
const pptxgen = require("pptxgenjs");
const { imageSize } = require("./imgsize");
const { applyTheme } = require("/home/mgg/.claude/remote/plugins/ba4e1350/a1f44bfdd2b3335f/skills/pptx/scripts/apply_theme.js");

const FIG = "/home/mgg/CHL_Analysis_EBUS/figures";
const OUT = process.argv[2];

const THEME = {
  name: "Afloramiento Canarias",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2631", lt1: "FFFFFF", dk2: "0E2F3D", lt2: "EAF2F1",
    accent1: "1F7A8C", accent2: "3BB273", accent3: "E76F51",
    accent4: "F4A259", accent5: "5C6B73", accent6: "BFD7EA",
    hlink: "1F7A8C", folHlink: "5C6B73",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Clorofila en el EBUS de Canarias: P90 y P97.5";
pres.author = "Oceanografía Física ULPGC";
const C = pres.SchemeColor;
const W = 13.333, H = 7.5;

// ---------------- Layouts ----------------
pres.defineSlideMaster({
  title: "TITULO",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.7,
      fontFace: THEME.headFontFace, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left" },
      text: "Título" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.95, w: 11.7, h: 1.6,
      fontFace: THEME.bodyFontFace, fontSize: 20, color: C.accent6, valign: "top", align: "left" },
      text: "Subtítulo" } },
  ],
});
pres.defineSlideMaster({
  title: "SECCION",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.4, w: 11.7, h: 1.4,
      fontFace: THEME.headFontFace, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left" },
      text: "Sección" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.95, w: 11.7, h: 1.0,
      fontFace: THEME.bodyFontFace, fontSize: 20, color: C.accent6, valign: "top", align: "left" },
      text: "Detalle" } },
  ],
  slideNumber: { x: 12.3, y: 6.95, w: 0.6, h: 0.35, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent6, align: "right" },
});
pres.defineSlideMaster({
  title: "CIERRE",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.3, w: 11.7, h: 1.3,
      fontFace: THEME.headFontFace, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left" },
      text: "Cierre" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 2.9, w: 11.7, h: 3.2,
      fontFace: THEME.bodyFontFace, fontSize: 22, color: C.background1, valign: "top", align: "left", paraSpaceAfter: 12 },
      text: "Puntos" } },
  ],
  slideNumber: { x: 12.3, y: 6.95, w: 0.6, h: 0.35, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent6, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENIDO",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.3, w: 12.1, h: 0.9,
      fontFace: THEME.headFontFace, fontSize: 30, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 },
      text: "Título" } },
    { text: { text: "Clorofila · EBUS de Canarias · P90 y P97.5",
      options: { x: 0.6, y: 6.95, w: 6, h: 0.35, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 6.95, w: 0.6, h: 0.35, fontFace: THEME.bodyFontFace, fontSize: 10, color: C.accent5, align: "right" },
});

// ---------------- Helpers ----------------
let objN = 0;
const nm = (p) => `${p}_${++objN}`;

function fitImage(slide, path, box, alt) {
  const { width, height } = imageSize(path);
  const r = width / height;
  let w = box.w, h = box.w / r;
  if (h > box.h) { h = box.h; w = box.h * r; }
  const x = box.x + (box.w - w) / 2, y = box.y + (box.h - h) / 2;
  slide.addImage({ path, x, y, w, h, altText: alt, objectName: nm("fig") });
  return { x, y, w, h };
}

function card(slide, x, y, w, h, fill = C.background2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: nm("card"),
  });
}

function textBox(slide, runs, opts) {
  slide.addText(runs, Object.assign({ isTextBox: true, fontFace: THEME.bodyFontFace, color: C.text1,
    valign: "top", margin: 0.08, objectName: nm("txt") }, opts));
}

// Note card: bold header + body lines (each a paragraph)
function noteCard(slide, x, y, w, h, header, lines, opts = {}) {
  card(slide, x, y, w, h, opts.fill || C.background2);
  const runs = [{ text: header, options: { bold: true, fontSize: opts.headSize || 16, color: opts.headColor || C.text2, breakLine: true, paraSpaceAfter: 4 } }];
  lines.forEach((l, i) => runs.push({ text: l, options: { fontSize: opts.size || 14, color: C.text1,
    bullet: opts.bullets ? { indent: 14 } : false, breakLine: i < lines.length - 1, paraSpaceAfter: 4 } }));
  textBox(slide, runs, { x: x + 0.15, y: y + 0.12, w: w - 0.3, h: h - 0.24 });
}

// Numbered circle + label (motif)
function numCircle(slide, x, y, n, color = C.accent1, d = 0.5) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { color, width: 0 }, objectName: nm("num") });
  slide.addText(String(n), { x, y, w: d, h: d, isTextBox: true, align: "center", valign: "middle", margin: 0,
    fontFace: THEME.headFontFace, fontSize: 18, bold: true, color: C.background1, objectName: nm("numtxt") });
}

function stat(slide, x, y, w, big, label, color = C.accent1) {
  textBox(slide, [{ text: big, options: { fontFace: THEME.headFontFace, fontSize: 44, bold: true, color } }],
    { x, y, w, h: 0.9, margin: 0, valign: "bottom" });
  textBox(slide, [{ text: label, options: { fontSize: 14, color: C.text1 } }], { x, y: y + 0.95, w, h: 0.9, margin: 0 });
}

function chip(slide, x, y, w, h, title, value, note, color = C.accent1) {
  card(slide, x, y, w, h);
  textBox(slide, [
    { text: title, options: { fontSize: 12, color: C.accent5, breakLine: true } },
    { text: value, options: { fontSize: 20, bold: true, color, breakLine: true } },
    { text: note, options: { fontSize: 12, color: C.text1 } },
  ], { x: x + 0.12, y: y + 0.08, w: w - 0.24, h: h - 0.16 });
}

function content(title, section) {
  const s = pres.addSlide({ masterName: "CONTENIDO", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}

const TBL = { fontFace: THEME.bodyFontFace, fontSize: 14, color: C.text1, valign: "middle" };
const TH = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, fontSize: 14 } });

// =====================================================================
// 1. Title
pres.addSection({ title: "Introducción" });
let s = pres.addSlide({ masterName: "TITULO", sectionTitle: "Introducción" });
s.addText("Clorofila en el EBUS de Canarias", { placeholder: "title" });
s.addText([
  { text: "Resultados para los umbrales P90 y P97.5", options: { breakLine: true } },
  { text: "MODIS-Aqua 8 días · 2002–2025 · Oceanografía Física, ULPGC · 26 nov 2026", options: { fontSize: 16 } },
], { placeholder: "body" });
s.addNotes("Presentación para entender los resultados del análisis de clorofila por umbrales y clusters estacionales, centrada en los umbrales P90 (10 % de píxeles más productivos) y P97.5 (2,5 %). Todos los resultados son posteriores a las correcciones del 26 de noviembre: percentiles sobre el campo completo, máscara de píxeles válidos, áreas de bins de igual área y umbral fijo B0.");

// 2. Key message
s = content("El mensaje principal", "Introducción");
stat(s, 0.8, 1.5, 3.6, "3", "regiones con ciclo estacional distinto, estables en P90 y P97.5", C.accent1);
stat(s, 4.85, 1.5, 3.6, "0", "tendencias de cluster significativas tras FDR (P90 y P97.5)", C.accent3);
stat(s, 8.9, 1.5, 3.8, "+9,6 %", "por década en el área P97.5 (p = 0,05; no significativa tras FDR)", C.accent2);
noteCard(s, 0.8, 4.0, 3.75, 2.6, "Lo robusto", [
  "Sur (~14–16°N): máximo en abril",
  "Cabo Blanco (~18–21°N): máximo en junio",
  "Norte (~22–25°N): máximo en septiembre",
], { bullets: true });
noteCard(s, 4.8, 4.0, 3.75, 2.6, "Lo que no cambia", [
  "Ni el fondo ni la amplitud estacional tienen tendencia tras FDR",
  "El área de clorofila alta en P90 es estable",
], { bullets: true });
noteCard(s, 8.8, 4.0, 3.75, 2.6, "Lo que hay que revisar", [
  "Fondo del norte (P97.5) en 2023–2024: ~5,4 mg m⁻³",
  "2002 y 2025 siguen en las métricas de área",
], { bullets: true, headColor: C.accent3 });
s.addNotes("Tres ideas: la estructura espacial de los ciclos estacionales es el resultado más sólido; no hay tendencias que sobrevivan a la corrección por comparaciones múltiples en P90 ni en P97.5; y el área por encima del P97.5 crece ~10 % por década, pero justo en el límite de significación y sin pasar el FDR.");

// 3. Method flow
s = content("Cómo se obtienen los resultados", "Introducción");
const steps = [
  ["Píxeles válidos", "Conectados al océano y con ≥ 25 % de datos"],
  ["Umbral fijo (B0)", "Pxx de la media 2002–2025, igual todos los años"],
  ["Ciclo estacional", "45 periodos de 8 días por píxel"],
  ["Clusters", "HDBSCAN-PCA y K-means (k = 3)"],
  ["Métricas anuales", "Fondo, pico y amplitud por cluster"],
  ["Tendencias", "Theil–Sen + Mann–Kendall + FDR"],
];
const sw = 1.95, sx0 = 0.6;
steps.forEach(([h, d], i) => {
  const x = sx0 + i * (sw + 0.08);
  numCircle(s, x + sw / 2 - 0.25, 1.45, i + 1, i < 2 ? C.accent5 : C.accent1);
  textBox(s, [
    { text: h, options: { bold: true, fontSize: 15, color: C.text2, breakLine: true } },
    { text: d, options: { fontSize: 13 } },
  ], { x, y: 2.05, w: sw, h: 1.3, align: "center" });
});
s.addTable([
  [TH(""), TH("P90"), TH("P97.5")],
  ["Umbral (media 2002–2025)", "1,06 mg m⁻³", "4,61 mg m⁻³"],
  ["Píxeles seleccionados", "21.844 (10 %)", "5.461 (2,5 %)"],
  ["Clusters HDBSCAN-PCA (ruido)", "3 (60 %)", "2 (23 %)"],
  ["Clusters K-means", "3", "3"],
].map((r, i) => i === 0 ? r : r.map((c, j) => ({ text: c, options: { bold: j === 0, fill: { color: i % 2 ? C.background2 : C.background1 } } }))),
{ x: 1.9, y: 3.75, w: 9.5, colW: [4.1, 2.7, 2.7], rowH: 0.48, ...TBL, border: { type: "none" }, objectName: nm("tbl") });
s.addNotes("Pipeline: (1) solo píxeles de océano con suficiente cobertura; (2) umbral fijo B0 = percentil de la clorofila media de todo el periodo, el mismo cada año, de modo que el área puede crecer o encogerse; (3) ciclo climatológico de 8 días por píxel; (4) se agrupan los píxeles por la forma de su ciclo; (5) para cada cluster se calcula la serie mensual media y, en cada año completo (2003–2024), el fondo (media de los 3 meses más bajos), el pico (máximo mensual) y la amplitud (pico − fondo); (6) tendencias con Theil–Sen y Mann–Kendall, corregidas por FDR (Benjamini–Hochberg). HDBSCAN deja como 'ruido' los píxeles que no encajan en ningún grupo denso: en P90 es el 60 %.");

// 4. How to read STL
s = content("Fondo, pico y amplitud: cómo se miden", "Introducción");
fitImage(s, `${FIG}/P97.5/09_decomposition_hdbscan_cluster1_P97.5.png`, { x: 0.5, y: 1.35, w: 6.9, h: 5.45 },
  "Descomposición STL del cluster sur de P97.5: serie original, tendencia, componente estacional y tendencia más residuo");
noteCard(s, 7.8, 1.45, 5.0, 2.05, "Tres métricas por año completo", [
  "Fondo: media de los 3 meses más bajos",
  "Pico: máximo mensual",
  "Amplitud: pico − fondo",
], { bullets: true });
noteCard(s, 7.8, 3.65, 5.0, 1.55, "STL solo como diagnóstico", [
  "Tendencia + residuo tiene la misma media anual que la serie: no es un fondo",
]);
noteCard(s, 7.8, 5.35, 5.0, 1.45, "Solo años completos", [
  "2002 y 2025 quedan fuera: les falta parte del ciclo",
], { headColor: C.accent3 });
s.addNotes("Ejemplo: cluster sur de P97.5 (~14°N). Antes se llamaba 'fondo' a la media anual de tendencia + residuo de STL, pero como la componente estacional promedia cero en el año, ese valor es igual a la media anual de clorofila (por eso salía tan alto, cerca del pico). Ahora el fondo es el nivel fuera de la estación de afloramiento: la media de los tres meses más bajos de cada año, que es 2–4 veces menor que la media anual. La amplitud es la diferencia entre el pico y ese fondo. Solo se usan años con los 12 meses (2003–2024). La subida de la tendencia STL al final es un efecto de borde y ya no afecta a las métricas.");

// ===================== P90 =====================
pres.addSection({ title: "P90" });
s = pres.addSlide({ masterName: "SECCION", sectionTitle: "P90" });
s.addText("P90 · el 10 % más productivo", { placeholder: "title" });
s.addText("21.844 píxeles · umbral 1,06 mg m⁻³", { placeholder: "body" });

s = content("P90: tres regímenes estacionales en la costa", "P90");
fitImage(s, `${FIG}/P90/08_seasonal_map_kmeans_P90.png`, { x: 0.4, y: 1.3, w: 4.4, h: 5.5 }, "Mapa de clusters K-means en P90");
fitImage(s, `${FIG}/P90/08_seasonal_map_hdbscan_P90.png`, { x: 4.85, y: 1.3, w: 4.4, h: 5.5 }, "Mapa de clusters HDBSCAN-PCA en P90");
noteCard(s, 9.45, 1.4, 3.45, 2.75, "K-means (izquierda)", [
  "Azul: sur, ~16°N",
  "Verde: Cabo Blanco, ~21°N",
  "Rojo: norte ~24°N e Iberia",
], { bullets: true });
noteCard(s, 9.45, 4.3, 3.45, 2.5, "HDBSCAN-PCA (derecha)", [
  "Solo el núcleo Senegal–Cabo Blanco",
  "60 % de los píxeles queda como ruido",
], { bullets: true, headColor: C.accent3 });
s.addNotes("K-means asigna todos los píxeles a uno de tres grupos: sur (C1, 10.186 píxeles, ~16°N), Cabo Blanco (C2, 5.218, ~21°N) y norte (C0, 6.440, ~24°N, que incluye también la costa ibérica y parte de Guinea porque comparten forma de ciclo). HDBSCAN solo agrupa las zonas densas: C0 sur ~14°N (5.880), C1 ~18°N (817) y C2 ~20°N (1.948); el resto (60 %) queda sin asignar. Hay que reajustar sus parámetros para P90.");

s = content("P90: el sur florece en primavera, el norte en otoño", "P90");
fitImage(s, `${FIG}/P90/08_seasonal_cycles_kmeans_P90.png`, { x: 0.5, y: 1.35, w: 7.6, h: 5.4 }, "Ciclos estacionales medios de los clusters K-means en P90");
noteCard(s, 8.5, 1.45, 4.35, 1.6, "Sur (azul, C1)", ["~6 mg m⁻³ de febrero a mayo; casi nada en verano"]);
noteCard(s, 8.5, 3.2, 4.35, 1.6, "Cabo Blanco (verde, C2)", ["Pulso corto en junio–julio (~6,5 mg m⁻³)"]);
noteCard(s, 8.5, 4.95, 4.35, 1.8, "Norte (rojo, C0)", ["Más constante; máximo en septiembre–noviembre (~6 mg m⁻³)"]);
s.addNotes("Las bandas sombreadas son ±1 desviación estándar entre píxeles del cluster. Lo que distingue a los clusters es el momento del máximo, no tanto su intensidad: el sur tiene afloramiento de invierno–primavera, Cabo Blanco un pulso de inicio de verano y el norte un máximo otoñal.");

s = content("P90: ninguna tendencia supera la corrección FDR", "P90");
fitImage(s, `${FIG}/P90/09_background_vs_seasonal_kmeans_P90.png`, { x: 0.4, y: 1.3, w: 12.5, h: 4.15 }, "Fondo y amplitud estacional por año para los clusters K-means de P90");
chip(s, 0.6, 5.6, 3.9, 1.2, "Fondo · C2 (20,7°N)", "+0,16 mg m⁻³/déc", "p = 0,055 · q = 0,47");
chip(s, 4.72, 5.6, 3.9, 1.2, "Amplitud · C1 sur (15,9°N)", "−0,78 mg m⁻³/déc", "p = 0,16 · q = 0,47");
chip(s, 8.84, 5.6, 3.9, 1.2, "Tests con p < 0,05", "0 de 18", "años completos 2003–2024", C.accent3);
s.addNotes("Figura K-means. Las líneas discontinuas son la tendencia de Theil–Sen. El fondo medio es de ~1,0 mg m⁻³ en el sur (C1), ~1,4 en Cabo Blanco (C2) y ~3,0 en el norte (C0), frente a picos de 5–6 mg m⁻³. Ninguno de los 18 tests de P90 (fondo, amplitud y pico para 6 clusters) tiene p < 0,05; el más cercano es un ligero aumento del fondo en Cabo Blanco (p = 0,055).");

s = content("P90: el área de clorofila alta se mantiene estable", "P90");
fitImage(s, `${FIG}/P90/05_trends_p90.png`, { x: 0.4, y: 1.3, w: 8.6, h: 5.5 }, "Métricas de parche por año sobre el umbral P90");
chip(s, 9.3, 1.4, 3.6, 1.2, "Área", "−1,0 %/déc", "p = 0,75");
chip(s, 9.3, 2.75, 3.6, 1.2, "Clorofila media en parches", "+3,1 %/déc", "p = 0,16");
chip(s, 9.3, 4.1, 3.6, 1.2, "Número de parches", "+15 %/déc", "p = 0,14", C.accent4);
chip(s, 9.3, 5.45, 3.6, 1.2, "Parche mayor", "−2,0 %/déc", "p = 0,79");
s.addNotes("Con el umbral fijo (1,06 mg m⁻³) el área sobre P90 ronda 450.000 km² y no tiene tendencia. El número de parches sube un 15 % por década sin ser significativo; en P85 ese aumento sí es significativo (+22 %/década, q = 0,049). 2002 y 2010 son años bajos; 2002 es incompleto (solo julio–diciembre).");

// ===================== P97.5 =====================
pres.addSection({ title: "P97.5" });
s = pres.addSlide({ masterName: "SECCION", sectionTitle: "P97.5" });
s.addText("P97.5 · los núcleos más intensos", { placeholder: "title" });
s.addText("5.461 píxeles · umbral 4,61 mg m⁻³", { placeholder: "body" });

s = content("P97.5: dos núcleos, Senegal–Mauritania y Cabo Blanco", "P97.5");
fitImage(s, `${FIG}/P97.5/08_seasonal_map_hdbscan_P97.5.png`, { x: 0.4, y: 1.3, w: 4.4, h: 5.5 }, "Mapa de clusters HDBSCAN-PCA en P97.5");
fitImage(s, `${FIG}/P97.5/08_seasonal_map_kmeans_P97.5.png`, { x: 4.85, y: 1.3, w: 4.4, h: 5.5 }, "Mapa de clusters K-means en P97.5");
noteCard(s, 9.45, 1.4, 3.45, 2.75, "HDBSCAN-PCA (izquierda)", [
  "Azul: sur, ~14,4°N",
  "Rojo: Cabo Blanco y norte, ~22,5°N",
  "Solo 23 % de ruido",
], { bullets: true });
noteCard(s, 9.45, 4.3, 3.45, 2.5, "K-means (derecha)", [
  "Mismos dos núcleos",
  "Añade un grupo intermedio, ~16,5°N",
], { bullets: true });
s.addNotes("En P97.5 la selección se concentra en la franja costera más productiva. HDBSCAN separa limpiamente dos grupos: C1 sur (2.407 píxeles, ~14,4°N) y C0 Cabo Blanco–norte (1.810, ~22,5°N), con solo un 23 % de ruido. K-means coincide y añade un grupo intermedio (C0, 1.043 píxeles, ~16,5°N) con máximo en junio.");

s = content("P97.5: el sur y el norte están en antifase", "P97.5");
fitImage(s, `${FIG}/P97.5/08_seasonal_cycles_hdbscan_P97.5.png`, { x: 0.5, y: 1.35, w: 7.6, h: 5.4 }, "Ciclos estacionales medios de los clusters HDBSCAN-PCA en P97.5");
noteCard(s, 8.5, 1.45, 4.35, 2.0, "Sur (azul, C1)", ["10–13 mg m⁻³ de febrero a mayo", "Cae por debajo de 2 en verano"], { bullets: true });
noteCard(s, 8.5, 3.6, 4.35, 2.0, "Norte (rojo, C0)", ["4–5 mg m⁻³ en invierno", "Máximo de 10–11 en septiembre–noviembre"], { bullets: true });
noteCard(s, 8.5, 5.75, 4.35, 1.0, "Cruce en junio (día ~170)", []);
s.addNotes("Los dos núcleos tienen ciclos casi opuestos: cuando el sur está en su máximo (primavera), el norte está en su mínimo, y al revés en otoño. Es coherente con la migración estacional del afloramiento a lo largo de la costa africana.");

s = content("P97.5: sin tendencias tras FDR; el sur tiende a bajar", "P97.5");
fitImage(s, `${FIG}/P97.5/09_background_vs_seasonal_hdbscan_P97.5.png`, { x: 0.4, y: 1.3, w: 12.5, h: 4.15 }, "Fondo y amplitud estacional por año para los clusters HDBSCAN-PCA de P97.5");
chip(s, 0.6, 5.6, 3.9, 1.2, "Amplitud · C1 sur (14,4°N)", "−1,27 mg m⁻³/déc", "p = 0,09 · q = 0,32");
chip(s, 4.72, 5.6, 3.9, 1.2, "Pico · K-means sur (14,3°N)", "−1,71 mg m⁻³/déc", "p = 0,03 · q = 0,32");
chip(s, 8.84, 5.6, 3.9, 1.2, "Fondo · C0 norte, 2023–24", "~5,4 mg m⁻³", "máximo de la serie; por confirmar", C.accent3);
s.addNotes("Figura HDBSCAN-PCA, años completos 2003–2024. El fondo es ~1,7 mg m⁻³ en el sur (C1) y ~4,1 en el norte (C0), donde el afloramiento es casi permanente. En el sur, el pico y la amplitud bajan ~10–14 % por década; en K-means el mismo núcleo sur (C2) llega a p = 0,03–0,05, pero nada pasa el FDR (q = 0,32). El fondo del norte sube a ~5,4 mg m⁻³ en 2023–2024, el máximo de la serie; ya no puede atribuirse a STL ni a 2025, así que conviene confirmarlo con ESA-CCI.");

s = content("P97.5: el área crece ~10 % por década, al límite", "P97.5");
fitImage(s, `${FIG}/P97.5/05_trends_p97.5.png`, { x: 0.4, y: 1.3, w: 8.6, h: 5.5 }, "Métricas de parche por año sobre el umbral P97.5");
chip(s, 9.3, 1.4, 3.6, 1.2, "Área", "+9,6 %/déc", "p = 0,050 · q = 0,38", C.accent2);
chip(s, 9.3, 2.75, 3.6, 1.2, "Clorofila media en parches", "−1,8 %/déc", "p = 0,21");
chip(s, 9.3, 4.1, 3.6, 1.2, "Número de parches", "−0,8 %/déc", "p = 0,94");
chip(s, 9.3, 5.45, 3.6, 1.2, "Parche mayor", "+7,9 %/déc", "p = 0,47");
s.addNotes("Con el umbral fijo de 4,61 mg m⁻³, el área de los núcleos más intensos pasa de ~100.000 a ~125.000 km² según la línea de Theil–Sen. El valor de 2025 (200.000 km²) es el máximo de la serie y corresponde a un año incompleto: hay que repetir la tendencia sin 2002 ni 2025 antes de interpretarla. La intensidad media dentro de los parches no cambia.");

// ===================== Synthesis =====================
pres.addSection({ title: "Síntesis" });
s = content("P90 frente a P97.5", "Síntesis");
const rows = [
  [TH(""), TH("P90"), TH("P97.5")],
  ["Píxeles y umbral", "21.844 · 1,06 mg m⁻³", "5.461 · 4,61 mg m⁻³"],
  ["Clusters HDBSCAN-PCA", "3, con 60 % de ruido", "2, con 23 % de ruido"],
  ["Regiones identificadas", "Sur, Cabo Blanco, norte", "Sur y Cabo Blanco–norte"],
  ["Fondo (3 meses más bajos)", "1,0–3,0 mg m⁻³", "1,7–4,3 mg m⁻³"],
  ["Tendencias de cluster (FDR)", "0 de 18", "0 de 15"],
  ["Área sobre el umbral", "−1,0 %/déc (p = 0,75)", "+9,6 %/déc (p = 0,050)"],
  ["Número de parches", "+15 %/déc (p = 0,14)", "−0,8 %/déc (p = 0,94)"],
];
s.addTable(rows.map((r, i) => i === 0 ? r : r.map((c, j) => ({ text: c, options: { bold: j === 0, fill: { color: i % 2 ? C.background2 : C.background1 } } }))),
  { x: 0.6, y: 1.45, w: 8.3, colW: [3.1, 2.6, 2.6], rowH: 0.56, ...TBL, border: { type: "none" }, objectName: nm("tbl") });
noteCard(s, 9.2, 1.45, 3.6, 4.35, "Lectura", [
  "P97.5 da clusters más limpios y fáciles de interpretar",
  "P90 cubre más superficie, pero HDBSCAN necesita reajuste",
  "Ninguno de los dos muestra tendencias robustas",
], { bullets: true });
s.addNotes("P97.5 ofrece una separación más clara (dos núcleos en antifase, poco ruido) y es el umbral donde aparece la única señal de área cercana a la significación. P90 describe mejor la extensión del sistema, pero con los parámetros actuales HDBSCAN deja fuera el 60 % de los píxeles.");

s = content("Precauciones antes de interpretar", "Síntesis");
const cautions = [
  ["Años incompletos", "Ya fuera de las métricas de cluster; aún dentro de las de área (2002 y 2025)"],
  ["Fondo del norte", "Sube a ~5,4 mg m⁻³ en 2023–2024 en P97.5: confirmar con ESA-CCI"],
  ["Ruido de HDBSCAN", "En P90 el 60 % de los píxeles no se asigna a ningún cluster"],
  ["Producto satelital", "La fragmentación coincide con ESA-CCI solo en 2003–2024 y allí no es significativa"],
];
cautions.forEach(([h, d], i) => {
  const col = i % 2, row = Math.floor(i / 2);
  const x = 0.6 + col * 6.15, y = 1.5 + row * 2.6;
  card(s, x, y, 5.95, 2.35);
  numCircle(s, x + 0.25, y + 0.3, i + 1, C.accent3, 0.55);
  textBox(s, [
    { text: h, options: { bold: true, fontSize: 18, color: C.text2, breakLine: true, paraSpaceAfter: 6 } },
    { text: d, options: { fontSize: 15 } },
  ], { x: x + 1.0, y: y + 0.25, w: 4.75, h: 1.9 });
});
s.addNotes("Estas cuatro limitaciones afectan a la lectura de las figuras de P90 y P97.5. Las métricas de cluster ya usan solo años completos (2003–2024), pero el área y los parches (notebook 05) aún incluyen 2002 y 2025. La comparación con ESA-CCI se hizo con el diagnóstico de fragmentación (benchmark/diagnostics).");

// Closing
s = pres.addSlide({ masterName: "CIERRE", sectionTitle: "Síntesis" });
s.addText("Próximos pasos", { placeholder: "title" });
s.addText([
  { text: "Excluir 2002 y 2025 también de las métricas de área", options: { bullet: true, breakLine: true } },
  { text: "Reajustar HDBSCAN para P90 y elegir el percentil principal", options: { bullet: true, breakLine: true } },
  { text: "Confirmar el umbral fijo B0 y redactar el apartado de Métodos", options: { bullet: true } },
], { placeholder: "body" });
s.addNotes("Tras excluir los años incompletos habrá que comprobar si se mantiene el aumento de área en P97.5 y el aumento del número de parches en P85–P90.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written", OUT);
})();
