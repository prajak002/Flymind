// FlyMind SLM deck: 15 slides, diagram-first. node build.js <out.pptx>
const pptxgen = require("pptxgenjs");
const out = process.argv[2] || "FlyMind_SLM.pptx";
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };
pres.title = "FlyMind: from a fly connectome to a small language model";
pres.author = "FlyMind";

const INK = "1F2937", MUTED = "5B6472", WHITE = "FFFFFF", NIGHT = "0B2B2A";
const P = {
  teal: ["D7F0EC", "0F766E"], amber: ["FDEBC8", "B45309"], violet: ["E6DEFA", "6D28D9"],
  rose: ["FBDDE3", "BE123C"], blue: ["DCE9FB", "1D4ED8"], green: ["DFF0D0", "4D7C0F"], gray: ["F1F3F5", "4B5563"],
};

pres.defineSlideMaster({
  title: "Dark", background: { color: NIGHT },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.9, fontSize: 40, bold: true, color: WHITE, align: "left", valign: "top" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.2, h: 1.6, fontSize: 18, color: "BFE5DF", align: "left", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "DarkTop", background: { color: NIGHT },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.55, w: 11.7, h: 1.0, fontSize: 34, bold: true, color: WHITE, align: "left", valign: "middle" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Content", background: { color: WHITE },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 12.3, h: 0.95, fontSize: 30, bold: true, color: INK, align: "left", valign: "middle" }, text: "" } },
    { text: { text: "FlyMind · research prototype, not a medical device", options: { x: 0.5, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: MUTED } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.7, h: 0.3, fontSize: 10, color: MUTED, align: "right" },
});

let nObj = 0;
const nm = (p) => `${p}-${++nObj}`;
// rounded box with centred text
function box(s, x, y, w, h, text, o = {}) {
  const [fill, line] = P[o.c || "gray"];
  s.addText(text, {
    x, y, w, h, shape: o.shape || pres.ShapeType.roundRect, rectRadius: o.r === undefined ? 0.08 : o.r,
    fill: { color: o.fill || fill }, line: { color: o.line || line, width: o.lw || 1.25, dashType: o.dash || "solid" },
    fontSize: o.fs || 12, bold: !!o.bold, color: o.color || INK, align: o.align || "center", valign: o.valign || "middle",
    margin: o.margin === undefined ? 4 : o.margin, isTextBox: true, objectName: nm("box"), fit: "shrink",
  });
}
function txt(s, x, y, w, h, text, o = {}) {
  s.addText(text, {
    x, y, w, h, fontSize: o.fs || 14, bold: !!o.bold, italic: !!o.italic, color: o.color || INK, align: o.align || "left",
    valign: o.valign || "top", margin: o.margin === undefined ? 0 : o.margin, isTextBox: true, objectName: nm("text"),
    paraSpaceAfter: o.gap || 0,
  });
}
function arrow(s, x1, y1, x2, y2, o = {}) {
  s.addShape(pres.ShapeType.line, {
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipH: x2 < x1, flipV: y2 < y1,
    line: { color: o.color || INK, width: o.w || 1.5, dashType: o.dash || "solid", endArrowType: o.noHead ? "none" : "triangle" },
    objectName: nm("arrow"),
  });
}
// dashed region with a tag, like the framed modules in an architecture figure
function region(s, x, y, w, h, tag, c = "rose") {
  const [fill, line] = P[c];
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.06, fill: { color: fill, transparency: 65 }, line: { color: line, width: 1.25, dashType: "dash" }, objectName: nm("region") });
  if (tag) txt(s, x + 0.12, y + 0.05, w - 0.24, 0.3, tag, { fs: 12, bold: true, color: line });
}
function bullets(s, x, y, w, h, items, o = {}) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })), {
    x, y, w, h, fontSize: o.fs || 14, color: o.color || INK, valign: "top", margin: 0, paraSpaceAfter: o.gap === undefined ? 6 : o.gap,
    isTextBox: true, objectName: nm("bullets"),
  });
}
function content(title, notes) {
  const s = pres.addSlide({ masterName: "Content" });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
function stat(s, x, y, w, big, small, c) {
  const [fill, line] = P[c];
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h: 1.05, rectRadius: 0.08, fill: { color: fill }, line: { color: line, width: 1 }, objectName: nm("stat") });
  txt(s, x + 0.15, y + 0.08, w - 0.3, 0.5, big, { fs: 24, bold: true, color: line, valign: "middle" });
  txt(s, x + 0.15, y + 0.6, w - 0.3, 0.4, small, { fs: 12, color: INK });
}

// ---------------------------------------------------------------- 1 title
{
  const s = pres.addSlide({ masterName: "Dark" });
  s.addText("FlyMind: from a fly connectome to a small language model", { placeholder: "title" });
  s.addText("How biological attention shapes the FlyFormer architecture, and what a compact, private model can do for medical coding organisations such as RAAPID Inc", { placeholder: "body" });
  // motif: a small population graph
  const pts = [[9.6, 5.9], [10.5, 5.5], [11.4, 6.0], [12.1, 5.4], [10.1, 6.5], [11.2, 6.7], [12.2, 6.5]];
  const ed = [[0, 1], [1, 2], [2, 3], [0, 4], [4, 5], [5, 2], [5, 6], [3, 6], [1, 4]];
  ed.forEach(([a, b]) => arrow(s, pts[a][0] + 0.12, pts[a][1] + 0.12, pts[b][0] + 0.12, pts[b][1] + 0.12, { color: "3E8F86", w: 1, noHead: true }));
  pts.forEach(([x, y], i) => s.addShape(pres.ShapeType.ellipse, { x, y, w: 0.24, h: 0.24, fill: { color: i % 3 === 0 ? "F59E0B" : "5FD0C2" }, line: { color: NIGHT, width: 1 }, objectName: nm("node") }));
  s.addText("Research prototype · public data only · results reported with seeds and controls", { x: 0.8, y: 6.55, w: 8, h: 0.35, fontSize: 12, color: "8FBFB8", isTextBox: true, margin: 0 });
  s.addNotes("Opening slide. The deck explains what a small language model is, how the fly connectome becomes one, the attention mechanisms borrowed from fly circuits, the measured results, and the case for medical coding.");
}

// ---------------------------------------------------------------- 2 what is an SLM
{
  const s = content("A small language model keeps the patient note where it was written");
  region(s, 0.5, 1.45, 7.6, 2.45, "Large model in the cloud", "rose");
  box(s, 0.75, 2.15, 1.5, 1.0, "Clinical note\n(contains PHI)", { c: "gray" });
  arrow(s, 2.25, 2.65, 3.0, 2.65);
  box(s, 3.0, 2.15, 1.45, 1.0, "Internet\nand vendor API", { c: "rose" });
  arrow(s, 4.45, 2.65, 5.2, 2.65);
  box(s, 5.2, 2.0, 1.55, 1.3, "Large model\nbillions of parameters\nGPU cluster", { c: "rose", bold: true });
  arrow(s, 6.75, 2.65, 7.2, 2.65);
  box(s, 7.2, 2.3, 0.75, 0.7, "Codes", { c: "gray" });
  txt(s, 0.75, 3.35, 7.1, 0.4, "PHI leaves the building · cost grows with every chart · needs a connection", { fs: 12, color: P.rose[1], italic: true });

  region(s, 0.5, 4.15, 7.6, 2.55, "Small language model (SLM) on your own hardware", "teal");
  box(s, 0.75, 4.9, 1.5, 1.0, "Clinical note\n(contains PHI)", { c: "gray" });
  arrow(s, 2.25, 5.4, 3.4, 5.4);
  box(s, 3.4, 4.75, 2.6, 1.3, "SLM\nmillions of parameters\nserver, laptop or phone", { c: "teal", bold: true });
  arrow(s, 6.0, 5.4, 7.2, 5.4);
  box(s, 7.2, 5.05, 0.75, 0.7, "Codes", { c: "gray" });
  txt(s, 0.75, 6.2, 7.1, 0.4, "Data stays local · fixed hardware cost · works offline", { fs: 12, color: P.teal[1], italic: true });

  txt(s, 8.5, 1.45, 4.3, 0.4, "What makes a model \"small\"", { fs: 18, bold: true });
  bullets(s, 8.5, 1.95, 4.3, 2.6, [
    "Parameters counted in millions, not hundreds of billions",
    "Trained for a narrow job (here: reading clinical text) instead of everything",
    "Runs on one CPU or one modest GPU, so it can sit next to the data",
  ]);
  txt(s, 8.5, 4.55, 4.3, 0.4, "Where FlyMind sits", { fs: 18, bold: true });
  stat(s, 8.5, 5.05, 2.05, "1.3M – 49M", "parameters per FlyMind brain", "teal");
  stat(s, 10.75, 5.05, 2.05, "256 bytes", "byte vocabulary: any script", "amber");
  s.addNotes("The two lanes show the same task. In the top lane the note travels to a vendor. In the bottom lane the model travels to the note. FlyMind brains range from 1.3 million parameters (edge size) to about 49 million (FlyFormer-S used in the 10M-token study).");
}

// ---------------------------------------------------------------- 3 pipeline
{
  const s = content("FlyMind becomes an SLM in six steps, from wiring diagram to deployed model");
  const steps = [
    ["1  Connectome", "Wiring map of the adult male fly nervous system", "teal"],
    ["2  Population graph", "Neurons grouped into populations; who connects to whom", "teal"],
    ["3  FlyFormer", "A language model whose attention follows that graph", "violet"],
    ["4  Pretraining", "Learns to predict the next byte or token of public text", "amber"],
    ["5  Task heads", "ICD-10 codes, specialty, sentiment, summary", "blue"],
    ["6  Deployment", "Server, laptop or phone, next to the data", "green"],
  ];
  const w = 1.85, gap = 0.24, x0 = 0.5, y = 1.75;
  steps.forEach(([t, d, c], i) => {
    const x = x0 + i * (w + gap);
    box(s, x, y, w, 0.75, t, { c, bold: true, fs: 14 });
    box(s, x, y + 0.9, w, 1.35, d, { c: "gray", fs: 12, fill: WHITE, line: P[c][1] });
    if (i < steps.length - 1) arrow(s, x + w, y + 0.375, x + w + gap, y + 0.375);
  });
  region(s, 0.5, 4.3, 6.05, 1.95, "What biology contributes (steps 1 to 3)", "teal");
  bullets(s, 0.75, 4.75, 5.6, 1.9, [
    "A fixed map of which groups of neurons may talk to each other",
    "The sign of each connection: excitatory or inhibitory",
    "Named circuits with known jobs: navigation, memory, reward",
  ], { fs: 14 });
  region(s, 6.8, 4.3, 6.03, 1.95, "What machine learning contributes (steps 3 to 6)", "amber");
  bullets(s, 7.05, 4.75, 5.6, 1.9, [
    "Learned weights on every allowed connection",
    "Distillation from a larger teacher model",
    "Task heads and export formats for real devices",
  ], { fs: 14 });
  s.addNotes("Read the top row left to right. The lower panels separate what is taken from biology (structure) from what is learned (weights). The connectome is never changed by training; only the strengths on its connections are.");
}

// ---------------------------------------------------------------- 4 connectome
{
  const s = content("The raw material is a complete wiring map, coarse-grained into populations");
  stat(s, 0.5, 1.5, 2.3, "166,700", "neurons (MaleCNS v1.0)", "teal");
  stat(s, 2.95, 1.5, 2.3, "6,242,085", "connections of 5+ synapses", "teal");
  stat(s, 0.5, 2.7, 2.3, "18,926", "sensory and ascending inputs", "blue");
  stat(s, 2.95, 2.7, 2.3, "1,314", "descending outputs", "amber");
  stat(s, 0.5, 3.9, 2.3, "902", "modulatory neurons (dopamine-like)", "rose");
  stat(s, 2.95, 3.9, 2.3, "11,779", "cell types", "violet");
  txt(s, 0.5, 5.2, 4.75, 1.5, "Text enters through the input neurons, travels only along real connections, and is read out from the descending neurons.", { fs: 14 });

  // neurons -> populations -> graph
  region(s, 5.7, 1.5, 2.2, 4.0, "Neurons", "gray");
  const dots = [[5.95, 2.1], [6.4, 2.3], [6.9, 2.05], [7.35, 2.35], [6.1, 2.8], [6.65, 2.9], [7.2, 3.0], [5.95, 3.5], [6.5, 3.6], [7.05, 3.7], [7.45, 3.5], [6.2, 4.3], [6.8, 4.4], [7.3, 4.3], [6.0, 4.9], [6.6, 5.0], [7.2, 4.95]];
  const cols = ["0F766E", "0F766E", "B45309", "B45309", "0F766E", "6D28D9", "B45309", "6D28D9", "6D28D9", "1D4ED8", "1D4ED8", "BE123C", "1D4ED8", "BE123C", "BE123C", "4D7C0F", "4D7C0F"];
  dots.forEach(([x, y], i) => s.addShape(pres.ShapeType.ellipse, { x, y, w: 0.2, h: 0.2, fill: { color: cols[i] }, line: { color: WHITE, width: 0.75 }, objectName: nm("neuron") }));
  arrow(s, 7.95, 3.5, 8.6, 3.5);
  txt(s, 7.8, 2.85, 1.0, 0.6, "group by\ncell type", { fs: 11, color: MUTED, align: "center" });
  region(s, 8.65, 1.5, 4.2, 4.0, "Population graph (64 populations by default)", "teal");
  const pp = { A: [9.0, 2.3, "teal", "Sensory"], B: [11.0, 2.3, "violet", "Central\ncomplex"], C: [9.0, 3.6, "amber", "Mushroom\nbody"], D: [11.0, 3.6, "rose", "Dopamine"], E: [10.0, 4.7, "blue", "Descending"] };
  Object.values(pp).forEach(([x, y, c, t]) => box(s, x, y, 1.45, 0.65, t, { c, fs: 11, bold: true }));
  arrow(s, 10.45, 2.62, 11.0, 2.62); arrow(s, 9.72, 2.95, 9.72, 3.6); arrow(s, 11.72, 2.95, 11.72, 3.6);
  arrow(s, 10.45, 3.92, 11.0, 3.92, { dash: "dash", color: P.rose[1] }); arrow(s, 9.72, 4.25, 10.3, 4.7); arrow(s, 11.72, 4.25, 11.15, 4.7);
  box(s, 5.7, 5.75, 2.2, 0.95, "Mask\nwhich pairs connect", { c: "gray", fs: 12 });
  box(s, 8.65, 5.75, 2.0, 0.95, "Prior\nsynapse counts", { c: "teal", fs: 12 });
  box(s, 10.85, 5.75, 2.0, 0.95, "Sign\nexcite or inhibit", { c: "amber", fs: 12 });
  s.addNotes("The six numbers come from the connectome loader's own log. Coarse-graining keeps three things per pair of populations: whether they connect (mask), how strongly (prior from synapse counts) and the sign of the connection. The full-resolution variant on the next slide skips the grouping and keeps every neuron.");
}

// ---------------------------------------------------------------- 5 three model families
{
  const s = content("Three FlyMind model families trade biological detail for size and speed");
  const colsX = [0.5, 4.72, 8.94], w = 3.9;
  const fam = [
    ["Full-resolution brains", "rose", "Every neuron and every connection is a unit of the model. Several whole brains act as experts and each token visits its top two.",
      [["91.5M", "parameters, 6 brains"], ["47 ms", "per byte, one server CPU core"]], "Research scale: too heavy for a phone today"],
    ["FlyFormer", "violet", "Each population is a small vector. Attention runs inside a population over time, then across the population graph.",
      [["1.2M – 6.7M", "parameters, edge sizes"], ["0.95 ms", "per byte, 1.2M model, server core"]], "Most literal use of fly circuits"],
    ["FlyFormer-S", "teal", "A transformer-width stream in which every dimension belongs to a population. Wiring masks a recurrent state path.",
      [["1.3M – 49M", "parameters"], ["0.21 ms", "per byte, 1.3M model, server core"]], "Strongest so far: the one planned for deployment"],
  ];
  fam.forEach(([t, c, d, st, foot], i) => {
    const x = colsX[i];
    box(s, x, 1.5, w, 0.6, t, { c, bold: true, fs: 16 });
    txt(s, x + 0.05, 2.25, w - 0.1, 1.4, d, { fs: 14 });
    st.forEach(([big, small], j) => {
      const [fill, line] = P[c];
      s.addShape(pres.ShapeType.roundRect, { x, y: 3.45 + j * 1.05, w, h: 0.9, rectRadius: 0.08, fill: { color: fill }, line: { color: line, width: 1 }, objectName: nm("stat") });
      txt(s, x + 0.15, 3.5 + j * 1.05, 1.75, 0.8, big, { fs: 20, bold: true, color: line, valign: "middle" });
      txt(s, x + 1.95, 3.5 + j * 1.05, w - 2.1, 0.8, small, { fs: 12, valign: "middle" });
    });
    txt(s, x + 0.05, 5.65, w - 0.1, 0.4, foot, { fs: 13, italic: true, color: P[c][1] });
  });
  arrow(s, 0.5, 6.6, 12.84, 6.6, { color: MUTED });
  txt(s, 3.5, 6.25, 6.33, 0.28, "more compact, faster, closer to a standard transformer", { fs: 12, color: MUTED, align: "center" });
  s.addNotes("Speeds are single-thread measurements on a server CPU core with the plain Swift implementation, not phone measurements. The full-resolution figure is a PyTorch forward pass. FlyFormer-S at 49M parameters is the size used in the 10M-token comparison in the project README.");
}

// ---------------------------------------------------------------- 6 biological attention
{
  const s = content("Four fly circuits become four attention mechanisms in the model");
  const rows = [
    ["Synapses between populations", "Synaptic attention", "A population may only attend to populations it is wired to. Synapse counts set the starting preference; excitatory or inhibitory sign is fixed.", "teal"],
    ["Dopamine neurons", "Modulatory gain", "Dopamine-like populations scale how strongly an attention head speaks at each moment: a learned \"how much to trust this\" signal.", "rose"],
    ["Central complex (the fly's compass)", "Path-integrated position", "Instead of counting 1, 2, 3, the model integrates a learned speed signal, so position in the text is computed the way a fly tracks heading.", "violet"],
    ["Mushroom body (the fly's memory)", "Sparse associative memory", "Only the top few \"Kenyon cell\" keys fire for each input. Pairs are written with a Hebbian rule and recalled later.", "amber"],
  ];
  const y0 = 1.5, rh = 1.08;
  txt(s, 0.5, y0 - 0.02, 2.9, 0.3, "In the fly", { fs: 12, bold: true, color: MUTED });
  txt(s, 4.15, y0 - 0.02, 2.9, 0.3, "In the model", { fs: 12, bold: true, color: MUTED });
  txt(s, 7.35, y0 - 0.02, 5.4, 0.3, "What it does", { fs: 12, bold: true, color: MUTED });
  rows.forEach(([bio, mech, what, c], i) => {
    const y = y0 + 0.35 + i * rh;
    box(s, 0.5, y, 2.9, 0.85, bio, { c, fs: 13, fill: WHITE, line: P[c][1] });
    arrow(s, 3.4, y + 0.42, 4.15, y + 0.42, { color: P[c][1] });
    box(s, 4.15, y, 2.9, 0.85, mech, { c, fs: 14, bold: true });
    txt(s, 7.35, y, 5.45, 0.85, what, { fs: 13, valign: "middle" });
  });
  box(s, 0.5, 6.3, 12.33, 0.5, "Plus ordinary causal attention over time inside each population, so the model reads text left to right like any language model", { c: "gray", fs: 13 });
  s.addNotes("Each row maps a circuit to the mechanism that carries its name in the code. These are design choices inspired by the circuits. Whether the real wiring itself improves accuracy is a separate, measured question, answered on the evidence slide.");
}

// ---------------------------------------------------------------- 7 FlyFormer block
{
  const s = content("FlyFormer: attention inside each population, then across the wiring graph");
  box(s, 0.5, 2.55, 1.25, 0.9, "Text\nbytes or tokens", { c: "gray", fs: 12 });
  arrow(s, 1.75, 3.0, 2.15, 3.0);
  box(s, 2.15, 2.55, 1.35, 0.9, "Embed into\nsensory\npopulations", { c: "blue", fs: 12 });
  arrow(s, 3.5, 3.0, 3.9, 3.0);
  region(s, 3.9, 1.5, 6.85, 3.0, "FlyFormer block  × L layers", "rose");
  const bx = [4.1, 5.45, 6.8, 8.15, 9.5], bl = [["PopNorm", "gray"], ["Membrane\nkernel", "amber"], ["Temporal\nattention", "violet"], ["Synaptic\nattention", "teal"], ["Population\nMLP", "blue"]];
  bl.forEach(([t, c], i) => { box(s, bx[i], 2.55, 1.1, 0.9, t, { c, fs: 12, bold: true }); if (i < 4) arrow(s, bx[i] + 1.1, 3.0, bx[i + 1], 3.0); });
  txt(s, 4.1, 3.55, 1.1, 0.6, "normalise each population", { fs: 10, color: MUTED, align: "center" });
  txt(s, 5.45, 3.55, 1.1, 0.6, "leaky memory of recent input", { fs: 10, color: MUTED, align: "center" });
  txt(s, 6.8, 3.55, 1.1, 0.6, "over time, causal", { fs: 10, color: MUTED, align: "center" });
  txt(s, 8.15, 3.55, 1.1, 0.6, "over the graph", { fs: 10, color: MUTED, align: "center" });
  txt(s, 9.5, 3.55, 1.1, 0.6, "per-population update", { fs: 10, color: MUTED, align: "center" });
  // skip connection
  arrow(s, 4.0, 2.2, 10.65, 2.2, { color: MUTED, dash: "dash" });
  txt(s, 6.3, 1.9, 2.4, 0.28, "residual path", { fs: 10, color: MUTED, align: "center" });
  arrow(s, 10.75, 3.0, 11.15, 3.0);
  box(s, 11.15, 2.55, 1.65, 0.9, "Read descending\npopulations →\nnext-token odds", { c: "green", fs: 12 });
  // synaptic attention detail
  region(s, 0.5, 5.0, 7.3, 1.8, "Inside synaptic attention", "teal");
  const dx = [0.7, 2.5, 4.3, 6.1];
  [["Wiring mask", "only wired pairs"], ["+ log prior", "synapse counts"], ["× Dale sign", "excite / inhibit"], ["× dopamine gain", "modulation"]].forEach(([a, b], i) => {
    box(s, dx[i], 5.5, 1.55, 0.6, a, { c: "teal", fs: 12, bold: true, fill: WHITE });
    txt(s, dx[i], 6.15, 1.55, 0.5, b, { fs: 11, color: MUTED, align: "center" });
    if (i < 3) arrow(s, dx[i] + 1.55, 5.8, dx[i + 1], 5.8);
  });
  region(s, 8.05, 5.0, 4.78, 1.8, "Optional modules after a block", "violet");
  box(s, 8.25, 5.5, 1.4, 0.95, "Central-complex mixer", { c: "violet", fs: 12 });
  box(s, 9.75, 5.5, 1.4, 0.95, "Mushroom-body memory", { c: "amber", fs: 12 });
  box(s, 11.25, 5.5, 1.4, 0.95, "Router over several brains", { c: "blue", fs: 12 });
  s.addNotes("Read the top row left to right. Temporal attention is the ordinary kind, but confined to one population. Synaptic attention is the fly-specific step: the four boxes at the bottom left show how the connectome enters the attention scores. The optional modules were built and verified; in testing they did not improve accuracy at small size.");
}

// ---------------------------------------------------------------- 8 FlyFormer-S block
{
  const s = content("FlyFormer-S: a transformer stream whose every dimension belongs to a population");
  box(s, 0.5, 3.35, 1.2, 0.9, "Stream x\nT steps × D dims", { c: "gray", fs: 12 });
  arrow(s, 1.7, 3.8, 2.0, 3.8);
  region(s, 2.0, 1.5, 3.75, 4.3, "1  Synaptic state (wiring-masked)", "teal");
  box(s, 2.2, 2.05, 1.05, 0.6, "LayerNorm", { c: "gray", fs: 11 });
  box(s, 2.2, 2.95, 1.6, 0.75, "Candidate\nmask ⊙ sign ⊙ W", { c: "teal", fs: 11, bold: true });
  box(s, 3.95, 2.95, 1.6, 0.75, "Gate a\nσ(mask ⊙ W)", { c: "amber", fs: 11, bold: true });
  arrow(s, 2.72, 2.65, 2.9, 2.95); arrow(s, 3.25, 2.35, 4.6, 2.95);
  box(s, 2.6, 4.1, 2.55, 0.7, "hₜ = aₜ·hₜ₋₁ + (1−aₜ)·candₜ", { c: "teal", fs: 12, bold: true, fill: WHITE });
  arrow(s, 3.0, 3.7, 3.4, 4.1); arrow(s, 4.75, 3.7, 4.35, 4.1);
  txt(s, 2.2, 4.95, 3.35, 0.75, "A running memory per dimension; input only flows along real wiring", { fs: 11, color: MUTED });
  arrow(s, 5.75, 3.8, 6.05, 3.8);
  region(s, 6.05, 1.5, 4.2, 4.3, "2  Attention with fly positions and gains", "violet");
  box(s, 6.25, 2.05, 1.05, 0.6, "LayerNorm", { c: "gray", fs: 11 });
  box(s, 6.25, 2.95, 1.85, 0.75, "Central-complex dims\n→ position pₜ", { c: "violet", fs: 11, bold: true });
  box(s, 8.25, 2.95, 1.8, 0.75, "Dopamine dims\n→ head gain", { c: "rose", fs: 11, bold: true });
  arrow(s, 6.8, 2.65, 7.0, 2.95); arrow(s, 7.3, 2.35, 9.0, 2.95);
  box(s, 6.6, 4.1, 3.1, 0.7, "Causal attention, rotated by pₜ, × gain", { c: "violet", fs: 12, bold: true, fill: WHITE });
  arrow(s, 7.2, 3.7, 7.6, 4.1); arrow(s, 9.15, 3.7, 8.75, 4.1);
  txt(s, 6.25, 4.95, 3.8, 0.75, "Position is integrated, not counted; dopamine decides how loudly each head speaks", { fs: 11, color: MUTED });
  arrow(s, 10.25, 3.8, 10.55, 3.8);
  region(s, 10.55, 1.5, 2.28, 4.3, "3  MLP", "blue");
  box(s, 10.75, 2.05, 1.88, 0.6, "LayerNorm", { c: "gray", fs: 11 });
  box(s, 10.75, 3.25, 1.88, 1.1, "SwiGLU\ngated feed-forward", { c: "blue", fs: 12, bold: true });
  arrow(s, 11.69, 2.65, 11.69, 3.25);
  txt(s, 10.75, 4.95, 1.9, 0.75, "Same as a modern transformer", { fs: 11, color: MUTED });
  box(s, 0.5, 6.05, 12.33, 0.75, "Each of the three parts adds its output back to the stream. Stack 5 to 12 of these blocks, then read next-token odds from the stream.", { c: "gray", fs: 13 });
  s.addNotes("This is the architecture that matched a size-matched transformer within about one percent. Part 1 is where the connectome enters: the mask and sign come from the population graph. Part 2 uses two small groups of dimensions, those owned by central-complex and dopamine populations, to steer ordinary attention. Part 3 is unchanged from a standard transformer.");
}

// ---------------------------------------------------------------- 9 training
{
  const s = content("Training: public text first, a larger teacher second, clinical tasks last");
  region(s, 0.5, 1.5, 3.9, 2.6, "A  Pretraining", "amber");
  box(s, 0.7, 2.0, 1.6, 0.9, "Public text\nFineWeb, PMC,\nDolma, Sangraha", { c: "gray", fs: 11 });
  arrow(s, 2.3, 2.45, 2.7, 2.45);
  box(s, 2.7, 2.0, 1.5, 0.9, "FlyFormer\nstudent", { c: "teal", bold: true, fs: 13 });
  txt(s, 0.7, 3.1, 3.5, 1.3, "Predict the next token. No labels needed, so any public text helps.", { fs: 13 });
  arrow(s, 4.4, 2.8, 4.72, 2.8);
  region(s, 4.72, 1.5, 3.9, 2.6, "B  Distillation", "violet");
  box(s, 4.92, 2.0, 1.5, 0.9, "Larger teacher\nmodel", { c: "violet", bold: true, fs: 13 });
  arrow(s, 6.42, 2.45, 6.92, 2.45, { color: P.violet[1] });
  box(s, 6.92, 2.0, 1.5, 0.9, "FlyFormer\nstudent", { c: "teal", bold: true, fs: 13 });
  txt(s, 4.92, 3.1, 3.5, 1.3, "The teacher passes on its full probability spread (soft odds), not just the right answer.", { fs: 13 });
  arrow(s, 8.62, 2.8, 8.94, 2.8);
  region(s, 8.94, 1.5, 3.9, 2.6, "C  Task heads", "blue");
  box(s, 9.14, 2.0, 1.5, 0.9, "Pretrained\nFlyFormer", { c: "teal", bold: true, fs: 13 });
  arrow(s, 10.64, 2.45, 11.04, 2.45);
  box(s, 11.04, 2.0, 1.6, 0.9, "ICD-10 · specialty\nsentiment\nsummary", { c: "blue", fs: 11 });
  txt(s, 9.14, 3.1, 3.5, 1.3, "Small output layers are fine-tuned on public clinical sets (CodiEsp, MTSamples, SST-2).", { fs: 13 });

  txt(s, 0.5, 4.35, 6.4, 0.4, "Measured effect of distillation (FlyFormer-S, 10M tokens, 3 seeds)", { fs: 14, bold: true });
  s.addChart(pres.charts.BAR, [
    { name: "No teacher", labels: ["FineWeb", "Dolma", "PMC (medical)"], values: [2.108, 2.221, 1.937] },
    { name: "With teacher", labels: ["FineWeb", "Dolma", "PMC (medical)"], values: [2.030, 2.136, 1.840] },
  ], { x: 0.5, y: 4.75, w: 6.4, h: 2.15, barDir: "col", barGrouping: "clustered", chartColors: ["9CA3AF", "0F766E"], showLegend: true, legendPos: "r", legendFontSize: 11, legendFontFace: "+mn-lt",
    showValue: true, dataLabelFontSize: 10, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.000", dataLabelColor: INK, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", catAxisLabelColor: MUTED,
    valAxisMinVal: 1.6, valAxisMaxVal: 2.4, valAxisLabelFontSize: 10, valAxisLabelFontFace: "+mn-lt", valAxisLabelColor: MUTED, valGridLine: { color: "E5E7EB", size: 0.5 }, catGridLine: { style: "none" } });
  region(s, 7.2, 4.35, 5.63, 2.5, "Reading", "teal");
  bullets(s, 7.4, 4.85, 5.25, 1.9, [
    "Bits per byte: lower is better. The axis starts at 1.6",
    "The teacher helps on every seed and every domain, including medical text (1.937 → 1.840)",
    "A shuffled-wiring student gains just as much, so this is a training gain, not a wiring gain",
  ], { fs: 13 });
  s.addNotes("The chart uses the numbers in the project README: FlyFormer-S with real wiring, with and without distillation, mean of three seeds. The value axis is truncated at 1.6 so the differences are visible; the gains are about four to five percent.");
}

// ---------------------------------------------------------------- 10 evidence
{
  const s = content("Evidence: FlyFormer-S comes within 1% of a transformer; the wiring is not yet the reason");
  txt(s, 0.5, 1.45, 7.2, 0.4, "Edge-size models, 1.2M to 1.6M parameters, 3 seeds each (bits per byte, lower is better)", { fs: 13, bold: true });
  s.addChart(pres.charts.BAR, [{ name: "bits/byte", labels: ["FlyFormer (base)", "2 brains + central complex + mushroom body", "FlyFormer-S, real wiring", "Size-matched transformer", "FlyFormer-S, no wiring mask"], values: [2.246, 2.166, 2.017, 2.001, 1.966] }],
    { x: 0.5, y: 1.85, w: 7.2, h: 3.3, barDir: "bar", chartColors: ["0F766E"], showLegend: false, showValue: true, dataLabelFormatCode: "0.000", dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt", dataLabelColor: INK, dataLabelPosition: "outEnd",
      catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", catAxisLabelColor: INK, catAxisOrientation: "maxMin", valAxisMinVal: 1.8, valAxisMaxVal: 2.3, valAxisLabelFontSize: 10, valAxisLabelFontFace: "+mn-lt", valAxisLabelColor: MUTED,
      valGridLine: { color: "E5E7EB", size: 0.5 }, catGridLine: { style: "none" } });
  txt(s, 0.5, 5.2, 7.2, 0.3, "The axis starts at 1.8. Trained on 20M bytes of English; scored on held-out text.", { fs: 11, color: MUTED });
  region(s, 0.5, 5.6, 7.2, 1.25, "Wiring controls for FlyFormer-S (3 seeds each)", "gray");
  const ctl = [["Real", "2.017"], ["Shuffled", "2.014"], ["Random", "2.010"], ["No mask", "1.966"]];
  ctl.forEach(([a, b], i) => { box(s, 0.7 + i * 1.72, 6.0, 1.6, 0.7, `${a}\n${b}`, { c: i === 3 ? "teal" : "gray", fs: 12, bold: i === 3, fill: i === 3 ? undefined : WHITE }); });
  txt(s, 8.1, 1.45, 4.7, 0.4, "What the numbers say", { fs: 18, bold: true });
  bullets(s, 8.1, 1.95, 4.7, 3.3, [
    "FlyFormer-S is about 10% better than the original FlyFormer and within 1% of a transformer of the same size",
    "Adding more brains and circuit modules helped a little (3.6%) but stayed far behind",
    "Real, shuffled and random wiring score the same within seed noise, and removing the mask is best",
  ], { fs: 14, gap: 10 });
  region(s, 8.1, 5.3, 4.73, 1.55, "Honest position", "amber");
  txt(s, 8.3, 5.72, 4.35, 1.1, "The architecture is competitive. The claim that the fly's wiring adds accuracy is not supported yet and is still under test.", { fs: 13 });
  s.addNotes("All five bars are means of three seeds from the December 2026 confirmation run. The seed spread at this budget is about one and a half percent, so the three wiring arms are a tie. This slide is deliberately candid: it separates what is demonstrated (a compact architecture that keeps up with a transformer) from what is hoped for (a benefit from the biological wiring).");
}

// ---------------------------------------------------------------- 11 medical coding workflow
{
  const s = content("In medical coding, the SLM drafts and the human coder decides");
  box(s, 0.5, 1.7, 1.7, 1.1, "Clinical note\ndischarge summary,\nprogress note", { c: "gray", fs: 12 });
  arrow(s, 2.2, 2.25, 2.6, 2.25);
  box(s, 2.6, 1.7, 1.6, 1.1, "Prepare\nsplit sections,\nclean text", { c: "gray", fs: 12 });
  arrow(s, 4.2, 2.25, 4.6, 2.25);
  region(s, 4.6, 1.45, 4.2, 3.6, "FlyMind SLM, running inside the organisation", "teal");
  box(s, 4.8, 1.95, 1.7, 0.75, "FlyFormer\nencoder", { c: "teal", bold: true, fs: 13 });
  arrow(s, 6.5, 2.32, 6.9, 2.32);
  box(s, 6.9, 1.95, 1.7, 0.75, "ICD-10 code\ncandidates", { c: "blue", bold: true, fs: 12 });
  box(s, 4.8, 3.0, 1.7, 0.75, "Retrieval\nof similar notes", { c: "amber", fs: 12 });
  arrow(s, 6.5, 3.37, 6.9, 3.37);
  box(s, 6.9, 3.0, 1.7, 0.75, "Evidence\nsentences", { c: "amber", fs: 12 });
  box(s, 4.8, 4.05, 3.8, 0.75, "Confidence signal: low confidence → send to a person", { c: "rose", fs: 12, bold: true });
  arrow(s, 8.8, 2.32, 9.3, 2.32); arrow(s, 8.8, 3.37, 9.3, 2.8); arrow(s, 8.8, 4.42, 9.3, 3.1);
  box(s, 9.3, 1.95, 1.65, 1.4, "Coder review\naccept, edit\nor reject", { c: "green", bold: true, fs: 13 });
  arrow(s, 10.95, 2.65, 11.35, 2.65);
  box(s, 11.35, 1.95, 1.48, 1.4, "Claim or\nrisk-adjustment\nsubmission", { c: "gray", fs: 12 });
  arrow(s, 10.12, 3.35, 10.12, 5.55, { color: P.green[1], dash: "dash" });
  arrow(s, 10.12, 5.55, 6.7, 5.55, { color: P.green[1], dash: "dash" });
  arrow(s, 6.7, 5.55, 6.7, 5.05, { color: P.green[1], dash: "dash" });
  txt(s, 7.0, 5.6, 3.1, 0.3, "corrections become training data", { fs: 11, color: P.green[1] });
  region(s, 0.5, 5.3, 3.8, 1.55, "Tasks already wired in the code", "blue");
  bullets(s, 0.7, 5.72, 3.5, 1.1, ["ICD-10 code suggestion", "Specialty routing and summary"], { fs: 13, gap: 3 });
  txt(s, 4.6, 6.15, 8.2, 0.7, "The model never files a code by itself. Every suggestion carries its evidence so a coder or auditor can check it in seconds.", { fs: 14 });
  s.addNotes("This is the intended workflow, not a deployed product. The encoder, the ICD-10 and specialty heads, the summariser and a retrieval baseline exist in the repository and were evaluated on public data. The confidence signal is the dopamine-style gate; routing low-confidence notes to people is the safety design.");
}

// ---------------------------------------------------------------- 12 current clinical results
{
  const s = content("Today the FlyMind coding head trails a simple baseline, so the product must be hybrid");
  txt(s, 0.5, 1.45, 7.3, 0.4, "Public clinical benchmarks, one run each, held-out data (higher is better)", { fs: 13, bold: true });
  const labs = ["ICD-10 micro-F1\n(CodiEsp)", "ICD-10 P@5\n(CodiEsp)", "Specialty accuracy\n(MTSamples)", "Sentiment accuracy\n(SST-2)"];
  s.addChart(pres.charts.BAR, [
    { name: "TF-IDF baseline", labels: labs, values: [0.357, 0.386, 0.848, 0.812] },
    { name: "Transformer 5L", labels: labs, values: [0.285, 0.322, 0.835, 0.705] },
    { name: "FlyFormer", labels: labs, values: [0.193, 0.186, 0.798, 0.646] },
  ], { x: 0.5, y: 1.85, w: 7.3, h: 4.3, barDir: "col", barGrouping: "clustered", chartColors: ["9CA3AF", "6D28D9", "0F766E"], showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt",
    showValue: true, dataLabelFormatCode: "0.00", dataLabelFontSize: 10, dataLabelFontFace: "+mn-lt", dataLabelColor: INK, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", catAxisLabelColor: INK,
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFontSize: 10, valAxisLabelFontFace: "+mn-lt", valAxisLabelColor: MUTED, valGridLine: { color: "E5E7EB", size: 0.5 }, catGridLine: { style: "none" } });
  txt(s, 0.5, 6.2, 7.3, 0.6, "Single runs: small gaps are not reliable.", { fs: 11, color: MUTED });
  txt(s, 8.2, 1.45, 4.6, 0.4, "What this means", { fs: 18, bold: true });
  bullets(s, 8.2, 1.95, 4.6, 2.2, [
    "On code assignment, word matching (TF-IDF) still wins: 0.36 against 0.19",
    "On routing by specialty the gap is small: 0.85 against 0.80",
    "Whether longer pretraining and distillation close the gap has not been tested yet",
  ], { fs: 14, gap: 8 });
  region(s, 8.2, 4.3, 4.63, 2.5, "Design consequence", "teal");
  box(s, 8.4, 4.8, 1.95, 0.75, "Retrieval\nfinds candidates", { c: "amber", fs: 12, bold: true });
  arrow(s, 10.35, 5.17, 10.7, 5.17);
  box(s, 10.7, 4.8, 1.95, 0.75, "SLM\nre-ranks, explains", { c: "teal", fs: 12, bold: true });
  txt(s, 8.4, 5.75, 4.25, 1.0, "Use each part for what it does well, and measure the pair against retrieval alone before any claim.", { fs: 13 });
  s.addNotes("These are the clinical numbers published in the project's results file. They are single runs on public datasets, at an early pretraining budget. The message for a coding organisation is not that the model already beats existing tools; it is that a compact private model can be one component of a hybrid pipeline, and that the next experiments must show the hybrid beats retrieval alone.");
}

// ---------------------------------------------------------------- 13 deployment
{
  const s = content("The same model family is built for a server, a laptop or a phone, so data never leaves the device");
  const tg = [
    ["On-premise server", "49M-parameter FlyFormer-S", "Batch coding of charts overnight; the full pipeline with retrieval", "blue"],
    ["Coder's laptop", "6M to 49M parameters, CPU only", "Suggestions while the coder reads the chart", "violet"],
    ["Phone", "1.3M to 8M parameters", "Offline note triage and summaries at the point of care", "teal"],
  ];
  tg.forEach(([t, sz, use, c], i) => {
    const x = 0.5 + i * 4.22;
    box(s, x, 1.5, 3.9, 0.6, t, { c, bold: true, fs: 16 });
    box(s, x, 2.25, 3.9, 0.6, sz, { c, fs: 13, fill: WHITE });
    txt(s, x + 0.05, 3.0, 3.8, 0.9, use, { fs: 14 });
  });
  region(s, 0.5, 4.1, 7.6, 2.6, "What has been verified so far", "green");
  stat(s, 0.7, 4.6, 2.3, "17 / 17", "Swift tests match PyTorch (gradients, training steps)", "green");
  stat(s, 3.15, 4.6, 2.3, "0.21 ms", "per byte, 1.3M model, one server CPU core", "green");
  stat(s, 5.6, 4.6, 2.3, "5.9 MiB", "Android export of a 2M-parameter brain", "green");
  txt(s, 0.7, 5.85, 7.2, 0.9, "Two runtimes exist: plain Swift for iPhone and ExecuTorch for Android. Both were checked against PyTorch on a workstation.", { fs: 13 });
  region(s, 8.4, 4.1, 4.43, 2.6, "Not yet measured", "amber");
  bullets(s, 8.6, 4.55, 4.05, 2.2, [
    "Speed, heat and battery on a real phone",
    "Clinical accuracy of the phone-size models",
    "Memory limits for the larger sizes",
  ], { fs: 13, gap: 6 });
  s.addNotes("The verified figures come from tests run on Linux: the Swift implementation reproduces PyTorch losses and gradients for all three model families, and the Android export passed its gradient check. Nothing here is a phone measurement yet; the amber panel lists what a device pilot must establish.");
}

// ---------------------------------------------------------------- 14 business case
{
  const s = content("For coding organisations such as RAAPID Inc, the value is cost, privacy and coder capacity");
  const lev = [
    ["Coder capacity", "A drafted code list with evidence shortens each chart review", "teal"],
    ["Compute cost", "A model this small runs on hardware you already own, with no per-chart API fee", "blue"],
    ["Privacy and contracts", "Notes never leave the client's environment, which simplifies PHI agreements", "violet"],
    ["Audit readiness", "Every suggestion points at the sentence that supports it", "amber"],
  ];
  lev.forEach(([t, d, c], i) => {
    const y = 1.5 + i * 1.0;
    box(s, 0.5, y, 2.3, 0.82, t, { c, bold: true, fs: 14 });
    txt(s, 2.95, y, 4.2, 0.82, d, { fs: 13, valign: "middle" });
  });
  region(s, 7.5, 1.45, 5.33, 3.9, "Illustrative capacity model (assumptions, not measurements)", "amber");
  box(s, 7.7, 1.95, 1.5, 0.95, "12 min\nper chart today", { c: "gray", fs: 12 });
  txt(s, 9.2, 2.2, 0.35, 0.4, "−", { fs: 22, bold: true, align: "center" });
  box(s, 9.55, 1.95, 1.5, 0.95, "2 min saved\nby a draft", { c: "teal", fs: 12 });
  txt(s, 11.05, 2.2, 0.35, 0.4, "=", { fs: 22, bold: true, align: "center" });
  box(s, 11.4, 1.95, 1.25, 0.95, "10 min\nper chart", { c: "green", fs: 12, bold: true });
  box(s, 7.7, 3.15, 2.4, 0.95, "40 charts per coder-day", { c: "gray", fs: 12 });
  arrow(s, 10.1, 3.62, 10.5, 3.62);
  box(s, 10.5, 3.15, 2.15, 0.95, "48 charts per coder-day\n(+20%)", { c: "green", fs: 12, bold: true });
  txt(s, 7.7, 4.3, 4.95, 1.1, "Every figure in this panel is a placeholder. A pilot replaces them with the organisation's own minutes per chart and acceptance rate.", { fs: 12, italic: true, color: P.amber[1] });
  region(s, 0.5, 5.7, 12.33, 1.15, "What has to be true for this to pay", "rose");
  txt(s, 0.7, 6.1, 11.95, 0.7, "The hybrid pipeline must beat the tools already in use on the organisation's own charts, and coders must accept most drafts. Neither is shown yet.", { fs: 14 });
  s.addNotes("RAAPID Inc is named only as an example of the kind of organisation this is aimed at; nothing here describes their systems or results. The four levers are general properties of a small on-premise model. The capacity arithmetic is illustrative: twelve minutes, two minutes saved and forty charts are assumed inputs chosen to show the calculation, and the red panel states the conditions under which any such gain would be real.");
}

// ---------------------------------------------------------------- 15 close
{
  const s = pres.addSlide({ masterName: "DarkTop" });
  s.addText("Where FlyMind stands and what comes next", { placeholder: "title" });
  const col = [
    ["Shown", ["A compact architecture within 1% of a same-size transformer (3 seeds)", "Distillation gains on every domain, including medical text", "Code that runs the model on iPhone and Android runtimes"], "5FD0C2"],
    ["Not shown yet", ["Any accuracy benefit from the real fly wiring", "Coding accuracy above a TF-IDF baseline", "Speed and battery on a real phone"], "F59E0B"],
    ["Next steps", ["Longer pretraining with a teacher, then re-test the coding head", "Hybrid retrieval + SLM, measured against retrieval alone", "A device pilot and a small coder-in-the-loop study on public notes"], "C4B5FD"],
  ];
  col.forEach(([t, items, c], i) => {
    const x = 0.8 + i * 4.05;
    s.addShape(pres.ShapeType.roundRect, { x, y: 1.9, w: 3.75, h: 3.6, rectRadius: 0.08, fill: { color: "123C3A" }, line: { color: c, width: 1.25 }, objectName: nm("card") });
    s.addText(t, { x: x + 0.25, y: 2.05, w: 3.25, h: 0.5, fontSize: 20, bold: true, color: c, margin: 0, isTextBox: true });
    s.addText(items.map((q, j) => ({ text: q, options: { bullet: true, breakLine: j < items.length - 1 } })), { x: x + 0.25, y: 2.7, w: 3.25, h: 2.7, fontSize: 14, color: WHITE, valign: "top", margin: 0, paraSpaceAfter: 10, isTextBox: true });
  });
  s.addText("Research use only. Not a medical device. All results are on public data.", { x: 0.8, y: 5.9, w: 11.7, h: 0.4, fontSize: 12, color: "8FBFB8", margin: 0, isTextBox: true });
  s.addNotes("Closing slide. Three columns: what the evidence supports, what it does not support yet, and the experiments that would close the gap. The ask to a partner organisation is a pilot on public or properly governed data, with the baseline comparison built in from the start.");
}

pres.writeFile({ fileName: out }).then((f) => console.log("wrote", f));
