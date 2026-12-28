// FlyMind SLM deck, image-led version. node build2.js out.pptx
const path = require("path");
const pptxgen = require(path.join(__dirname, "..", "deck", "node_modules", "pptxgenjs"));
const SZ = require("./a/sizes.json");
const A = (n) => path.join(__dirname, "a", n);

const BG = "040912", WHITE = "FFFFFF", TEXT = "D2DBEA", MUTED = "8493AB", DIMTXT = "5E6B82";
const CARD = "0C1524", LINE = "1F2D47";
const CYAN = "2FD3FF", MAG = "FF4FA8", AMBER = "FFB62E", VIOLET = "AE7DFF", GREEN = "5DF29A", ROSE = "FF6B7F", GREY = "7C8AA5";
const HEAD = "Cambria", BODY = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.title = "FlyMind: a small language model wired like a fly's brain";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

function master(name, o) {
  const objs = [];
  objs.push({ text: { text: "FlyMind · research prototype, not a medical device", options: { x: o.fx, y: 7.02, w: 6, h: 0.3, fontFace: BODY, fontSize: 10, color: DIMTXT, margin: 0 } } });
  const m = { title: name, background: o.bg ? { path: A(o.bg) } : { color: BG }, objects: objs,
    slideNumber: { x: 12.33, y: 7.02, w: 0.5, h: 0.3, fontFace: BODY, fontSize: 10, color: DIMTXT, align: "right" } };
  objs.push({ placeholder: { options: { name: "title", type: "title", x: o.tx, y: 0.74, w: o.tw, h: 1.0, fontFace: HEAD, fontSize: 30, bold: true, color: WHITE, valign: "top", align: "left", margin: 0 }, text: "" } });
  pres.defineSlideMaster(m);
}
master("D", { tx: 0.6, tw: 12.1, fx: 0.6 });
master("DIM", { tx: 0.6, tw: 12.1, fx: 0.6, bg: "dim.jpg" });
master("DL", { tx: 0.6, tw: 7.0, fx: 0.6 });
master("DR", { tx: 5.95, tw: 6.8, fx: 5.95 });
pres.defineSlideMaster({ title: "HERO", background: { path: A("hero.jpg") }, objects: [] });

const T = (s, text, x, y, w, h, o = {}) => s.addText(text, Object.assign({ x, y, w, h, fontFace: BODY, fontSize: 14, color: TEXT, margin: 0, valign: "top", isTextBox: true }, o));
const kicker = (s, text, x = 0.6, color = CYAN) => T(s, text.toUpperCase(), x, 0.42, 9, 0.28, { fontSize: 11.5, bold: true, color, charSpacing: 3 });
const card = (s, x, y, w, h, o = {}) => s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: o.r || 0.1, fill: { color: o.fill || CARD, transparency: o.tr || 0 }, line: { color: o.line || LINE, width: o.lw || 1 } });
const fit = (n, mw, mh) => { const [W, H] = SZ[n]; let w = mw, h = mw * H / W; if (h > mh) { h = mh; w = mh * W / H; } return { w, h }; };
const pic = (s, n, x, y, mw, mh, alt) => { const f = fit(n, mw, mh); s.addImage({ path: A(n), x, y, w: f.w, h: f.h, altText: alt || n }); return f; };
const arrow = (s, x1, y1, x2, y2, color = MUTED) => s.addShape(pres.ShapeType.line, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), line: { color, width: 1.5, endArrowType: "triangle" }, flipH: x2 < x1, flipV: y2 < y1 });
const credit = (s, x, y, w, text) => T(s, text || "Image rendered from traced neuron skeletons of the Janelia FlyEM male CNS connectome, v1.0", x, y, w, 0.25, { fontSize: 9.5, color: DIMTXT, italic: true });
const dot = (s, x, y, color, d = 0.16) => s.addShape(pres.ShapeType.ellipse, { x, y, w: d, h: d, fill: { color }, line: { color, width: 0 } });
function block(s, x, y, w, h, label, text, color) {
  T(s, label.toUpperCase(), x, y, w, 0.26, { fontSize: 11, bold: true, color, charSpacing: 2 });
  T(s, text, x, y + 0.32, w, h - 0.32, { fontSize: 14 });
}
function scoreBars(s, x, y, w, title, items) {
  T(s, title, x, y, w, 0.26, { fontSize: 11, bold: true, color: MUTED, charSpacing: 1 });
  items.forEach((it, i) => {
    const yy = y + 0.38 + i * 0.34, bx = x + 1.3, bw = w - 1.95;
    T(s, it[0], x, yy, 1.25, 0.26, { fontSize: 12, color: it[2] === CYAN ? WHITE : TEXT, bold: it[2] === CYAN });
    s.addShape(pres.ShapeType.roundRect, { x: bx, y: yy + 0.04, w: bw, h: 0.18, rectRadius: 0.05, fill: { color: "152238" }, line: { color: "152238", width: 0 } });
    s.addShape(pres.ShapeType.roundRect, { x: bx, y: yy + 0.04, w: Math.max(0.1, bw * it[1]), h: 0.18, rectRadius: 0.05, fill: { color: it[2] }, line: { color: it[2], width: 0 } });
    T(s, (it[1] + 1e-9).toFixed(2), bx + bw + 0.1, yy, 0.55, 0.26, { fontSize: 12, bold: true, color: it[2] === CYAN ? CYAN : TEXT });
  });
}

// ---------------------------------------------------------------- 1 title
{
  const s = pres.addSlide({ masterName: "HERO" });
  T(s, "FLY CONNECTOME · SMALL LANGUAGE MODEL · CLINICAL TEXT", 0.7, 1.75, 8, 0.3, { fontSize: 12, bold: true, color: CYAN, charSpacing: 3 });
  T(s, "FlyMind", 0.7, 2.15, 7, 1.25, { fontFace: HEAD, fontSize: 80, bold: true, color: WHITE });
  T(s, "A small language model wired like a fly's brain", 0.7, 3.5, 6.2, 1.0, { fontFace: HEAD, fontSize: 28, color: "E8EEF8" });
  T(s, "Biological attention, the FlyFormer architecture, and what a compact, private model can do for medical coding organisations such as RAAPID Inc", 0.7, 4.75, 5.4, 1.0, { fontSize: 15, color: TEXT });
  T(s, "Research prototype · public data only · results reported with seeds and controls", 0.7, 6.55, 6, 0.3, { fontSize: 11, color: MUTED });
  credit(s, 7.3, 6.98, 5.6, "Every line is a traced neuron. Rendered from the Janelia FlyEM male CNS connectome, v1.0");
  s.addNotes("Opening. The picture is not an illustration: it is drawn from about 12,000 real neuron tracings of the male fruit fly brain, coloured by region (cyan: optic lobes, magenta: central brain). FlyMind uses this wiring as the shape of a small language model. The deck covers what a small language model is, how the fly's circuits become attention mechanisms, the FlyFormer architecture, a live demo of four clinical tasks, and what this could mean for a medical coding organisation.");
}

// ---------------------------------------------------------------- 2 why small
{
  const s = pres.addSlide({ masterName: "D" });
  kicker(s, "The case for small");
  s.addText("A small language model keeps the patient note where it was written", { placeholder: "title" });
  T(s, "Clinical notes are among the most sensitive documents an organisation holds. Sending them to a large cloud model means the note leaves the building, every chart carries a usage fee, and work stops when the connection does.", 0.6, 1.95, 5.3, 1.5, { fontSize: 15 });
  T(s, "A small language model (SLM) has millions of parameters instead of hundreds of billions. It is trained for a narrow job, so it fits on one server, a coder's laptop or a phone, right next to the data.", 0.6, 3.55, 5.3, 1.4, { fontSize: 15 });
  [["1.3M – 100M", "parameters in the FlyMind models built so far", CYAN], ["CPU only", "the demo in this deck ran without a GPU", AMBER]].forEach(([big, small, c], i) => {
    const x = 0.6 + i * 2.75;
    card(s, x, 5.2, 2.55, 1.5);
    T(s, big, x + 0.2, 5.35, 2.2, 0.55, { fontFace: HEAD, fontSize: 26, bold: true, color: c });
    T(s, small, x + 0.2, 5.95, 2.2, 0.65, { fontSize: 12, color: TEXT });
  });
  const hd = (t, c) => ({ text: t, options: { bold: true, color: c, fontSize: 14, fill: { color: "101B2E" } } });
  const c0 = (t) => ({ text: t, options: { color: MUTED, fontSize: 12.5, bold: true } });
  const c1 = (t) => ({ text: t, options: { color: TEXT, fontSize: 13 } });
  const c2 = (t) => ({ text: t, options: { color: WHITE, fontSize: 13, bold: true } });
  const rows = [
    [hd("", MUTED), hd("Large cloud model", ROSE), hd("Small model (SLM)", GREEN)],
    [c0("Where the note goes"), c1("To a vendor, over the internet"), c2("Nowhere: it stays on your hardware")],
    [c0("Cost"), c1("A fee for every chart"), c2("Fixed hardware you already own")],
    [c0("Size"), c1("Hundreds of billions of parameters"), c2("Millions of parameters")],
    [c0("Without a connection"), c1("Stops"), c2("Keeps working")],
    [c0("Scope"), c1("Everything, generally"), c2("One job, tuned on your kind of text")],
  ];
  s.addTable(rows, { x: 6.5, y: 1.95, w: 6.23, colW: [1.75, 2.1, 2.38], rowH: [0.6, 0.74, 0.74, 0.74, 0.74, 0.74], fontFace: BODY, valign: "middle", fill: { color: CARD }, border: { type: "solid", color: LINE, pt: 1 } });
  s.addNotes("Why small models matter for clinical text. The table compares a large cloud model with a small model that runs locally. The two numbers on the left are from this project: the models range from 1.3 million parameters (phone size) to about 100 million (the demo), and the demo screenshots later in the deck were produced on a CPU with the GPU hidden.");
}

// ---------------------------------------------------------------- 3 connectome
{
  const s = pres.addSlide({ masterName: "DL" });
  s.addImage({ path: A("cns.jpg"), x: 8.12, y: 0, w: 5.21, h: 7.5, altText: "Rendering of the whole male fruit fly central nervous system from traced neurons: brain at the top, ventral nerve cord below" });
  kicker(s, "The blueprint");
  s.addText("The starting point is a complete wiring map of a fly's nervous system", { placeholder: "title" });
  T(s, "Researchers at Janelia traced every neuron in the central nervous system of a male fruit fly and published which neuron connects to which. This is a connectome. FlyMind uses it as a blueprint: the brain (top) takes in the senses and decides; the ventral nerve cord (bottom) drives the body.", 0.6, 2.0, 7.0, 1.55, { fontSize: 15 });
  [["166,700", "neurons", CYAN], ["6.24M", "connections of 5 or more synapses", MAG], ["11,779", "cell types", AMBER], ["1,314", "descending neurons carry the brain's output", GREEN]].forEach(([big, small, c], i) => {
    const x = 0.6 + (i % 2) * 3.55, y = 3.75 + Math.floor(i / 2) * 1.32;
    card(s, x, y, 3.35, 1.14);
    T(s, big, x + 0.2, y + 0.14, 1.6, 0.85, { fontFace: HEAD, fontSize: 27, bold: true, color: c, valign: "middle" });
    T(s, small, x + 1.75, y + 0.14, 1.45, 0.85, { fontSize: 12, valign: "middle" });
  });
  [["Optic lobes (vision)", "27CCFF"], ["Central brain", "FF47A8"], ["Nerve cord", "FFAD2E"], ["Sensory", "59FF8C"]].forEach(([t, c], i) => {
    dot(s, 0.6 + i * 1.8, 6.55, c); T(s, t, 0.84 + i * 1.8, 6.5, 1.55, 0.26, { fontSize: 11, color: MUTED });
  });
  s.addNotes("The image on the right is drawn from 9,000 of the 166,700 traced neurons, coloured by region. The four numbers come from the dataset as loaded by the FlyMind code: 166,700 neurons, 6,242,085 connections with at least 5 synapses, 11,779 cell types and 1,314 descending neurons, which are the brain's output wires to the body.");
}

// ---------------------------------------------------------------- 4 real neurons
{
  const s = pres.addSlide({ masterName: "DR" });
  s.addImage({ path: A("singles.jpg"), x: 0, y: 0, w: 5.21, h: 7.5, altText: "Seven individual traced neurons highlighted in colour against the faint outline of the fly nervous system" });
  kicker(s, "Real neurons", 5.95);
  s.addText("Every line in these pictures is one real neuron", { placeholder: "title" });
  T(s, "A neuron has branches that receive signals and branches that send them. Where two neurons touch they form synapses, and the number of synapses says how strong the link is. Seven neurons are picked out here from the 166,700.", 5.95, 1.95, 6.8, 1.2, { fontSize: 15 });
  const L = [["FFF2CC", "DNp01, the giant fibre", "runs from brain to nerve cord and triggers escape"], ["FF7340", "MBON35", "reads out the mushroom body, the fly's memory centre"],
    ["FF408C", "PPL201", "a dopamine neuron: signals what matters now"], ["5999FF", "LT1a", "carries visual signals from the optic lobe inward"],
    ["B380FF", "ExR3", "a ring neuron of the central complex, the fly's compass"], ["26F2D9", "Olfactory projection neuron", "carries smell from the antennal lobe"],
    ["73FF8C", "Ascending neuron", "reports from the nerve cord back to the brain"]];
  L.forEach(([c, name, what], i) => {
    const y = 3.3 + i * 0.44;
    dot(s, 5.95, y + 0.06, c, 0.18);
    s.addText([{ text: name, options: { bold: true, color: WHITE } }, { text: "  " + what, options: { color: TEXT } }], { x: 6.28, y, w: 6.45, h: 0.32, fontFace: BODY, fontSize: 13, margin: 0, valign: "middle", isTextBox: true });
  });
  card(s, 5.95, 6.42, 6.8, 0.48, { fill: "0E1B30" });
  T(s, "FlyMind keeps two facts about each neuron: its type, and whom it connects to.", 6.12, 6.42, 6.5, 0.48, { fontSize: 13, color: WHITE, valign: "middle" });
  s.addNotes("These are seven real neurons from the dataset, drawn from their published tracings, with the rest of the nervous system shown faintly behind. The names are the dataset's own cell-type names. The point for the audience: the connectome is a parts list plus a wiring diagram, and FlyMind uses the type of each neuron and its connections, not its shape.");
}

// ---------------------------------------------------------------- 5 pipeline
{
  const s = pres.addSlide({ masterName: "DIM" });
  kicker(s, "From brain to model");
  s.addText("How FlyMind turns a connectome into a small language model", { placeholder: "title" });
  const steps = [["Map", "Start from the published wiring diagram: 166,700 neurons and who connects to whom.", CYAN],
    ["Group", "Neurons of similar type are merged into populations (64 in the demo model). The connections between populations are kept.", MAG],
    ["Wire", "Each population becomes a unit of the model. Signals may pass only where the fly has real connections.", VIOLET],
    ["Pretrain", "The model learns language by predicting the next piece of public text. A larger teacher model can coach it.", AMBER],
    ["Specialise", "Small task heads are added for sentiment, specialty, summary and ICD-10 codes, trained on public clinical data.", GREEN]];
  steps.forEach(([t, body, c], i) => {
    const x = 0.6 + i * 2.47, w = 2.25;
    card(s, x, 1.95, w, 3.45, { tr: 8 });
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.2, y: 2.15, w: 0.62, h: 0.62, fill: { color: BG }, line: { color: c, width: 2 } });
    T(s, String(i + 1), x + 0.2, 2.15, 0.62, 0.62, { fontFace: HEAD, fontSize: 20, bold: true, color: c, align: "center", valign: "middle" });
    T(s, t, x + 0.2, 2.95, w - 0.4, 0.4, { fontFace: HEAD, fontSize: 20, bold: true, color: WHITE });
    T(s, body, x + 0.2, 3.45, w - 0.4, 1.85, { fontSize: 12.5 });
    if (i < 4) arrow(s, x + w + 0.02, 3.65, x + 2.45, 3.65, MUTED);
  });
  T(s, "FROM BIOLOGY", 0.6, 5.55, 7.2, 0.26, { fontSize: 11, bold: true, color: MAG, charSpacing: 2 });
  T(s, "FROM TRAINING", 8.01, 5.55, 4.7, 0.26, { fontSize: 11, bold: true, color: AMBER, charSpacing: 2 });
  T(s, "The fly supplies the shape of the network; training on text supplies the knowledge. The fly's brain does not know any language. FlyMind asks whether a network shaped by evolution is a good, compact shape for a language model.", 0.6, 5.9, 12.1, 0.9, { fontSize: 14.5, color: WHITE });
  s.addNotes("Five steps. Steps 1 to 3 come from biology: the wiring map, the grouping of neurons into populations, and the rule that signals pass only along real connections. Steps 4 and 5 are ordinary machine learning: pretraining on public text (FineWeb, PubMed Central, Dolma, Sangraha) and small task heads trained on public clinical sets (CodiEsp, MTSamples, SST-2). No restricted clinical data is used.");
}

// ---------------------------------------------------------------- 6 biological attention
{
  const s = pres.addSlide({ masterName: "D" });
  kicker(s, "Biological attention");
  s.addText("Four fly circuits become four attention mechanisms", { placeholder: "title" });
  T(s, "Each mechanism is copied from a circuit that exists in the fly. The pictures show the real neurons of that circuit, in colour, inside the brain.", 0.6, 1.42, 12.1, 0.35, { fontSize: 14, color: MUTED });
  const C = [["wire.jpg", "Olfactory wiring", "Synaptic attention", "Teal neurons carry smell signals onto the amber memory cells. In the model, a population may attend only to populations it is wired to. Synapse counts set the starting strength.", "26F2D9"],
    ["dan.jpg", "Dopamine neurons", "Modulatory gain", "Dopamine tells the fly what matters now. In the model, dopamine-like populations turn each attention head up or down at every step.", "FF408C"],
    ["cx.jpg", "Central complex", "Path-integrated position", "The fly's compass adds up its own turns to know its heading. The model adds up a learned speed signal to know where it is in the text.", "B380FF"],
    ["mb.jpg", "Mushroom body", "Sparse associative memory", "Only a few memory cells fire for any smell, which keeps memories apart. The model stores pairs under a few top-scoring keys and recalls them later.", "FFB326"]];
  C.forEach(([im, bio, mech, body, c], i) => {
    const x = 0.6 + i * 3.07, w = 2.9;
    card(s, x, 1.95, w, 4.9, { fill: "070E1B" });
    s.addImage({ path: A(im), x: x + 0.04, y: 1.99, w: w - 0.08, h: (w - 0.08) * 743 / 1200, altText: `Traced neurons of the fly's ${bio.toLowerCase()} shown in colour inside the brain` });
    T(s, ("In the fly: " + bio).toUpperCase(), x + 0.18, 3.88, w - 0.36, 0.26, { fontSize: 10, bold: true, color: c, charSpacing: 1.5 });
    T(s, mech, x + 0.18, 4.16, w - 0.36, 0.66, { fontFace: HEAD, fontSize: 16, bold: true, color: WHITE });
    T(s, body, x + 0.18, 4.9, w - 0.36, 1.85, { fontSize: 12.5 });
  });
  credit(s, 6.2, 7.02, 5.9);
  s.addNotes("The biological attention slide. Left to right: (1) synaptic attention: attention between populations is masked by the real wiring, starts from the synapse counts, and keeps a fixed excitatory or inhibitory sign; (2) modulatory gain: dopamine-like populations scale each attention head; (3) path-integrated position: instead of fixed position numbers, the model integrates a learned speed signal, the way the central complex tracks heading; (4) sparse associative memory: a mushroom-body style memory with a few active keys per input and Hebbian recall. On top of these there is ordinary causal attention over time inside each population, so the model reads text left to right like any language model.");
}

// ---------------------------------------------------------------- 7 architecture
{
  const s = pres.addSlide({ masterName: "DIM" });
  kicker(s, "FlyFormer architecture");
  s.addText("FlyFormer: text flows through the fly's wiring, hop by hop", { placeholder: "title" });
  const nb = (x, y, w, h, t, sub, c, fill) => {
    card(s, x, y, w, h, { fill: fill || CARD, line: c, lw: 1.5 });
    s.addText([{ text: t, options: { bold: true, color: WHITE, fontSize: 13.5, breakLine: true } }, { text: sub, options: { color: TEXT, fontSize: 11 } }], { x: x + 0.08, y, w: w - 0.16, h, fontFace: BODY, align: "center", valign: "middle", margin: 0, isTextBox: true });
  };
  const yc = 3.42;
  nb(0.6, yc - 0.5, 1.4, 1.0, "Text in", "bytes or tokens", GREY);
  nb(2.3, yc - 0.5, 1.6, 1.0, "Sensory", "10 input populations", GREEN);
  s.addShape(pres.ShapeType.roundRect, { x: 4.2, y: 1.95, w: 4.9, h: 2.95, rectRadius: 0.12, fill: { color: "081120", transparency: 15 }, line: { color: CYAN, width: 1.5, dashType: "dash" } });
  T(s, "FLYFORMER BLOCK  ×  9 HOPS", 4.4, 2.05, 4.5, 0.26, { fontSize: 10.5, bold: true, color: CYAN, charSpacing: 2 });
  nb(4.4, 2.42, 2.2, 1.05, "1  Membrane filter", "smooths each population's state over time", AMBER);
  nb(6.7, 2.42, 2.2, 1.05, "2  Temporal attention", "each population looks back over earlier text", VIOLET);
  nb(4.4, 3.65, 2.2, 1.05, "4  Population MLP", "each population computes on what it gathered", GREY);
  nb(6.7, 3.65, 2.2, 1.05, "3  Synaptic attention", "populations talk along the real wiring", MAG);
  arrow(s, 6.6, 2.95, 6.7, 2.95, WHITE); arrow(s, 7.8, 3.47, 7.8, 3.65, WHITE); arrow(s, 6.7, 4.18, 6.6, 4.18, WHITE);
  nb(9.4, yc - 0.5, 1.6, 1.0, "Descending", "8 output populations", GREEN);
  nb(11.3, yc - 0.5, 1.43, 1.0, "Answer", "next token or task head", GREY);
  arrow(s, 2.0, yc, 2.3, yc, WHITE); arrow(s, 3.9, yc, 4.2, yc, WHITE); arrow(s, 9.1, yc, 9.4, yc, WHITE); arrow(s, 11.0, yc, 11.3, yc, WHITE);
  const cols = [["Only real connections", "In step 3 a population can listen only to populations that send it synapses in the fly. Everything else is masked out.", MAG],
    ["Signals travel in hops", "Text enters through the sensory populations. After 9 hops across 64 populations, the descending populations give the answer.", CYAN],
    ["FlyFormer-S, the fast variant", "Keeps the same circuits in a transformer-width stream. It is about 4 times faster per byte and is the one planned for deployment.", AMBER]];
  cols.forEach(([t, body, c], i) => {
    const x = 0.6 + i * 4.12;
    T(s, t, x, 5.2, 3.85, 0.36, { fontFace: HEAD, fontSize: 16, bold: true, color: c });
    T(s, body, x, 5.6, 3.85, 1.2, { fontSize: 13 });
  });
  s.addNotes("The architecture. The numbers 10, 8, 64 and 9 are those of the demo model: 64 neuron populations, of which 10 sensory populations receive the text and 8 descending populations are read out, with 9 blocks (hops). Inside a block: a membrane filter (a leaky memory per population), temporal attention inside each population with rotary positions, synaptic attention across the population graph (masked by wiring, biased by synapse counts, signed, with learned strength and dopamine gain), then a population MLP. FlyFormer-S keeps the wiring mask, the central-complex position signal and the dopamine gain but uses a standard transformer-width stream: 0.21 ms per byte against 0.95 ms on one server CPU core at about 1.3M parameters.");
}

// ---------------------------------------------------------------- 8 family and evidence
{
  const s = pres.addSlide({ masterName: "D" });
  kicker(s, "Model family and evidence");
  s.addText("Three model families, and an honest look at how they score", { placeholder: "title" });
  const F = [["Full-resolution brains", "Every neuron and connection is a unit of the model; six whole brains act as experts.", "91.5M", "parameters", ROSE],
    ["FlyFormer", "Each neuron population is a small vector; attention runs along the population wiring.", "1.2M – 100M", "parameters", VIOLET],
    ["FlyFormer-S", "A transformer-width stream sliced by population. The fastest and strongest so far.", "1.3M – 49M", "parameters", CYAN]];
  F.forEach(([n, d, big, small, c], i) => {
    const y = 1.95 + i * 1.62;
    card(s, 0.6, y, 5.6, 1.44);
    T(s, n, 0.8, y + 0.14, 3.2, 0.36, { fontFace: HEAD, fontSize: 17, bold: true, color: c });
    T(s, d, 0.8, y + 0.54, 3.25, 0.85, { fontSize: 12 });
    T(s, big, 4.1, y + 0.3, 2.0, 0.5, { fontFace: HEAD, fontSize: 21, bold: true, color: WHITE, align: "right" });
    T(s, small, 4.1, y + 0.82, 2.0, 0.3, { fontSize: 11, color: MUTED, align: "right" });
  });
  T(s, "Phone-size models, 3 seeds each · bits per byte (lower is better)", 6.6, 1.95, 6.1, 0.3, { fontSize: 12, bold: true, color: WHITE });
  s.addChart(pres.charts.BAR, [{ name: "bits per byte", labels: ["FlyFormer (base)", "2 brains + compass + memory", "FlyFormer-S, real wiring", "FlyFormer-S, shuffled wiring", "Same-size transformer"], values: [2.246, 2.166, 2.017, 2.014, 2.001] }],
    { x: 6.5, y: 2.25, w: 6.25, h: 2.95, barDir: "bar", chartColors: [CYAN], valAxisMinVal: 1.8, valAxisMaxVal: 2.3, valAxisMajorUnit: 0.1, catAxisOrientation: "maxMin",
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelColor: WHITE, dataLabelFontSize: 11, dataLabelFontFace: BODY,
      catAxisLabelColor: TEXT, valAxisLabelColor: MUTED, catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, catAxisLabelFontFace: BODY, valAxisLabelFontFace: BODY,
      valGridLine: { color: LINE, size: 0.75 }, catGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 55 });
  T(s, "Axis starts at 1.8. Trained on 20M bytes of English, scored on held-out text.", 6.6, 5.2, 6.1, 0.25, { fontSize: 10, color: DIMTXT });
  card(s, 6.6, 5.55, 6.13, 1.24, { fill: "1A1407", line: AMBER });
  T(s, "HONEST READING", 6.8, 5.65, 5.7, 0.25, { fontSize: 10.5, bold: true, color: AMBER, charSpacing: 2 });
  T(s, "FlyFormer-S comes within 1% of a transformer of the same size. Real and shuffled wiring score the same, so the fly's wiring is not yet shown to add accuracy.", 6.8, 5.92, 5.75, 0.82, { fontSize: 12.5, color: WHITE });
  s.addNotes("Three families: full-resolution brains (every one of the 166,700 neurons and 6.24M connections is a unit; six brains give 91.5M parameters; research scale), FlyFormer (population vectors; from 1.2M at phone size to about 100M in the demo), and FlyFormer-S (1.3M to 49M). The chart is from the pre-registered stage 2 test: means over 3 seeds, phone-size models, 20 million bytes of English. FlyFormer base 2.246, two brains with central-complex and mushroom-body modules 2.166, FlyFormer-S with the real wiring 2.017, with shuffled wiring 2.014, and a size-matched transformer 2.001. The seed spread is about 0.7%, so real and shuffled wiring are indistinguishable. The architecture is competitive; the claim that the fly's wiring itself helps is not supported yet.");
}

// ---------------------------------------------------------------- 9 demo
{
  const s = pres.addSlide({ masterName: "D" });
  kicker(s, "Live demo");
  s.addText("The demo: a working app that runs the model on clinical text", { placeholder: "title" });
  const f1 = pic(s, "s_home.png", 0.6, 1.9, 6.3, 3.4, "Screenshot of the FlyBrain NLP Playground home screen with its task tabs");
  pic(s, "s_brain.png", 5.95, 3.55, 6.78, 3.4, "Screenshot of the brain view: the model's neuron populations lighting up while it reads a sentence");
  T(s, "A Streamlit application, the FlyBrain NLP Playground, runs the fly-wired model on any text you paste. Each task shows the model's answer, and several show the words it relied on. A same-size transformer can run beside it for comparison.", 7.2, 1.9, 5.5, 1.5, { fontSize: 14 });
  T(s, "The brain view (right) shows the 64 neuron populations lighting up as the model reads a sentence.", 0.6, 1.9 + f1.h + 0.25, 5.1, 0.75, { fontSize: 13.5 });
  T(s, "Demo model: FlyFormer, about 100M parameters, run on a CPU. Screenshots taken from the running app on 28 Dec 2026.", 0.6, 6.4, 5.1, 0.5, { fontSize: 10.5, color: MUTED });
  s.addNotes("The demo is the project's own Streamlit app (deploy/playground). Tabs: Sentiment, Summarize, Clinical specialty, ICD-10 coding, Similar notes, Brain view, Batch (CSV in, CSV out) and About. The screenshots in this deck were captured from the running app on 28 December 2026 with the GPU hidden, so the model ran on CPU cores. The next four slides take one clinical task each. All example texts are public (CodiEsp, MTSamples) or written for the app.");
}

// ---------------------------------------------------------------- 10-13 clinical tasks
function task(n, kick, title, shot, alt, color, what, why, where, barsTitle, bars, notes) {
  const s = pres.addSlide({ masterName: "D" });
  kicker(s, `Clinical task ${n} of 4 · ${kick}`, 0.6, color);
  s.addText(title, { placeholder: "title" });
  block(s, 0.6, 1.8, 4.75, 1.6, "What the model does", what, color);
  block(s, 0.6, 3.5, 4.75, 1.6, "Why it matters", why, color);
  block(s, 0.6, 5.2, 4.75, 1.6, "Where it stands", where, color);
  const f = fit(shot, 6.98, 3.3);
  s.addImage({ path: A(shot), x: 5.75, y: 1.8, w: f.w, h: f.h, altText: alt });
  T(s, "Live output of the demo app", 5.75 + f.w - 3, 1.8 + f.h + 0.08, 3, 0.25, { fontSize: 10, color: DIMTXT, italic: true, align: "right" });
  scoreBars(s, 5.75, Math.max(1.8 + f.h + 0.5, 5.35), 6.98, barsTitle, bars);
  s.addNotes(notes);
}
task(1, "Sentiment analysis", "Sentiment analysis: is this comment happy or unhappy?", "s_sentiment.png", "Screenshot: the app rates a patient comment as negative with 78% confidence and shades the words it used", MAG,
  "Reads a comment and scores its tone. Here a mixed patient comment (kind nurses, long wait) is rated 78% negative, and the words the model leaned on are shaded darker.",
  "Member complaints, call notes and survey comments can be sorted automatically, so the unhappy ones reach a person first and trends show up early.",
  "This head was trained on film reviews (SST-2), not on patient feedback, and it trails a simple word-count baseline. It needs clinical feedback data before real use.",
  "ACCURACY ON SST-2, HELD OUT, 1 RUN EACH", [["TF-IDF", 0.812, GREY], ["Transformer", 0.705, VIOLET], ["FlyFormer", 0.646, CYAN]],
  "Sentiment. The example sentence was written for the app: 'The nurses were kind and explained everything, though the wait in the clinic was far too long.' The model calls it negative at 78%. Held-out accuracy on SST-2, one run each: TF-IDF baseline 0.812, transformer control 0.705, FlyFormer 0.646. So the simple baseline is ahead today. The sentiment head was trained on film reviews, not clinical feedback.");
task(2, "Classification", "Classification: which specialty does this note belong to?", "s_specialty.png", "Screenshot: the app classifies a nuclear cardiac scan report as Radiology", VIOLET,
  "Files a document under one of 10 medical specialties. This report of a nuclear heart scan is correctly filed under Radiology, with almost all of the probability on that one label.",
  "Incoming charts can go straight to the coder who knows that specialty, without a manual sorting queue. The same head also powers the similar-notes search.",
  "This is the task closest to the baselines: 0.80 against 0.85. Ten specialties is a small label set; real routing needs many more.",
  "ACCURACY ON MTSAMPLES, HELD OUT, 1 RUN EACH", [["TF-IDF", 0.848, GREY], ["Transformer", 0.835, VIOLET], ["FlyFormer", 0.797, CYAN]],
  "Classification. The example is a public MTSamples transcription labelled Radiology (a Lexiscan nuclear myocardial perfusion scan). The model puts essentially all its probability on Radiology. Held-out accuracy over 10 specialties, one run each: TF-IDF 0.848, transformer 0.835, FlyFormer 0.797. This is the task where the gap to the baselines is smallest.");
task(3, "Summarisation", "Summarisation: one line that says what the document is", "s_summary.png", "Screenshot: the app writes the one-line summary 'MRI brain for a given contrast' for a cardiac scan report", AMBER,
  "Writes a one-line description of a note, one word at a time. For this heart scan report it wrote “MRI brain for a given contrast”: the right kind of sentence, but the wrong study.",
  "A dependable one-line summary tells a reviewer or auditor what a document is before they open it, and makes long charts quicker to scan.",
  "Not dependable yet, as this example shows. It scores 0.31 against 0.34 for the same-size transformer. No summary from it should be trusted without a check.",
  "ROUGE-L ON MTSAMPLES DESCRIPTIONS, 1 RUN EACH", [["Transformer", 0.344, VIOLET], ["FlyFormer", 0.309, CYAN]],
  "Summarisation. This slide deliberately shows a wrong output. The note is a nuclear myocardial perfusion scan; the model wrote 'MRI brain for a given contrast'. It has learned the style of a radiology one-liner but not the content. ROUGE-L on held-out MTSamples descriptions, one run each: transformer 0.344, FlyFormer 0.309. There is no TF-IDF baseline for this task. Summaries from this model must not be relied on yet.");
task(4, "ICD-10 mapping", "ICD-10 mapping: a ranked shortlist of codes for the coder", "s_icd.png", "Screenshot: the app lists suggested ICD-10 categories with probabilities and marks which are in the gold codes", GREEN,
  "Proposes ICD-10-CM categories for a case report, with a probability for each. For this public case, 2 of the 9 suggestions shown match the gold codes (I10 and R69).",
  "A coder starts from a ranked shortlist instead of a blank screen, and accepts or rejects each code. Every decision stays with the coder.",
  "The weakest task today: 0.19 against 0.36 for simple word matching. The model must be paired with retrieval, not used alone.",
  "MICRO-F1 ON CODIESP, 393 CATEGORIES, 1 RUN EACH", [["TF-IDF", 0.357, GREY], ["Transformer", 0.285, VIOLET], ["FlyFormer", 0.193, CYAN]],
  "ICD-10 mapping. The case is a public CodiEsp case report with 22 gold categories. The table shows the model's top suggestions at the three-character category level; the 'in gold' column marks matches. Of the nine rows visible, two are correct (I10 essential hypertension and R69). Micro-F1 on held-out CodiEsp over 393 categories, one run each: TF-IDF 0.357, transformer 0.285, FlyFormer 0.193; precision at 5 is 0.386, 0.322 and 0.186. Word matching wins clearly today, which is why the proposed product is a hybrid: retrieval finds candidates, the small model re-ranks and explains.");

// ---------------------------------------------------------------- 14 business value
{
  const s = pres.addSlide({ masterName: "DIM" });
  kicker(s, "Business value");
  s.addText("What this could give a coding organisation such as RAAPID Inc", { placeholder: "title" });
  const R = [["Coders start from a draft", "A code shortlist and a one-line summary arrive with the chart, so the coder reviews instead of searching.", CYAN],
    ["Patient data never leaves the building", "The model runs on the organisation's own server or laptop. No clinical text is sent to an outside service.", GREEN],
    ["Cost stays flat as volume grows", "A model this small runs on processors already owned. There is no fee per chart.", AMBER],
    ["Every suggestion is traceable", "The model can show the words it leaned on (in the demo today for sentiment and specialty), which supports quality checks and audits.", MAG],
    ["Work reaches the right person", "Specialty routing and sentiment triage sort charts and member comments before anyone opens them.", VIOLET]];
  R.forEach(([t, body, c], i) => {
    const y = 1.9 + i * 0.84;
    s.addShape(pres.ShapeType.ellipse, { x: 0.6, y: y + 0.06, w: 0.5, h: 0.5, fill: { color: BG }, line: { color: c, width: 2 } });
    T(s, String(i + 1), 0.6, y + 0.06, 0.5, 0.5, { fontFace: HEAD, fontSize: 16, bold: true, color: c, align: "center", valign: "middle" });
    T(s, t, 1.3, y, 5.3, 0.3, { fontSize: 15, bold: true, color: WHITE });
    T(s, body, 1.3, y + 0.3, 5.3, 0.5, { fontSize: 12 });
  });
  [["Server", "batch coding overnight"], ["Laptop", "suggestions while the coder reads"], ["Phone", "offline triage; speed not yet measured"]].forEach(([a, b], i) => {
    const x = 0.6 + i * 2.05;
    card(s, x, 6.12, 1.93, 0.72, { tr: 5 });
    T(s, a, x + 0.12, 6.16, 1.7, 0.26, { fontSize: 12.5, bold: true, color: CYAN });
    T(s, b, x + 0.12, 6.42, 1.75, 0.4, { fontSize: 10.5, color: TEXT });
  });
  const f = pic(s, "s_similar.png", 7.0, 1.9, 5.73, 2.4, "Screenshot: the app's similar-notes search returns six radiology notes for a radiology query");
  T(s, "Retrieval, the other half of the hybrid: the app finds the 6 most similar of 1,860 public notes.", 7.0, 1.9 + f.h + 0.1, 5.73, 0.45, { fontSize: 11, color: MUTED });
  card(s, 7.0, 4.85, 5.73, 1.99, { fill: "1A0B12", line: ROSE });
  T(s, "WHAT MUST BE TRUE FIRST", 7.2, 4.98, 5.3, 0.25, { fontSize: 10.5, bold: true, color: ROSE, charSpacing: 2 });
  T(s, "These are the ways a small private model pays off. None is measured yet. The hybrid of retrieval and SLM must first beat the tools already in use on the organisation's own charts, and coders must accept most of its drafts. A pilot would measure two numbers: minutes per chart, and the share of drafts accepted.", 7.2, 5.28, 5.35, 1.5, { fontSize: 12.5, color: WHITE });
  s.addNotes("The business case, stated as mechanisms and not as measured savings. RAAPID is named only as an example of a medical coding and risk adjustment organisation; nothing here describes its systems or results. Five ways a small private model can pay: coder time (review instead of search), privacy (text stays inside), cost (no per-chart fee), traceability (evidence with every suggestion) and routing (specialty and sentiment triage). The same model family is sized for a server, a laptop CPU or a phone; phone speed and battery have not been measured on a real device. The box on the right is the condition: today the ICD-10 head trails a TF-IDF baseline, so the hybrid has to be built and measured against the tools in use before any saving can be claimed. A pilot would measure minutes per chart and the share of drafts accepted.");
}

// ---------------------------------------------------------------- 15 status
{
  const s = pres.addSlide({ masterName: "DIM" });
  kicker(s, "Status");
  s.addText("Where FlyMind stands today, and what comes next", { placeholder: "title" });
  T(s, "Clinical scoreboard, public benchmarks, 1 run each (higher is better)", 0.6, 1.9, 6.2, 0.3, { fontSize: 12, bold: true, color: WHITE });
  const cats = ["ICD-10 micro-F1", "Specialty accuracy", "Sentiment accuracy"];
  s.addChart(pres.charts.BAR, [{ name: "TF-IDF baseline", labels: cats, values: [0.357, 0.848, 0.812] }, { name: "Transformer", labels: cats, values: [0.285, 0.835, 0.705] }, { name: "FlyFormer", labels: cats, values: [0.193, 0.797, 0.646] }],
    { x: 0.5, y: 2.2, w: 6.4, h: 4.1, barDir: "col", barGrouping: "clustered", chartColors: [GREY, VIOLET, CYAN], valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.2,
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelColor: WHITE, dataLabelFontSize: 10, dataLabelFontFace: BODY,
      catAxisLabelColor: TEXT, valAxisLabelColor: MUTED, catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, catAxisLabelFontFace: BODY, valAxisLabelFontFace: BODY,
      valGridLine: { color: LINE, size: 0.75 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendColor: TEXT, legendFontSize: 11, legendFontFace: BODY, barGapWidthPct: 60 });
  T(s, "Summary ROUGE-L: transformer 0.34, FlyFormer 0.31. Single runs: small gaps are not reliable.", 0.6, 6.4, 6.2, 0.3, { fontSize: 10.5, color: MUTED });
  const K = [["Shown", GREEN, ["FlyFormer-S within 1% of a same-size transformer (3 seeds)", "A larger teacher improves it on every text domain tested", "A working demo of four clinical tasks, on a CPU"]],
    ["Not shown yet", AMBER, ["Any accuracy gain from the real fly wiring", "Coding accuracy above a TF-IDF baseline", "Speed and battery life on a real phone"]],
    ["Next", CYAN, ["Longer pretraining with a teacher, then re-test all four tasks", "Hybrid of retrieval and SLM, measured against retrieval alone", "A pilot with coders in the loop, on public notes"]]];
  K.forEach(([t, c, items], i) => {
    const y = 1.9 + i * 1.66;
    card(s, 7.2, y, 5.53, 1.5, { tr: 6, line: c });
    T(s, t, 7.4, y + 0.1, 5.1, 0.32, { fontFace: HEAD, fontSize: 16, bold: true, color: c });
    s.addText(items.map((x, j) => ({ text: x, options: { bullet: { indent: 12 }, breakLine: j < items.length - 1 } })), { x: 7.4, y: y + 0.45, w: 5.2, h: 0.98, fontFace: BODY, fontSize: 12, color: WHITE, margin: 0, valign: "top", paraSpaceAfter: 2, isTextBox: true });
  });
  s.addNotes("Closing. The chart puts the three clinical classification scores side by side: the TF-IDF baseline leads on all three today, the transformer control is second and FlyFormer third; the gap is smallest on specialty routing and largest on ICD-10 coding. Shown: a compact fly-wired architecture that matches a same-size transformer within 1% (3 seeds), distillation gains on FineWeb, Dolma and PubMed Central text (3 seeds; a shuffled-wiring student gains as much, so this is a training gain), and a working CPU demo. Not shown: any benefit from the real wiring, coding accuracy above the baseline, or performance on a real phone. Next: longer pretraining with a teacher, the hybrid measured against retrieval alone, and a coder-in-the-loop pilot on public notes. Research use only; not a medical device; all results on public data.");
}

pres.writeFile({ fileName: process.argv[2] || "deck2.pptx" }).then((f) => console.log("wrote " + f));
