"""Build docs/FlyMind-5_Proposal.docx as a revision of the four-week plan.
Usage: python build_flymind5_proposal.py <FlyMind_Plan.docx> <images_dir> <out.docx>
The plan is opened and kept as it is; new paragraphs, tables and boxes are clones of the plan's own
elements, so the added sections carry exactly the same formatting."""
import copy
import json
import os
import re
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.text.paragraph import Paragraph
from docx.text.run import Run

REF, IMG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
doc = Document(REF)
body = doc.element.body
PART = json.load(open(os.path.join(IMG, "partition.json")))
TEXT_W = 6.26


def ptxt(p):
    return "".join(t.text or "" for t in p.iter(qn("w:t")))


def find_p(prefix):
    for p in body.iterchildren(qn("w:p")):
        if ptxt(p).startswith(prefix):
            return p
    raise KeyError(prefix)


def find_tbl(prefix):
    for t in body.iterchildren(qn("w:tbl")):
        if ptxt(t).startswith(prefix):
            return t
    raise KeyError(prefix)


T_H1, T_H2 = find_p("1. Purpose"), find_p("6.1 Short runs")
T_BODY, T_BOLD = find_p("Long runs of fly-brain"), find_p("Measured relative cost")
T_LI, T_MONO, T_SUB = find_p("Measured speed, memory"), find_p("bash bench.sh smoke"), find_p("Six fly-brain architectures")
T_GREEN, T_TABLE, T_ORANGE = find_tbl("In one sentence"), find_tbl("Item"), find_tbl("Decision needed")
T_H1, T_H2, T_BODY, T_BOLD, T_LI, T_MONO, T_SUB, T_GREEN, T_TABLE, T_ORANGE = (
    copy.deepcopy(e) for e in (T_H1, T_H2, T_BODY, T_BOLD, T_LI, T_MONO, T_SUB, T_GREEN, T_TABLE, T_ORANGE))


def set_runs(p, text, mono=False, italic=False, size=None, color=None):
    """Replace the runs of paragraph element p. **bold** and `code` are the only markup."""
    runs = p.findall(qn("w:r"))
    tmpl = copy.deepcopy(next((r for r in runs if r.find(qn("w:t")) is not None), runs[0]))
    for r in list(p):
        if r.tag != qn("w:pPr"):
            p.remove(r)
    for t in tmpl.findall(qn("w:t")):
        tmpl.remove(t)
    base_bold = Run(tmpl, None).bold
    for i, chunk in enumerate(re.split(r"(\*\*.+?\*\*|`.+?`)", text)):
        if not chunk:
            continue
        r = copy.deepcopy(tmpl)
        run = Run(r, None)
        if chunk.startswith("**"):
            chunk = chunk[2:-2]
            run.bold = True
        elif chunk.startswith("`"):
            chunk = chunk[1:-1]
            run.font.name = "Consolas"
            r.rPr.rFonts.set(qn("w:cs"), "Consolas")
            r.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        elif base_bold:
            run.bold = True
        if mono:
            run.font.name = "Consolas"
        if italic:
            run.italic = True
        if size:
            run.font.size = Pt(size)
        if color:
            run.font.color.rgb = RGBColor.from_string(color)
        t = OxmlElement("w:t")
        t.set(qn("xml:space"), "preserve")
        t.text = chunk
        r.append(t)
        p.append(r)
    return p


class Cursor:
    def __init__(self, el):
        self.el = el

    def add(self, el):
        self.el.addnext(el)
        self.el = el
        return el

    def p(self, tmpl, text, **kw):
        return self.add(set_runs(copy.deepcopy(tmpl), text, **kw))

    def h1(self, t): return self.p(T_H1, t)
    def h2(self, t): return self.p(T_H2, t)
    def body(self, t, **kw): return self.p(T_BODY, t, **kw)
    def bold(self, t): return self.p(T_BOLD, t)
    def li(self, t): return self.p(T_LI, t)

    def step(self, t):
        p = self.p(T_BODY, t)
        Paragraph(p, None).paragraph_format.left_indent = Inches(0.3)
        return p

    def mono(self, lines):
        for ln in lines:
            self.p(T_MONO, ln if ln else " ")

    def picture(self, name, width=TEXT_W, keep=True):
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_before = Pt(4)
        para.paragraph_format.space_after = Pt(2)
        para.paragraph_format.keep_with_next = keep
        para.add_run().add_picture(os.path.join(IMG, name), width=Inches(width))
        return self.add(para._p)

    def fig(self, name, caption, width=TEXT_W):
        self.picture(name, width)
        p = self.p(T_BODY, caption, italic=True, size=9, color="555555")
        Paragraph(p, None).paragraph_format.space_after = Pt(8)
        return p

    def eq(self, name):
        return self.picture(name, keep=False)

    def table(self, widths, header, rows, mono_cols=()):
        tbl = copy.deepcopy(T_TABLE)
        trs = tbl.findall(qn("w:tr"))
        tr_h, tr_b = trs[0], trs[1]
        tc_h, tc_b = tr_h.find(qn("w:tc")), tr_b.find(qn("w:tc"))
        for tr in trs:
            tbl.remove(tr)
        grid = tbl.find(qn("w:tblGrid"))
        for g in list(grid):
            grid.remove(g)
        for w in widths:
            g = OxmlElement("w:gridCol")
            g.set(qn("w:w"), str(w))
            grid.append(g)
        assert sum(widths) == 9026, sum(widths)
        for ri, row in enumerate([header] + rows):
            tr = copy.deepcopy(tr_h if ri == 0 else tr_b)
            for tc in tr.findall(qn("w:tc")):
                tr.remove(tc)
            for ci, cell in enumerate(row):
                tc = copy.deepcopy(tc_h if ri == 0 else tc_b)
                tcPr = tc.find(qn("w:tcPr"))
                tcW = OxmlElement("w:tcW")
                tcW.set(qn("w:w"), str(widths[ci]))
                tcW.set(qn("w:type"), "dxa")
                tcPr.insert(0, tcW)
                p0 = tc.find(qn("w:p"))
                for p in tc.findall(qn("w:p")):
                    tc.remove(p)
                for line in str(cell).split("\n"):
                    tc.append(set_runs(copy.deepcopy(p0), line, mono=(ri > 0 and ci in mono_cols)))
                tr.append(tc)
            tbl.append(tr)
        self.add(tbl)
        return self.spacer()

    def box(self, tmpl, title, paras):
        tbl = copy.deepcopy(tmpl)
        tc = tbl.find(qn("w:tr")).find(qn("w:tc"))
        ps = tc.findall(qn("w:p"))
        p_t, p_b = ps[0], ps[1]
        for p in ps:
            tc.remove(p)
        tc.append(set_runs(copy.deepcopy(p_t), title))
        for t in paras:
            tc.append(set_runs(copy.deepcopy(p_b), t))
        self.add(tbl)
        return self.spacer()

    def spacer(self):
        p = copy.deepcopy(T_BODY)
        for r in p.findall(qn("w:r")):
            p.remove(r)
        Paragraph(p, None).paragraph_format.space_after = Pt(2)
        return self.add(p)


def add_rows(tbl, rows):
    last = tbl.findall(qn("w:tr"))[-1]
    for row in rows:
        tr = copy.deepcopy(last)
        for tc, cell in zip(tr.findall(qn("w:tc")), row):
            ps = tc.findall(qn("w:p"))
            for p in ps[1:]:
                tc.remove(p)
            set_runs(ps[0], cell)
        last.addnext(tr)
        last = tr


# ------------------------------------------------------------------ title block and summary
set_runs(find_p("Four-Week Execution Plan"), "Four-Week Execution Plan and FlyMind-5 Proposal")
set_runs(find_p("Six fly-brain architectures"), "Six fly-brain architectures on the male connectome × 1, 10, 50 brains  →  decision  →  "
         "FlyFormer  →  FlyMind-5: five connectome brains, Hierarchical Population Attention, QIRA-2")
_tc = find_tbl("In one sentence").find(qn("w:tr")).find(qn("w:tc"))
_p = _tc.findall(qn("w:p"))[-1]
_p.addnext(set_runs(copy.deepcopy(_p),
    "The runs then point to the next model. FlyMind-5 is a sequence model made of five interacting state-space \"brains\", each cut out "
    "of the real fruit-fly connectome, that talk to each other only through compressed population summaries. It is not another "
    "Transformer variant. Its claim is that biological circuit organization can replace dense token-to-token attention at a fraction "
    "of the compute, and can keep learning after deployment without backpropagation."))
# ------------------------------------------------------------------ the proposal up front: what we will do and why
c = Cursor(find_tbl("In one sentence"))
c.spacer()
c.h1("The proposal: what we will do, and why")
c.box(T_ORANGE, "The decision we ask for", [
    "Stop scaling attention-in-the-wiring. Build FlyMind-5 instead: five recurrent state-space brains cut from the real male "
    "connectome, which exchange information only through Hierarchical Population Attention and keep learning on the device through "
    "QIRA-2.",
    "Spend the first two months on one H100 to pass gates G1 and G2. Scale to 100M parameters and 2B tokens only if they pass. If real "
    "wiring does not beat shuffled wiring and a random partition, stop and report the negative result.",
])
c.body("The October plan was the right first step: it asked which fly architecture learns best, whether the real wiring matters, and "
       "what it costs. The month answered those questions, and the answers point away from the plan's own scale-up step. Each change "
       "below follows from one of its measurements.")
c.fig("fig_old_vs_new.png", "Figure 1. From the October plan to FlyMind-5. Each row is one question the plan asked, what the month "
                            "measured, and the design choice that follows.")
c.bold("Why move on from the October plan")
c.table([2300, 3300, 3426], ["The October plan", "Why it is not enough", "What we do instead"], [
    ["Scale the winning architecture on 8+ H100s (week 4)",
     "FlyFormer falls further behind the matched transformer as data grows: +2.4% at 10M tokens, +6.5% at 300M. More GPUs would buy a "
     "larger gap.",
     "Change the mechanism before scaling. Scale only after gate G3 (within 1% of the transformer at 100M parameters)."],
    ["Token attention in and out of the wiring, synaptic attention inside it",
     "The 64 × 64 masked softmax takes 44% of step time, and cost still grows with the square of the context.",
     "HPA: each token reads w local tokens and 5 · log2 t summaries per brain. Target O(N log N), to be confirmed by profiling (G4)."],
    ["1, 10 or 50 copies of one brain",
     "Copies repeat the same circuit; stateful variants already cost 7–36× ff per token.",
     "Five different brains, found as communities of the wiring (Q = 0.58; 80% of synaptic weight stays inside a brain)."],
    ["Real vs shuffled wiring as a final control",
     "Real wiring wins on all 3 seeds, but only by 0.8%, and broadcasting around the circuit erases the gain.",
     "Use the wiring where it carries information: as the partition and as the 5 × 5 routing prior. Add a random-partition control."],
    ["Learning by backpropagation only",
     "A deployed model cannot learn a new ICD code without retraining, and hospital notes cannot leave the site.",
     "QIRA-2: ridge heads updated in closed form on the device, O(d²) per note, plus the mushroom-body memory that already helped (−0.18%)."],
    ["Decision by teachability probe and perplexity",
     "Perplexity depends on the tokenizer, and one probe does not show efficiency.",
     "Bits per byte, measured FLOPs, memory, latency and energy, each next to a matched transformer on the same hardware."],
])
c.bold("What we will do")
c.step("**1. Fix the evidence base (2 weeks).** Bring the topology, G2, G3 and G2b runs into the repository and finish the 10M-token "
       "GRU and broadcast runs, so every number in section 1.1 is traceable.")
c.step("**2. Write the technical specification (2 weeks).** Tensor shapes, the exact state update, the summary pooling function and "
       "the memory formula. The code is written from this document.")
c.step("**3. Build the substrate and pass G1 and G2 (January to February 2027, one H100).** Partition the full 166,700-neuron graph, "
       "train 50M-parameter models on 3 seeds, and compare with shuffled wiring and a random partition.")
c.step("**4. Add routing and pass G3 and G4 (March to May, 8-GPU node).** HPA against every baseline of section 4.1 at 100M "
       "parameters and 2B tokens, with profiled memory and latency at 8k context.")
c.step("**5. Go on device and pass G5 and G6 (June to August).** QIRA-2 and a phone runtime; ICD-10 coding on CodiEsp against PLM-ICD; "
       "12 monthly code batches without forgetting.")
c.step("**6. Pilot and extend (September to December).** Hospital pilots and image-text (G7), only after the gates above.")
c.bold("What we will not do")
c.li("Start with a 1B or 2B parameter model. The first claim is tested at 50M and 100M parameters.")
c.li("Claim O(N log N) before it is profiled, or claim a biological benefit without the shuffled and random-partition controls.")
c.li("Continue past a failed gate. Section 8.1 fixes what happens at each one before any result exists.")
c.bold("Why this is the stronger plan")
c.li("**Every choice traces to a measurement.** Nothing in FlyMind-5 is there because it is biological; each part answers a number in section 1.1.")
c.li("**Every claim has a gate and a stop.** Seven gates, each with a pass condition and a fallback agreed in advance.")
c.li("**Being wrong is cheap.** The two gates that can end the program cost one H100 for two months.")
c.li("**There is a product either way.** The clinical demo already serves ICD-10 suggestions in 28 ms on GPU; QIRA-2 moves it onto the device.")

add_rows(find_tbl("Item"), [
    ["Revised", "December 2026"],
    ["Results in hand", "Real wiring beats shuffled on 3 seeds (−0.8% bits per byte) · mushroom-body memory −0.18% on 3 seeds · "
                        "FlyFormer 6.5% behind the transformer at 300M tokens"],
    ["Next model", "FlyMind-5: 5 connectome brains · Hierarchical Population Attention (HPA) · QIRA-2 adaptive compute and "
                   "closed-form continual learning"],
    ["Gates", "G1 stability · G2 topology · G3 quality · G4 efficiency · G5 clinical · G6 continual · G7 multimodal (section 8.1)"],
    ["First products", "On-device medical coding assistant (notes never leave the hospital) · connectome-to-function tool for neuroscience"],
])
for p in doc.sections[0].header.paragraphs:
    for r in p.runs:
        if "Four-Week Execution Plan" in r.text:
            r.text = r.text.replace("Four-Week Execution Plan", "Four-Week Execution Plan and FlyMind-5 Proposal")

# ------------------------------------------------------------------ diagrams inside the plan's own sections
c = Cursor(find_p("Six fly-brain architectures"))
c.picture("fig_cover.png", keep=False)
c = Cursor(find_tbl("Architectureshort 1"))
c.fig("fig_plan_params.png", "Figure 10. Parameter counts of the presets. The three stateful architectures share one curve and the two "
                             "feed-forward ones another; moe grows fastest because every expert brain adds parameters.")
c = Cursor(find_tbl("Architecture1 brain"))
c.fig("fig_plan_budget.png", "Figure 13. Estimated one-H100 time for each architecture at all three brain counts (row totals of the "
                             "table above). The two recurrent types dominate the budget.")
c = Cursor(find_p("All six use the same 166,700-neuron"))
c.fig("fig_plan_scaffold.png", "Figure 3. The scaffold shared by all six architectures. Text enters only through sensory neurons and "
                               "leaves only through descending neurons; only the neuron type inside the wiring changes.")
c = Cursor(find_p("Measured relative cost per token"))
c.fig("fig_plan_cost.png", "Figure 4. Measured relative cost per token of the six architectures (1 brain, same real subgraph; "
                           "moe with 2 layers and 10 experts against 10-brain ff).")
c = Cursor(find_tbl("Source"))
c.fig("fig_plan_datamix.png", "Figure 12. Training data mix. MIMIC enters only under the decision below.")
c = Cursor(find_p("7. Week-by-week plan"))
c.fig("fig_plan_schedule.png", "Figure 14. The four weeks at a glance. Light blue: one H100. Dark blue: 8 or more H100s. "
                               "Diamonds: the go/no-go review that closes each week.")
c = Cursor(find_p("Winner = (architecture, brain count, size)"))
c.fig("fig_plan_decision.png", "Figure 16. The decision rule as a flow. The topology check (orange) is the only step that can stop the "
                               "program: if no fly variant beats its shuffled control, no fly model is scaled.")
add_rows(find_tbl("Risk"), [
    ["FlyMind-5: five-brain model unstable", "Divergence at 50M parameters on any of 3 seeds (gate G1)", "Simplify the state update before adding HPA"],
    ["FlyMind-5: partition is arbitrary", "Random 5-way partition matches the connectome partition (gate G2)",
     "Report a negative biological result; continue as an efficiency paper"],
    ["FlyMind-5: O(N log N) not realized", "Profiled memory and latency miss the 3× and 2× targets at 8k context (gate G4)",
     "Drop the O(N log N) claim"],
    ["FlyMind-5: ridge statistics leak notes", "Membership-inference test on shared A and B", "Differential-privacy noise before release; share nothing otherwise"],
])

# ------------------------------------------------------------------ FlyMind-5 material, woven into the plan's sections
c = Cursor(find_p("A written decision naming the winner"))
c.h2("1.1 What the month found")
c.body("Every design choice below follows from a measured result. All runs: 10M training tokens, FineWeb held-out bits per byte "
       "(lower is better), seeds 1234, 2 and 3 unless noted.")
c.table([2200, 3100, 3726], ["Finding", "Measurement", "What it means for FlyMind-5"], [
    ["Real wiring beats shuffled", "2.170 vs 2.189, real wins on all 3 seeds; also Hindi −1.9%",
     "The connectome is a useful prior, not decoration. Keep it as the routing bias."],
    ["Stateful models learn fastest", "GRU 2.064 vs Transformer-5L 2.117 (GRU 1 seed, 88M params)",
     "Brains should be recurrent state-space systems, not attention stacks."],
    ["Circuit-faithful memory helps", "Mushroom-body memory: −0.18%, better on all 3 seeds", "Keep the KC/DAN/MBON memory as the associative brain."],
    ["Bypassing the circuit hurts", "Broadcasting central-complex attention to all populations = 2.190, same as shuffled",
     "Global mixing must go through structured, compressed routes."],
    ["Dense synaptic attention is the bottleneck", "44% of step time; 64 × 64 masked softmax", "Replace with summaries and a 5 × 5 router."],
    ["Compile works", "1.9× faster step, identical outputs", "Engineering path to efficiency is real."],
    ["Gap grows with scale", "FlyFormer 6.5% behind the transformer at 300M tokens", "Attention-in-the-wiring does not scale; a new mechanism is needed."],
    ["Clinical transfer works", "ICD-10 coding, specialty and summaries served in 28 ms and 284 ms on GPU", "A real product surface exists today."],
])
c.fig("fig_scale_gap.png", "Figure 2. The gap to the matched 5-layer transformer widens on every corpus when training grows from 10M to "
                           "300M tokens (FlyFormer, seed 1234, Track A and 300M-token logs). This is the result that motivates a new "
                           "long-range mechanism.")
c.body("**Where the numbers live.** The 3-seed rows come from the topology, G2, G3 and G2b runs on the training box "
       "(`runs_topo`, `runs_g2`, `runs_g3`, `runs_g2b`). Figure 2 and the results table in section 2.2 use seed 1234 from `runs_trackA` and `runs_300m`. "
       "The two families use different data mixes, so their absolute values are not compared with each other.")

c.h2("1.2 From six architectures to five brains")
c.body("The October 4-week plan asked which of six fly architectures learns best inside the full male connectome. The five-brain "
       "proposal asks whether specialized systems with hierarchical communication can replace dense attention. FlyMind-5 keeps the "
       "plan's rigor and the proposal's mechanism.")
c.table([1500, 2400, 2300, 2826], ["Topic", "4-week plan (Oct 2026)", "Five-brain proposal", "FlyMind-5 decision"], [
    ["Connectome", "MaleCNS v1.0, 166,700 neurons, coarse-grained to 64 populations", "FlyWire, about 6,935 neurons",
     "MaleCNS v1.0. Partition into 5 brains by community detection; keep 64 populations inside them."],
    ["Unit of computation", "6 architectures: state, attn, spiking, ff, moe, attnff", "5 fixed functional brains",
     "5 recurrent state-space brains. The plan's \"state\" neuron wins on our evidence."],
    ["Brain identity", "1, 10, 50 copies of one brain", "Perceptual, temporal, associative, predictive, integrative, by role",
     "Roles come from the graph, then are checked against anatomy (optic, central complex, mushroom body, descending)."],
    ["Communication", "Token self-attention in and out of the wiring", "HIBR: local, summaries, cross-brain routing",
     "HPA with a connectome-derived 5 × 5 routing bias and log N summaries."],
    ["Compute", "7–36× the cost of ff for stateful variants", "O(N log N) target",
     "Measured FLOPs, memory and latency against a matched transformer; O(N log N) proved, not assumed."],
    ["Controls", "Shuffled wiring, transformer and GRU baselines, second seed", "Remove connectome, one brain, no HPA, dense vs sparse",
     "Union of both, 3 seeds each."],
    ["Teachability", "Hindi-QA probe at every milestone", "Not covered", "Kept, plus an ICD-10 probe."],
    ["Medical data", "MIMIC behind a Data Use Agreement; public model trained without it", "Not covered",
     "Same rule: credentialed MIMIC-IV only for internal models; public benchmarks use CodiEsp and MTSamples."],
    ["Multimodal", "Not covered", "Text, image, audio, video adapters", "Text first, then image-text. Audio and video only after gate G5."],
    ["Learning after deployment", "Backpropagation only", "Not covered", "QIRA-2 closed-form updates and mushroom-body fast weights on device."],
])
c.bold("The research question")
c.body("Can a connectome-informed network of five interacting neural systems achieve competitive sequence modeling and multimodal "
       "representation learning without relying on dense quadratic self-attention? We investigate three hypotheses. They are research "
       "hypotheses, not established biological or computational results.")
c.li("**H1: Distributed computation.** Multiple specialized neural subsystems can learn complementary representations instead of "
     "forcing all computational responsibilities into a single attention mechanism. Tested by model 5 of section 4.1.")
c.li("**H2: Hierarchical communication.** A small number of learned summaries and structured routing connections can preserve "
     "important long-range information without requiring unrestricted all-to-all token communication. Tested by models 6 and 11.")
c.li("**H3: Biological connectivity as an architectural prior.** The topology of the fly connectome can provide a useful structural "
     "prior for sparse recurrent computation, potentially improving parameter efficiency and representation organization. Tested by "
     "models 7, 8 and 9.")

c = Cursor(find_p("3. Sizes and exact").getprevious())
c.h2("2.1 FlyFormer: the model I built")
c.body("FlyFormer is a pre-norm residual network like a Transformer, but every token's state is a 64-population fly brain, and "
       "populations can exchange information only along the 521 real synaptic pathways. FlyMind-5 keeps this substrate and replaces "
       "the dense synaptic attention with five recurrent brains and HPA.")
c.fig("flyformer_architecture.png", "Figure 5. FlyFormer architecture, drawn from the model code. Right: the real 64 × 64 population "
                                    "wiring of MaleCNS v1.0 (348 excitatory, 173 inhibitory edges). Left: the two FlyFormer-2 additions, "
                                    "both zero-initialized.", width=5.3)
c.bold("How one hop works")
c.body("FlyFormer reads text with the SmolLM2 tokenizer (49,152 tokens) into a 512-wide embedding. Its 64 populations, each 48 wide, "
       "are built from MaleCNS v1.0: every neuron is labelled sensory, descending, modulatory or other, and whole cell types are then "
       "clustered on a spectral embedding of the wiring. That gives 10 sensory, 8 descending, 2 modulatory and 44 interior populations. "
       "Tokens are written only into the sensory populations, and predictions are read only from the descending ones:")
c.eq("eq_flyformer_io.png")
c.body("The network is 9 FlyBlocks, one synaptic hop each. Here p, i, j index populations, h indexes the 4 synaptic heads, S is the set "
       "of sensory populations and D the set of descending populations. A hop runs four steps in order:")
c.step("**1. Membrane.** Each population adds a learned, leaky mix of its own last 3 states (equation 2).")
c.step("**2. Temporal attention.** One causal RoPE head per population looks back over earlier tokens of the same document (equation 3).")
c.step("**3. Synaptic attention.** Each population attends, with 4 heads, only to its 8 strongest presynaptic partners. The logits add "
       "a learned edge bias and the log synapse-count prior, whose gain the dopamine and central-complex populations set for every token. "
       "The resulting weights are multiplied by the Dale sign of the projection and by a learned strength in [0.1, 5] that starts at 1 "
       "(equations 4 to 7).")
c.step("**4. Population MLP.** Each population has its own 4× wide ReLU² MLP, or a per-population mixture of experts (equation 8).")
c.eq("eq_flyformer_hop.png")
c.body("At the 10M-token scale the model has 47.2M parameters, against 46.2M for the matched 5-layer transformer.")
c.h2("2.2 FlyFormer-2")
c.body("FlyFormer-2 adds two circuit modules between hops and a faster training path. Both modules are zero-initialized, so a fresh "
       "FlyFormer-2 computes exactly what FlyFormer computes, and any change in loss comes from what the modules learn.")
c.li("**Central-complex mixer.** After chosen hops, the 5 central-complex populations (set C) run full-width causal attention over "
     "tokens (512 wide, 8 heads) and write the result back only into themselves. An ablation broadcasts the same output to all 64 "
     "populations instead.")
c.eq("eq_ff2_cx.png")
c.li("**Mushroom-body memory.** Sparse Kenyon-cell keys (4,096 keys, top 5% active per head) index a decaying Hebbian fast-weight "
     "memory. The dopamine populations set how strongly each token is written (β), the decay γ starts near 0.95 per token, and only the "
     "mushroom-body output populations (set O) read it.")
c.eq("eq_ff2_mb.png")
c.li("**Compiled blocks.** Compiling each FlyBlock with `torch.compile` makes a training step 1.9× faster with identical outputs.")
c.bold("Results so far")
c.table([3300, 1100, 1500, 1500, 1626], ["Model", "Tokens", "FlyFormer", "Transformer", "Gap"], [
    ["FlyFormer", "10M", "2.151", "2.100", "+2.4%"],
    ["FlyFormer, mixture-of-experts population MLP", "10M", "2.130", "2.100", "+1.4%"],
    ["FlyFormer", "300M", "1.805", "1.694", "+6.5%"],
    ["FlyFormer-2, mushroom-body memory", "10M", "−0.18% vs FlyFormer", "—", "better on all 3 seeds"],
    ["FlyFormer-2, central-complex output broadcast to all populations", "10M", "2.190", "—", "same as shuffled wiring"],
])
c.body("FineWeb held-out bits per byte, lower is better. The first three rows are seed 1234; the FlyFormer-2 rows are the 3-seed "
       "results of section 1.1.")
c.bold("Takeaway for FlyMind-5: memory that follows the circuit helps, global mixing that bypasses it does not, and the gap to the "
       "transformer widens with more data. FlyMind-5 therefore keeps the hop substrate and the mushroom-body memory, and replaces "
       "dense synaptic attention with recurrent brains and HPA.")

c.h2("2.3 FlyMind-5: five brains from the real wiring")
c.body("FlyMind-5 runs five parallel processing systems over one shared input. They are not five separate language models, and the "
       "fly does not have five anatomical brains: the five systems are communities of the real wiring graph.")
c.fig("fig_architecture.png", "Figure 6. FlyMind-5 architecture: 5 brains, 64 populations, MaleCNS v1.0 wiring. Brains exchange "
                              "information only through Hierarchical Population Attention. Brain sizes are from the partition of "
                              "this section.")
c.li("**Where the brains come from.** Community detection on the 64-population graph splits it into 5 groups. We then check that the "
     "groups line up with known anatomy: sensory and antennal-lobe projection, central complex, mushroom body, descending neurons, and "
     "the remaining hub populations. Roles are named after the check, not imposed before it.")
c.li("**Inside a brain.** A recurrent state-space system whose population mixing follows the real synapses inside that brain, with "
     "Dale signs and measured strengths. Each brain keeps an evolving state, so the five systems interact as dynamical systems rather "
     "than as fixed experts.")
c.li("**Between brains.** Only Hierarchical Population Attention: compressed summaries, routed with a bias taken from real "
     "inter-region synapse counts.")
c.li("**Specialization.** Encouraged by a routing-balance loss and a diversity loss between brain summaries. It is measured, not assumed.")
c.li("**Predictive state.** Each brain maintains a compressed evolving state, predicts its own future summaries, and communicates "
     "only meaningful state changes. The prediction error is a training objective (section 2.4) and the first candidate signal for an "
     "adaptive routing budget.")
c.bold("A first partition of the real wiring")
B = PART["brains"]
R = PART["routing_prior"]
c.body(f"We ran the partition on the population graph FlyFormer already uses (64 populations, 521 edges). Greedy modularity "
       f"maximization, stopped at 5 communities, gives modularity Q = {PART['modularity']:.2f}, and "
       f"{round(100 * PART['within_brain_share'])}% of all synaptic weight stays inside a brain. The five communities line up with anatomy:")
ROLE = ["Perceptual (vision)", "Perceptual (body) and motor", "Temporal and associative", "Predictive", "Integrative"]
c.table([1400, 1300, 1150, 1250, 1950, 1976],
        ["Brain", "Populations", "Neurons", "Sensory / descending", "Anatomy", "Role in the five-brain proposal"],
        [[b["name"], str(b["n_pops"]), f"{b['neurons']:,}", f"{b['sensory']} / {b['descending']}", a, r]
         for b, a, r in zip(B, ["Optic lobe intrinsic, visual projection", "VNC sensory and intrinsic", "Central complex, mushroom body "
                                "(Kenyon cells, MBON, DAN), antennal-lobe projection", "Descending and ascending neurons, VNC intrinsic",
                                "Central-brain intrinsic"], ROLE)])
c.fig("fig_partition.png", "Figure 7. Left: the 64 × 64 population wiring sorted by brain; darker cells are stronger projections and "
                           "the coloured squares are the five brains. Right: the routing prior, the share of each brain's input (row) "
                           "that comes from each brain (column). Its logarithm is the bias R of equation 19.")
c.body("Three things follow from this first partition.")
c.li("**The central complex and the mushroom body fall into one community.** The proposal's separate temporal and associative brains "
     "are one brain in the wiring. In FlyMind-5 they stay as two modules (the central-complex mixer and the mushroom-body memory of "
     "section 2.2) inside the Central brain.")
c.li(f"**Routing is sparse and asymmetric.** The Visual brain takes {round(100 * R[0][0])}% of its input from itself, while the Hub "
     f"takes {round(100 * (1 - R[4][4]))}% from the other four and the Premotor brain takes {round(100 * R[3][1])}% from the "
     f"Sensorimotor brain. The router starts from these numbers instead of from zero.")
c.li("**The partition is not unique.** Louvain returns 4 to 7 communities depending on the resolution. Gate G2 therefore compares "
     "the connectome partition with a random 5-way partition (model 8 of section 4.1), and the full 166,700-neuron graph is partitioned "
     "again in phase 1.")

c.h2("2.4 Hierarchical Population Attention")
c.body("HPA gives every token exact causal coverage of its whole prefix while reading only w local tokens and 5 · log2 t summaries. "
       "The connectome decides how strongly each brain listens to each other brain.")
c.body("**Shapes.** Sequence length N, model width d. Brain b ∈ {1..5} holds P_b populations of width d_p (Σ P_b = 64, d_p = 48 in "
       "current models). Its state at token t is h_{b,t} ∈ R^{P_b × d_p}.")
c.body("**Stage A: local recurrent dynamics inside each brain.** Each brain is a selective state-space system whose "
       "population-to-population mixing is masked to the real synapses inside that brain (Dale sign s_ij, measured strength c_ij):")
c.eq("eq_hpa_a.png")
c.body("α is an input-dependent retention gate and g_{ij,t} a learned per-token synapse gate. A sliding window of w tokens adds "
       "short-range attention.")
c.body("**Stage B: dyadic population summaries.** Each brain pools its states over aligned blocks of 2^ℓ tokens, for levels "
       "ℓ = 0..log2 N:")
c.eq("eq_hpa_b.png")
c.body("The prefix [0, t) splits into at most log2 t complete blocks (the binary digits of t). So token t reads a set D(t) of at most "
       "log2 t summaries per brain, and together they cover its entire past exactly. There are about 2N summaries per brain in total.")
c.fig("fig_hpa_dyadic.png", "Figure 8. Dyadic summaries for N = 16. Token 13 reads three summaries per brain, which tile its whole past "
                            "[0, 13) exactly because 13 is 1101 in binary, plus a local window of w = 4 tokens.")
c.body("**Stage C: connectome-routed cross-brain exchange.** Brain b at token t queries every summary of every brain in D(t):")
c.eq("eq_hpa_c.png")
c.body("R_bc is the log of the normalized synapse count from brain c to brain b in the connectome, plus a small learned correction. "
       "λ gives each level its own learned bias, and γ is a gate initialized at zero so the module starts as a no-op.")
c.body("**Training objectives.** Five terms join the autoregressive language-model loss:")
c.eq("eq_loss.png")
c.li("**Alignment** (L_align): cross-brain agreement, so the five systems keep compatible information, and from phase 4 a "
     "contrastive image-text term at the shared latent interface.")
c.li("**Predictive state** (L_pred): each brain predicts its next dyadic summary from its current state, so it learns future latent "
     "states rather than only reconstructing observed inputs.")
c.li("**Routing** (L_route): a balance term on the mean router usage, so no brain is ignored.")
c.li("**Diversity** (L_div): the squared cosine between mean brain summaries, so the brains do not collapse into copies.")
c.li("**Compute** (L_halt): the mean halting layer of section 2.5.")
c.body("The coefficients are tuned on the 50M models of phase 1. Model 13 of section 4.1 removes the predictive-state term.")
c.body("**Why this is new.** Dyadic and log-linear attention exist (H-Transformer-1D, log-linear attention). The new parts are: brains "
       "defined by connectome communities, a routing prior measured from real inter-region wiring, and recurrent state brains as the "
       "summary source. The shuffled-connectome control isolates the biological contribution.")
c.body("**Where the novelty is.** Not in having five brains. It is in three things: (A) connectome-conditioned attention, where the "
       "biological graph decides which pathways can communicate instead of serving as an ornamental initialization; (B) hierarchical "
       "inter-brain routing, where communication is allocated by importance and the brains need not exchange every representation at "
       "every layer; and (C) predictive population-state computation. Adaptive routing budgets and content-dependent communication are "
       "investigated after gate G3.")
c.body("**Routing pseudocode (one layer).**")
c.mono([
    "for t in range(1, N + 1):                  # parallel scan in training, loop on device",
    "    for b in brains:                       # 5 brains run in parallel",
    "        h[b, t]  = ssm_step(h[b, t-1], x[t], intra_mask[b])",
    "        h[b, t] += window_attn(h[b, t-w:t])",
    "",
    "    if block_completes_at_level(l):",
    "        z[b, l, k] = pool(block)            # O(1) amortized",
    "",
    "    for b in brains:",
    "        keys = [z[c, l, k] for c in brains for (l, k) in dyadic(t)]   # 5 * log2(t) keys",
    "        h[b, t] += gate[b] * attend(h[b, t], keys, bias=R[b, c] + lam[l])",
])
c.spacer()

c.h2("2.5 QIRA-2: adaptive compute and closed-form continual learning")
c.body("QIRA-2 makes inference cost depend on how hard each token is, and lets a deployed model learn new codes on the device without "
       "gradients. It extends QIRA-Fly, which halted tokens early and replaced the skipped layers with closed-form ridge transport maps.")
c.fig("fig_qira2.png", "Figure 9. Left: each brain halts at its own layer; a ridge transport map T replaces the skipped layers "
                       "(halting layers shown are illustrative). Right: the on-device learning loop, with no gradients and no cloud call.")
c.bold("What changes from QIRA-Fly")
c.step("**1. Per-brain halting.** Each brain has its own halting head. On an easy token the perceptual brain can stop after 2 layers "
       "while the associative brain keeps working. Compute follows content, not depth.")
c.step("**2. Brain-wise transport maps.** When brain b halts at layer ℓ, a ridge map fitted in closed form predicts its final state "
       "from its current state:")
c.eq("eq_qira_halt.png")
c.step("**3. Ridge output heads with online updates.** Task heads (ICD-10 codes, specialty) are ridge regressions on frozen features. "
       "They keep only the sufficient statistics A = Σ h hᵀ + λI and B = Σ h yᵀ. A new labelled note updates them exactly, by recursive "
       "least squares (equation 24). One update costs O(d²): about 0.3 MFLOP at d = 512, milliseconds on a phone. Because the "
       "statistics only accumulate, the head never forgets earlier codes.")
c.step("**4. Mushroom-body episodic memory.** Rare codes and site-specific phrasing are written into the dopamine-gated fast-weight "
       "memory at inference time. A clinician's correction becomes the dopamine signal.")
c.step("**5. Federated statistics.** Sites share A and B, never notes. Summing statistics from many sites gives exactly the pooled "
       "ridge solution. Statistics can still leak information, so they are released with differential-privacy noise (equation 25).")
c.eq("eq_qira_ridge.png")
c.body("**What we measure.** Compute saved vs accuracy as the halting threshold varies; forward and backward transfer when ICD codes "
       "arrive in monthly batches; and update latency and energy on a phone.")

c.h2("2.6 Unified multimodal interface")
c.body("FlyMind-5 should not become a language-only biological simulation. It is a shared computational backbone with "
       "modality-specific input adapters: token embeddings for text, visual encoders producing patch or latent representations for "
       "images, temporal acoustic representations for audio, and spatial-temporal representations for video. All modalities enter the "
       "five brains through the same sensory projection, exchange information through HPA, and produce one integrated representation.")
c.body("A shared decoder supports autoregressive text generation, long-document summarization, cross-modal retrieval, image-text "
       "understanding, audio-text understanding and temporal video reasoning. The first implementation is text, then image-text with "
       "frozen visual representations followed by jointly trained adapters. Audio and video come only after gate G5.")
c = Cursor(find_p("4. Fixed experimental").getprevious())
c.h2("3.1 Complexity and efficiency targets for FlyMind-5")
c.body("For fixed window w and 5 brains, HPA costs O(N(w + 5 log N)d) per layer and keeps a constant-size state at decode time. This "
       "is derived from the construction above; it still has to be confirmed by profiling.")
c.body("The formula is per brain; the five brains together cost five times that, which is still O(N log N). With K summaries per "
       "brain and B = 5 brains the cost splits into four components:")
c.table([3000, 2400, 3626], ["Component", "Cost per layer", "Note"], [
    ["Local window attention", "O(B N w d)", "Linear in N for fixed w"],
    ["Population summarization", "O(B N d)", "About 2N summaries per brain, O(1) amortized per token"],
    ["Cross-brain communication", "O(B² N log N · d)", "Each brain reads 5 · log2 t summaries at token t"],
    ["State-space step", "O(B N P_b d_p)", "Masked to real synapses inside the brain"],
])
c.body("With a fixed number K of summaries the cost would be linear in N but long-range coverage would be lossy. Letting the number "
       "of summaries read grow as log N is what gives exact coverage of the prefix, and the O(N log N) target.")
c.table([2400, 2800, 3826], ["Quantity", "Transformer", "FlyMind-5 with HPA"], [
    ["Training cost per layer", "O(N²d)", "O(N(w + 5 log2 N)d)"],
    ["Decode cost per token", "O(Nd)", "O((w + 5 log2 t)d)"],
    ["Decode memory", "KV cache O(NdL), grows with context", "Brain states O(64 · d_p) + summary stack O(5 log2 N · d) + window O(wd)"],
    ["Learning after deployment", "Fine-tuning with backpropagation", "O(d²) closed-form update per example"],
])
c.fig("fig_complexity.png", "Figure 11. Keys read per token and layer, summed over all five brains, from the formulas above with w = 64. "
                            "The curve is derived, not measured; gate G4 replaces it with profiled numbers.")
c.bold("Targets to hit (none measured yet):")
c.li("Equal or better bits per byte than a parameter- and compute-matched transformer at 100M parameters and 2B tokens.")
c.li("At least 3× lower decode memory and 2× lower latency than that transformer at 8k-token context.")
c.li("Under 200 ms ICD-10 suggestion per note on a mid-range phone with an int8 model under 100 MB.")
c.li("30% average compute saved by QIRA-2 halting with under 1% accuracy loss.")
c.body("**How we measure.** FLOPs by counter, peak memory, wall-clock on H100 and on Android/iOS through ExecuTorch or ONNX Runtime, "
       "and energy per token from device power counters. Every number is reported next to the matched transformer on the same hardware.")

c = Cursor(find_p("5. Data and the MIMIC").getprevious())
c.h2("4.1 Models compared for FlyMind-5")
c.body("Every comparison uses identical data, tokenizer, token budget and parameter count, 3 seeds, and bits per byte as the headline "
       "metric (perplexity is tokenizer-dependent).")
c.table([700, 4200, 4126], ["#", "Model", "Question it answers"], [
    ["1", "Transformer (matched)", "Standard baseline"],
    ["2", "Transformer + linear attention, and + sliding window + log-linear attention", "Is HPA better than generic efficient attention?"],
    ["3", "Mamba-style state-space model and GRU", "Is it better than plain recurrence?"],
    ["4", "FlyFormer-2 (current best fly model)", "Continuity with existing results"],
    ["5", "FlyMind-5, one brain", "Does splitting into 5 brains matter?"],
    ["6", "FlyMind-5 without HPA (local only)", "Does cross-brain routing matter?"],
    ["7", "FlyMind-5, shuffled connectome", "Does real wiring matter?"],
    ["8", "FlyMind-5, random 5-way partition", "Do connectome communities matter?"],
    ["9", "FlyMind-5, R_bc learned from zero", "Does the measured routing prior matter?"],
    ["10", "FlyMind-5 full, with and without QIRA-2", "The complete hypothesis and its compute saving"],
    ["11", "FlyMind-5, dense cross-brain routing (every token of every brain)", "Is sparse, summarized routing beneficial?"],
    ["12", "FlyMind-5, fixed synapse gates", "Does learned connectivity improve results?"],
    ["13", "FlyMind-5 without the predictive-state objective", "Does future-state learning help?"],
])

c = Cursor(find_p("8. Decision rule").getprevious())
c.h2("After week 4 — 2027 roadmap for FlyMind-5")
c.fig("fig_roadmap.png", "Figure 15. Proposed 2027 roadmap; phases not to scale.")
c.body("Each gate is a hard stop: a phase starts only when the gates before it pass. The dates are a proposal and assume one "
       "H100-class box for phases 1 and 3 and an 8-GPU node for phase 2.")
c.table([2100, 1500, 2700, 1200, 1526], ["Phase", "Dates (2027)", "Work", "Gates", "Hardware"], [
    ["1 · Substrate", "Jan to Feb", "5-way connectome split; 50M models, 3 seeds", "G1, G2", "One H100"],
    ["2 · Routing at scale", "Mar to May", "HPA vs all baselines; 100M params, 2B tokens; paper 1", "G3, G4", "8-GPU node"],
    ["3 · On-device clinical", "Jun to Aug", "QIRA-2, phone runtime; CodiEsp, MIMIC-IV; papers 2 and 3", "G5, G6", "One H100, test phones"],
    ["4 · Pilots and scale", "Sep to Dec", "Hospital pilots; image-text; fundraise", "G7", "Budgeted after G5"],
])

c = Cursor(find_p("9. What every run").getprevious())
c.h2("8.1 Go/no-go gates for FlyMind-5 (agreed before results)")
c.table([1700, 4000, 3326], ["Gate", "Pass condition", "If it fails"], [
    ["G1 Stability", "5-brain model trains without divergence at 50M params, 3 seeds", "Simplify the state update"],
    ["G2 Topology", "Real beats shuffled and random partition on all 3 seeds", "Report a negative biological result; continue as an efficiency paper"],
    ["G3 Quality", "Within 1% bits per byte of the matched transformer at 100M params, 2B tokens", "Stop scaling; diagnose"],
    ["G4 Efficiency", "3× lower decode memory and 2× lower latency at 8k context, measured", "Drop the O(N log N) claim"],
    ["G5 Clinical", "Micro F1 at least equal to PLM-ICD on CodiEsp, under 200 ms on a phone", "Keep as research only"],
    ["G6 Continual", "Under 1% backward-transfer loss over 12 monthly code batches", "Fall back to periodic fine-tuning"],
    ["G7 Multimodal", "Transfer to at least one image-text task with the text model's quality unchanged", "Stay text-only"],
])

c = Cursor(find_p("Appendix").getprevious())
c.h1("12. Applications")
c.h2("12.1 Medical coding")
c.body("Clinical coding suits FlyMind-5 because notes are long, private and change monthly, and every code must be justified to an auditor.")
c.table([3400, 5626], ["Need", "How FlyMind-5 answers it"], [
    ["Notes cannot leave the hospital", "Runs on a phone or workstation; no cloud call"],
    ["Long discharge summaries", "Constant decode memory; log-cost access to the whole note"],
    ["New codes, local phrasing, yearly ICD updates", "QIRA-2 closed-form head updates and mushroom-body memory, no retraining"],
    ["Auditors need evidence", "Routing weights point to the text spans and brains behind each code"],
    ["Rare codes matter", "Episodic memory stores one-shot examples of rare codes"],
])
c.body("**Benchmarks.** CodiEsp ICD-10-CM and MTSamples (public); MDACE for evidence spans; MIMIC-IV ICD-10 only under a PhysioNet "
       "Data Use Agreement, for internal models. **Metrics.** Micro and macro F1, precision at 8 and 15, rare-code F1, "
       "continual-learning backward transfer, latency and energy per note. **Baselines.** PLM-ICD, a fine-tuned clinical BERT, a matched "
       "transformer, a GRU, and a prompted LLM.")
c.h2("12.2 Neural mapping")
c.body("FlyMind-5 doubles as a \"connectome compiler\": it turns a wiring diagram into a trainable architecture and asks what the "
       "wiring is good for.")
c.li("**In-silico lesions.** Silence one population or brain in a trained model and measure the loss per task. Compare the pattern "
     "with published fly lesion and silencing studies.")
c.li("**Function from structure.** Train the brains on recorded fly neural activity or behaviour and test whether real wiring predicts "
     "held-out activity better than shuffled wiring.")
c.li("**Other connectomes.** Apply the same compiler to the female FlyWire brain and to mouse cortex (MICrONS) to test whether the "
     "benefit is fly-specific.")
c.body("These are hypotheses. Each has a shuffled-wiring control and a pre-registered metric.")
c.h1("13. Expected contributions and research vision")
c.body("If experimentally validated, FlyMind-5 could contribute:")
c.li("**Connectome-constrained foundation architecture.** A systematic approach to integrating biological connectivity into modern "
     "sequence modeling.")
c.li("**Hierarchical Population Attention.** A new communication mechanism for distributed neural computation.")
c.li("**Five-brain distributed processing.** A unified framework for parallel specialization and information integration.")
c.li("**Efficient long-context modeling.** An alternative to unrestricted dense self-attention.")
c.li("**Closed-form learning after deployment.** QIRA-2 updates on the device, without gradients or a cloud call.")
c.li("**Multimodal biological computation.** A shared architecture for language, vision, audio and temporal representations.")
c.body("The objective is not to reproduce a biological brain neuron by neuron. It is to discover whether the computational principles "
       "of biological connectivity, distributed processing, recurrent state transitions and hierarchical information exchange can "
       "inspire a fundamentally different class of foundation models. Transformers demonstrated the power of attention. FlyMind "
       "investigates whether intelligence can also emerge from structured communication between specialized computational systems.")
c.bold("Can five interconnected, biologically informed computational systems collectively learn a unified representation of the "
       "world while communicating substantially more efficiently than conventional dense attention architectures? That is the question "
       "FlyMind aims to answer.")


# ------------------------------------------------------------------ appendix additions
c = Cursor(find_p("GPUS=8 bash bench.sh long xl-state-50"))
c.mono([
    "bash scripts/run_topology_seeds.sh        # real vs shuffled wiring, seeds 1234 / 2 / 3",
    "bash scripts/run_g2_cx.sh                 # FlyFormer-2: central-complex mixer",
    "bash scripts/run_g3_mb.sh                 # FlyFormer-2: + mushroom-body memory, GRU",
    "bash scripts/run_g2b_broadcast.sh         # ablation: --cx-write all",
    "python figures/make_proposal_figures.py \\",
    "    deploy/streamlit/assets/popgraph.json figures/proposal_images    # all figures",
])

for p in body.iter(qn("w:p")):                       # headings stay with the text that follows them
    st = p.find(qn("w:pPr") + "/" + qn("w:pStyle")) if p.find(qn("w:pPr")) is not None else None
    if st is not None and st.get(qn("w:val"), "").startswith("Heading"):
        Paragraph(p, None).paragraph_format.keep_with_next = True
doc.save(OUT)
print("saved", OUT)
