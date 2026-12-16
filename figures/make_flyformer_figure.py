"""FlyFormer architecture figure (Transformer-paper style) + LaTeX equation sheet.
Usage: python make_flyformer_figure.py <popgraph.json> <out_dir>
Writes flyformer_architecture.svg, flyformer_equations.png, eq_*.png, flyformer_equations.tex."""
import base64, io, json, math, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["mathtext.fontset"] = "cm"
matplotlib.rcParams["font.family"] = "serif"

G = json.load(open(sys.argv[1], encoding="utf-8"))
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- population roles (from the model code)
CX, MBON, KC, ALPN, DAN = {19, 28, 42, 43, 54}, {26, 56}, {41}, {22, 50, 51}, {18}
ROLE = [("Sensory input (0-9)", "#F4A6A6"), ("Descending output (10-17)", "#8FB8E8"),
        ("Dopamine, DAN (18)", "#F2C14E"), ("Central complex (5)", "#B28DD9"),
        ("Kenyon cells (41)", "#7FCFA0"), ("Mushroom-body output (26, 56)", "#4FA67A"),
        ("Antennal-lobe PN (22, 50, 51)", "#F0A066"), ("Other central brain", "#D3D7DE")]


def role(p):
    if p < 10: return 0
    if p < 18: return 1
    if p in DAN: return 2
    if p in CX: return 3
    if p in KC: return 4
    if p in MBON: return 5
    if p in ALPN: return 6
    return 7


# ---------------------------------------------------------------- LaTeX (mathtext, Computer Modern)
EQS = [
    ("eq_input", r"x^{(0)}_{p,t} = \begin{cases} W^{\mathrm{in}}_p\, E[w_t] & p \in \mathcal{S} \\ 0 & \mathrm{otherwise}\end{cases}",
     r"x^{(0)}_{p,t} = \begin{cases} W^{\mathrm{in}}_p\, E[w_t] & p \in \mathcal{S} \\ 0 & \text{otherwise}\end{cases}",
     "Tokens enter only through the sensory populations S."),
    ("eq_membrane", r"\tilde{x}_{p,t} = \hat{x}_{p,t} + \sum_{s=1}^{S} w_{p,s} \odot \hat{x}_{p,t-s}, \qquad \hat{x} = \mathrm{RMSNorm}_p(x)",
     r"\tilde{x}_{p,t} = \hat{x}_{p,t} + \sum_{s=1}^{S} w_{p,s} \odot \hat{x}_{p,t-s}, \qquad \hat{x} = \mathrm{RMSNorm}_p(x)",
     "Membrane: each population adds a learned weighted sum of its own last S states."),
    ("eq_temporal", r"x_p \leftarrow x_p + W^{O}_p\, \mathrm{softmax}\!\left(\frac{R(q_p)\, R(k_p)^{\top}}{\sqrt{d_h}} + M^{\mathrm{causal}}\right) v_p",
     r"x_p \leftarrow x_p + W^{O}_p\, \operatorname{softmax}\!\left(\frac{R(q_p)\, R(k_p)^{\top}}{\sqrt{d_h}} + M^{\mathrm{causal}}\right) v_p",
     "Temporal attention: one RoPE head per population, over earlier tokens of the same document."),
    ("eq_logits", r"\ell^{h}_{ij,t} = \frac{q^{h}_{i,t} \cdot k^{h}_{j,t}}{\sqrt{d_h}} + B^{h}_{ij} + \left(g^{h} + \tanh m^{h}_{t}\right) \Pi_{ij} + \mathcal{M}_{ij}",
     r"\ell^{h}_{ij,t} = \frac{q^{h}_{i,t} \cdot k^{h}_{j,t}}{\sqrt{d_h}} + B^{h}_{ij} + \left(g^{h} + \tanh m^{h}_{t}\right) \Pi_{ij} + \mathcal{M}_{ij}",
     "Synaptic logits: content + learned anatomy correction B + connectome prior Pi, gated by neuromodulation m_t; M = 0 on real edges, -inf elsewhere."),
    ("eq_mod", r"m_t = \bar{h}_{\mathcal{N},t}\, W^{\mathrm{mod}}, \qquad \mathcal{N} = \{\mathrm{DAN},\ \mathrm{CX}\}",
     r"m_t = \bar{h}_{\mathcal{N},t}\, W^{\mathrm{mod}}, \qquad \mathcal{N} = \{\text{DAN},\ \text{CX}\}",
     "Neuromodulation: the mean state of the modulatory populations sets each head's gain."),
    ("eq_alpha", r"\alpha^{h}_{ij,t} = \mathrm{softmax}_j\!\left(\ell^{h}_{ij,t}\right)\, \sigma_{ij}\left(0.1 + 4.9\, \mathrm{sigmoid}(\rho_{ij})\right)",
     r"\alpha^{h}_{ij,t} = \operatorname{softmax}_j\!\left(\ell^{h}_{ij,t}\right)\, \sigma_{ij}\left(0.1 + 4.9\, \operatorname{sigmoid}(\rho_{ij})\right)",
     "Dale's law: sigma_ij = +1 excitatory or -1 inhibitory; learned synaptic strength in [0.1, 5]."),
    ("eq_synaptic", r"x_{i,t} \leftarrow x_{i,t} + W^{O}_i \left[\, \sum_{j} \alpha^{h}_{ij,t}\, v^{h}_{j,t} \right]_{h=1}^{4}",
     r"x_{i,t} \leftarrow x_{i,t} + W^{O}_i \left[\, \sum_{j} \alpha^{h}_{ij,t}\, v^{h}_{j,t} \right]_{h=1}^{4}",
     "Synaptic attention: each population reads only its real presynaptic partners (4 heads)."),
    ("eq_mlp", r"x_p \leftarrow x_p + W^{2}_p\, \phi\!\left(W^{1}_p\, \mathrm{RMSNorm}_p(x_p)\right)",
     r"x_p \leftarrow x_p + W^{2}_p\, \phi\!\left(W^{1}_p\, \operatorname{RMSNorm}_p(x_p)\right)",
     "Population MLP, private to each population (or a per-population mixture of experts)."),
    ("eq_readout", r"p(w_{t+1} \mid w_{\leq t}) = \mathrm{softmax}\!\left(E^{\top}\, W^{\mathrm{out}}\, [\, x^{(L)}_{p,t} \,]_{p \in \mathcal{D}}\right)",
     r"p(w_{t+1} \mid w_{\le t}) = \operatorname{softmax}\!\left(E^{\top}\, W^{\mathrm{out}}\, [\, x^{(L)}_{p,t} \,]_{p \in \mathcal{D}}\right)",
     "Predictions come only from the descending populations D, through the tied embedding E."),
]


def tex_png(expr, size=22, color="#1f2430"):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${expr}$", fontsize=size, color=color)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.04, format="png")
    plt.close(fig)
    return buf.getvalue()


def png_size(b):
    return int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")


cases_ok = True
pngs = {}
for key, mt, tex, note in EQS:
    expr = mt
    if "cases" in mt:                      # mathtext has no cases env: two-line fallback
        expr = r"x^{(0)}_{p,t} = W^{\mathrm{in}}_p\, E[w_t]\ \ (p \in \mathcal{S}),\qquad x^{(0)}_{p,t} = 0\ \ (p \notin \mathcal{S})"
    pngs[key] = tex_png(expr)
    open(os.path.join(OUT, key + ".png"), "wb").write(pngs[key])

# equation sheet
fig, axes = plt.subplots(len(EQS), 1, figsize=(13, 1.5 * len(EQS)))
for i, ((key, mt, tex, note), ax) in enumerate(zip(EQS, axes)):
    ax.axis("off")
    expr = mt if "cases" not in mt else r"x^{(0)}_{p,t} = W^{\mathrm{in}}_p\, E[w_t]\ \ (p \in \mathcal{S}),\qquad x^{(0)}_{p,t} = 0\ \ (p \notin \mathcal{S})"
    ax.text(0.0, 0.62, f"$({i + 1})\\quad {expr}$", fontsize=19, va="center", color="#1f2430")
    ax.text(0.055, 0.08, note, fontsize=11.5, va="center", color="#5b6372", family="DejaVu Sans")
fig.suptitle("FlyFormer: per-hop equations", fontsize=18, x=0.02, ha="left", fontweight="bold", family="DejaVu Sans")
fig.savefig(os.path.join(OUT, "flyformer_equations.png"), dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

with open(os.path.join(OUT, "flyformer_equations.tex"), "w", encoding="utf-8") as f:
    f.write("% FlyFormer per-hop equations (amsmath). Notation: p,i,j populations; t token; h synaptic head.\n")
    for i, (key, mt, tex, note) in enumerate(EQS):
        f.write(f"% ({i + 1}) {note}\n\\begin{{equation}}\n{tex}\n\\end{{equation}}\n\n")

# ---------------------------------------------------------------- SVG figure
W, H = 1500, 1960 + 40
S = []
a = S.append
FONT = "font-family='Helvetica Neue, Arial, sans-serif'"
INK, QUIET, LINE = "#1f2430", "#5b6372", "#3a4150"


def img(key, x, y, scale):
    b = pngs[key]
    w, h = png_size(b)
    w, h = w * scale, h * scale
    a(f"<image x='{x}' y='{y}' width='{w:.1f}' height='{h:.1f}' href='data:image/png;base64,{base64.b64encode(b).decode()}'/>")
    return h


def box(x, y, w, h, fill, label, sub=None, bold=True, stroke=LINE, size=19):
    a(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='12' fill='{fill}' stroke='{stroke}' stroke-width='1.6'/>")
    cy = y + h / 2 + (size * 0.35 if not sub else -4)
    fw = "font-weight='700'" if bold else ""
    a(f"<text x='{x + w / 2}' y='{cy}' text-anchor='middle' font-size='{size}' {fw} fill='{INK}' {FONT}>{label}</text>")
    if sub:
        a(f"<text x='{x + w / 2}' y='{cy + 22}' text-anchor='middle' font-size='14.5' fill='{QUIET}' {FONT}>{sub}</text>")


def arrow(x1, y1, x2, y2, color=LINE, width=2.2, dash=None, head="ar"):
    d = f" stroke-dasharray='{dash}'" if dash else ""
    a(f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{color}' stroke-width='{width}'{d} marker-end='url(#{head})'/>")


def path(dpath, color=LINE, width=2.2, head="ar", dash=None):
    d = f" stroke-dasharray='{dash}'" if dash else ""
    a(f"<path d='{dpath}' fill='none' stroke='{color}' stroke-width='{width}'{d} marker-end='url(#{head})'/>")


def plus(cx, cy):
    a(f"<circle cx='{cx}' cy='{cy}' r='15' fill='white' stroke='{LINE}' stroke-width='2'/>")
    a(f"<path d='M{cx - 8} {cy}H{cx + 8}M{cx} {cy - 8}V{cy + 8}' stroke='{LINE}' stroke-width='2.4'/>")


def text(x, y, s, size=15, color=INK, anchor="start", bold=False, italic=False):
    fw = " font-weight='700'" if bold else ""
    fs = " font-style='italic'" if italic else ""
    a(f"<text x='{x}' y='{y}' text-anchor='{anchor}' font-size='{size}' fill='{color}' {FONT}{fw}{fs}>{s}</text>")


a(f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}'>")
a("<defs>"
  f"<marker id='ar' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'><path d='M0 0L10 5L0 10z' fill='{LINE}'/></marker>"
  "<marker id='arp' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'><path d='M0 0L10 5L0 10z' fill='#8A5CC2'/></marker>"
  "<marker id='arg' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'><path d='M0 0L10 5L0 10z' fill='#3E8F67'/></marker>"
  "<marker id='are' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='5' markerHeight='5' orient='auto'><path d='M0 0L10 5L0 10z' fill='#3B6FB6'/></marker>"
  "<marker id='ari' viewBox='0 0 10 10' refX='5' refY='5' markerWidth='5' markerHeight='5' orient='auto'><path d='M4 0H6V10H4z' fill='#C0392B'/></marker>"
  "<linearGradient id='bg' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='#FBFCFE'/><stop offset='1' stop-color='#F3F5FA'/></linearGradient>"
  "<filter id='sh' x='-5%' y='-5%' width='110%' height='110%'><feDropShadow dx='0' dy='2' stdDeviation='3' flood-opacity='0.10'/></filter>"
  "</defs>")
a(f"<rect width='{W}' height='{H}' fill='url(#bg)'/>")

text(60, 66, "FlyFormer", 40, bold=True)
text(262, 66, "the fruit-fly connectome as a Transformer's residual stream", 24, QUIET)
text(60, 98, "MaleCNS v1.0 · 166,700 neurons coarse-grained to 64 populations · 521 Dale-signed synaptic pathways · 9 hops · 47M parameters", 16, QUIET)

# ---------- centre column
cx, bw = 750, 440
bx = cx - bw / 2
# output stack
text(cx, 140, "Next-token probabilities", 18, INK, "middle", bold=True)
box(bx + 70, 156, bw - 140, 50, "#D7EFD9", "Softmax")
arrow(cx, 156, cx, 146)
box(bx + 30, 232, bw - 60, 54, "#E3E6F3", "Linear · tied unembedding Eᵀ")
arrow(cx, 232, cx, 208)
box(bx, 312, bw, 66, "#CFE0F6", "Descending readout", "populations 10–17 → d = 512")
arrow(cx, 312, cx, 288)

# FlyBlock frame
fy0, fy1 = 410, 1250
a(f"<rect x='{bx - 40}' y='{fy0}' width='{bw + 80}' height='{fy1 - fy0}' rx='22' fill='#FFFFFF' stroke='{LINE}' stroke-width='2' filter='url(#sh)'/>")
text(bx - 18, fy1 - 52, "9 ×", 42, INK, bold=True)
text(bx - 18, fy1 - 24, "synaptic hops", 15, QUIET)
text(bx - 22, fy0 + 30, "FlyBlock", 18, QUIET, bold=True)
arrow(cx, fy0 + 30, cx, 380)

NORM, MEM, TATT, SATT, MLP = "#F4F1C0", "#D8EFD3", "#FBD9B9", "#F7C9A4", "#C9E5F5"
rx = bx + bw + 10   # residual lane

# group 3: MLP (top)
plus(cx, 455)
arrow(cx, 440, cx, fy0 + 32)
box(bx + 20, 482, bw - 40, 62, MLP, "Population MLP", "private per population · or per-population MoE")
arrow(cx, 482, cx, 472)
box(bx + 80, 560, bw - 160, 40, NORM, "PopNorm", size=16)
arrow(cx, 560, cx, 546)
arrow(cx, 640, cx, 602)
path(f"M{cx} 628H{rx}V455H{cx + 17}")
plus(cx, 655)
# group 2: synaptic attention
box(bx + 10, 685, bw - 20, 100, SATT, "Synaptic attention", "64 × 64 softmax masked to real edges")
text(cx, 770, "Dale sign × strength · DAN / CX neuromodulation", 14, QUIET, "middle")
arrow(cx, 685, cx, 672)
box(bx + 80, 802, bw - 160, 40, NORM, "PopNorm", size=16)
arrow(cx, 802, cx, 787)
arrow(cx, 880, cx, 844)
path(f"M{cx} 868H{rx}V655H{cx + 17}")
plus(cx, 895)
# group 1: membrane + temporal attention
box(bx + 20, 925, bw - 40, 66, TATT, "Temporal attention", "1 RoPE head per population · causal")
arrow(cx, 925, cx, 912)
box(bx + 20, 1010, bw - 40, 62, MEM, "Membrane integration", "learned sum over each population's last S tokens")
arrow(cx, 1010, cx, 993)
box(bx + 80, 1090, bw - 160, 40, NORM, "PopNorm", size=16)
arrow(cx, 1090, cx, 1074)
arrow(cx, 1215, cx, 1132)
path(f"M{cx} 1170H{rx}V895H{cx + 17}")
arrow(cx, 1270, cx, 1217)

# brain-state grid (residual stream)
gy, cell, gap = 1300, 26, 5
gw = 8 * cell + 7 * gap
gx = cx - gw / 2
a(f"<rect x='{gx - 60}' y='{gy - 16}' width='{gw + 120}' height='{gw + 110}' rx='16' fill='#FFFFFF' stroke='{LINE}' stroke-width='1.6' filter='url(#sh)'/>")
for p in range(64):
    r_, c_ = divmod(p, 8)
    col = ROLE[role(p)][1]
    a(f"<rect x='{gx + c_ * (cell + gap)}' y='{gy + r_ * (cell + gap)}' width='{cell}' height='{cell}' rx='5' fill='{col}' stroke='#ffffff' stroke-width='1'/>")
text(cx, gy + gw + 34, "Brain state = residual stream", 18, INK, "middle", bold=True)
text(cx, gy + gw + 58, "64 populations × 48 dims per token · [64, B, T, 48]", 14.5, QUIET, "middle")

box(bx + 20, 1660, bw - 40, 62, "#F6D3D9", "Sensory projection", "token → populations 0–9 only")
arrow(cx, 1660, cx, gy + gw + 96)
box(bx + 60, 1748, bw - 120, 56, "#F6D3D9", "Token embedding E", "d = 512 · SmolLM2 49k vocabulary", size=17)
arrow(cx, 1748, cx, 1724)
text(cx, 1856, "Input tokens", 18, INK, "middle", bold=True)
arrow(cx, 1836, cx, 1806)

# ---------- left panels: FlyFormer-2 additions
lx, lw = 40, 400


def panel(x, y, w, h, title, sub):
    a(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='18' fill='#FFFFFF' stroke='#C9CEDA' stroke-width='1.4' filter='url(#sh)'/>")
    text(x + 22, y + 34, title, 19, INK, bold=True)
    text(x + 22, y + 58, sub, 14, QUIET)


panel(lx, 440, lw, 330, "Central-complex mixer", "FlyFormer-2 · after hops 2, 4, 6")
ccx, ccy, R = lx + 200, 620, 70
ids = [19, 28, 42, 43, 54]
pts = [(ccx + R * math.cos(-math.pi / 2 + 2 * math.pi * k / 5), ccy + R * math.sin(-math.pi / 2 + 2 * math.pi * k / 5)) for k in range(5)]
for i in range(5):
    for j in range(i + 1, 5):
        a(f"<line x1='{pts[i][0]:.1f}' y1='{pts[i][1]:.1f}' x2='{pts[j][0]:.1f}' y2='{pts[j][1]:.1f}' stroke='#B28DD9' stroke-width='1.2' opacity='0.6'/>")
for (px_, py_), pid in zip(pts, ids):
    a(f"<circle cx='{px_:.1f}' cy='{py_:.1f}' r='17' fill='#B28DD9' stroke='white' stroke-width='2'/>")
    text(px_, py_ + 5, str(pid), 13, "#ffffff", "middle", bold=True)
text(lx + 22, 726, "5 CX populations attend over all earlier tokens,", 14, QUIET)
text(lx + 22, 746, "then write back only to themselves (zero-init).", 14, QUIET)
path(f"M{lx + lw} 615H{bx - 44}", "#8A5CC2", 2, "arp", "6 5")

panel(lx, 800, lw, 400, "Mushroom-body memory", "FlyFormer-2 · after hops 1, 4")
# ALPN -> KC -> MBON pictogram
ay = 900
for k in range(3):
    a(f"<circle cx='{lx + 70}' cy='{ay + 40 + k * 46}' r='14' fill='#F0A066' stroke='white' stroke-width='2'/>")
text(lx + 70, ay + 20, "ALPN", 13, QUIET, "middle", bold=True)
import random
random.seed(7)
kx0, ky0 = lx + 135, ay + 22
active = {3, 11, 22, 30}
for k in range(36):
    r_, c_ = divmod(k, 6)
    on = k in active
    a(f"<circle cx='{kx0 + c_ * 22}' cy='{ky0 + r_ * 22}' r='7' fill='{'#2E9E63' if on else '#CFEBDC'}' stroke='{'#1D6E44' if on else 'none'}' stroke-width='1.4'/>")
text(kx0 + 55, ay + 6, "Kenyon cells", 13, QUIET, "middle", bold=True)
text(kx0 + 55, ky0 + 6 * 22 + 8, "5% active keys", 12.5, QUIET, "middle")
for k in range(2):
    a(f"<circle cx='{lx + 340}' cy='{ay + 62 + k * 50}' r='16' fill='#4FA67A' stroke='white' stroke-width='2'/>")
text(lx + 340, ay + 30, "MBON", 13, QUIET, "middle", bold=True)
for k in range(3):
    for t in (1, 3, 5):
        a(f"<line x1='{lx + 84}' y1='{ay + 40 + k * 46}' x2='{kx0 - 9}' y2='{ky0 + t * 22}' stroke='#F0A066' stroke-width='1' opacity='0.5'/>")
for k in range(2):
    for t in (0, 2, 4):
        a(f"<line x1='{kx0 + 5 * 22 + 9}' y1='{ky0 + t * 22}' x2='{lx + 324}' y2='{ay + 62 + k * 50}' stroke='#4FA67A' stroke-width='1' opacity='0.6'/>")
a(f"<circle cx='{lx + 290}' cy='{ay + 175}' r='15' fill='#F2C14E' stroke='white' stroke-width='2'/>")
text(lx + 290, ay + 180, "DA", 11.5, "#5a4500", "middle", bold=True)
path(f"M{lx + 290} {ay + 159}C{lx + 290} {ay + 120} {lx + 280} {ay + 100} {lx + 268} {ay + 88}", "#C79A1E", 1.8, "ar", "4 3")
text(lx + 22, ay + 222, "Dopamine sets how strongly each token is written;", 14, QUIET)
text(lx + 22, ay + 242, "MBONs read a decaying fast-weight memory.", 14, QUIET)
text(lx + 22, ay + 270, "Both FlyFormer-2 modules start as exact no-ops.", 14, INK, italic=True)
path(f"M{lx + lw} 980H{bx - 44}", "#3E8F67", 2, "arg", "6 5")

# ---------- right panel: real connectome mask
px0, pw_ = 1050, 410
panel(px0, 440, pw_, 560, "Synaptic attention, up close", "the real 64 × 64 population wiring (MaleCNS v1.0)")
cs = 5
mx, my = px0 + 62, 530
A = {}
for s_, d_, w_, sg in G["edges"]:
    A[(d_, s_)] = (w_, sg)
a(f"<rect x='{mx}' y='{my}' width='{64 * cs}' height='{64 * cs}' fill='#FAFBFD' stroke='#C9CEDA'/>")
wmax = max(w for w, _ in A.values()) or 1
for (d_, s_), (w_, sg) in A.items():
    op = 0.25 + 0.75 * math.sqrt(w_ / wmax)
    col = "#3B6FB6" if sg >= 0 else "#C0392B"
    a(f"<rect x='{mx + s_ * cs}' y='{my + d_ * cs}' width='{cs}' height='{cs}' fill='{col}' opacity='{op:.2f}'/>")
for p in range(64):
    col = ROLE[role(p)][1]
    a(f"<rect x='{mx + p * cs}' y='{my - 9}' width='{cs}' height='6' fill='{col}'/>")
    a(f"<rect x='{mx - 9}' y='{my + p * cs}' width='6' height='{cs}' fill='{col}'/>")
text(mx + 32 * cs, my - 16, "source population (presynaptic) →", 13, QUIET, "middle")
a(f"<text x='{mx - 18}' y='{my + 32 * cs}' transform='rotate(-90 {mx - 18} {my + 32 * cs})' text-anchor='middle' font-size='13' fill='{QUIET}' {FONT}>target population →</text>")
ly = my + 64 * cs + 30
a(f"<rect x='{mx}' y='{ly - 11}' width='12' height='12' fill='#3B6FB6'/>")
text(mx + 18, ly, "excitatory · 348 edges", 13.5, INK)
a(f"<rect x='{mx + 175}' y='{ly - 11}' width='12' height='12' fill='#C0392B'/>")
text(mx + 193, ly, "inhibitory · 173 edges", 13.5, INK)
text(px0 + 22, ly + 30, "Only 521 of 4,096 pairs (12.7%) may exchange", 14, QUIET)
text(px0 + 22, ly + 50, "information; every other logit is masked to −∞.", 14, QUIET)
path(f"M{px0} 735H{bx + bw + 44}", "#B5653A", 2, "ar", "6 5")

# equations panel (true LaTeX typesetting, Computer Modern)
panel(px0, 1030, pw_, 300, "Per-token synaptic update", "typeset from the model code")
yy = 1105
for key in ("eq_logits", "eq_alpha", "eq_synaptic"):
    b = pngs[key]
    w0, h0 = png_size(b)
    sc = min((pw_ - 44) / w0, 0.30)
    yy += img(key, px0 + 22, yy, sc) + 22

# legend
panel(px0, 1360, pw_, 330, "Population roles", "colours used in the grid and along the matrix axes")
for i, (lab, col) in enumerate(ROLE):
    yv = 1440 + i * 30
    a(f"<rect x='{px0 + 24}' y='{yv - 14}' width='18' height='18' rx='4' fill='{col}'/>")
    text(px0 + 54, yv, lab, 15, INK)

# shapes panel (left bottom)
panel(lx, 1230, lw, 300, "Model at a glance", "preset s-flyformer-1")
rows = [("Populations × width", "64 × 48"), ("Synaptic edges", "521 (173 inhibitory)"), ("Hops (layers)", "9"),
        ("Temporal heads", "1 per population, RoPE"), ("Synaptic heads", "4"), ("Embedding width", "512"),
        ("Parameters", "47.2M  (FlyFormer-2: 51.6M)")]
for i, (k, v) in enumerate(rows):
    yv = 1312 + i * 29
    text(lx + 24, yv, k, 15, QUIET)
    text(lx + lw - 24, yv, v, 15, INK, "end", bold=True)

text(60, H - 40, "Figure: FlyFormer architecture. Data flows bottom to top. Pre-norm residual sublayers as in a Transformer, but every token's state is a 64-population fly brain and cross-population mixing is restricted to the real connectome.", 14, QUIET)
a("</svg>")
open(os.path.join(OUT, "flyformer_architecture.svg"), "w", encoding="utf-8").write("\n".join(S))
print("ok", len(G["edges"]), sum(1 for e in G["edges"] if e[3] < 0))
