"""Equation and table images for the FlyFormer section of the FlyMind-5 proposal.
Usage: python make_doc_equations.py <out_dir>
Every equation image has the same canvas width, so they appear at the same scale in the doc,
with the equation centred and its number right-aligned, as in LaTeX."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["mathtext.fontset"] = "cm"
matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.serif"] = ["cmr10", "DejaVu Serif"]
matplotlib.rcParams["axes.formatter.use_mathtext"] = True

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
INK = "#1f2430"
W_IN, DPI, FS = 6.5, 220, 13
LINE_IN = 0.52          # height per equation line

EQ = {
    1: r"x^{(0)}_{p,t} = W^{\mathrm{in}}_p\, E[w_t]\ \ \mathrm{if}\ p \in \mathcal{S},\qquad x^{(0)}_{p,t} = 0\ \ \mathrm{otherwise}",
    2: r"\tilde{x}_{p,t} = \hat{x}_{p,t} + \sum_{s=1}^{3} w_{p,s} \odot \hat{x}_{p,t-s}, \qquad \hat{x} = \mathrm{RMSNorm}_p(x)",
    3: r"x_p \leftarrow x_p + W^{O}_p\, \mathrm{softmax}\!\left(\frac{R(q_p)\, R(k_p)^{\top}}{\sqrt{d_h}} + M^{\mathrm{causal}}\right) v_p",
    4: r"\ell^{h}_{ij,t} = \frac{q^{h}_{i,t} \cdot k^{h}_{j,t}}{\sqrt{d_h}} + B^{h}_{ij} + \left(g^{h} + \tanh\, m^{h}_{t}\right) \Pi_{ij} + \mathcal{M}_{ij}",
    5: r"m_t = \bar{h}_{\mathcal{N},t}\, W^{\mathrm{mod}}, \qquad \mathcal{N} = \{\mathrm{DAN},\ \mathrm{CX}\}",
    6: r"\alpha^{h}_{ij,t} = \mathrm{softmax}_j\!\left(\ell^{h}_{ij,t}\right)\, \sigma_{ij}\left(0.1 + 4.9\, \mathrm{sigmoid}(\rho_{ij})\right)",
    7: r"x_{i,t} \leftarrow x_{i,t} + W^{O}_i \left[\, \sum_{j} \alpha^{h}_{ij,t}\, v^{h}_{j,t} \right]_{h=1}^{4}",
    8: r"x_p \leftarrow x_p + W^{2}_p\, \phi\!\left(W^{1}_p\, \mathrm{RMSNorm}_p(x_p)\right), \qquad \phi(u) = \mathrm{ReLU}(u)^2",
    9: r"p(w_{t+1} \mid w_{\leq t}) = \mathrm{softmax}\!\left(E^{\top}\, W^{\mathrm{out}}\, [\, x^{(L)}_{p,t} \,]_{p \in \mathcal{D}}\right)",
    # FlyFormer-2, central-complex mixer (CXMixer, src/flymind.py)
    10: r"u_t = W^{\mathrm{up}}\, \mathrm{LN}\!\left([\,x_{p,t}\,]_{p \in \mathcal{C}}\right)",
    11: r"u_t \leftarrow u_t + W^{O}\, \mathrm{MHA}_{8}^{\mathrm{causal}}\!\left(R(q),\, R(k),\, v\right)_t, \qquad q, k, v = W^{QKV} u",
    12: r"x_{p,t} \leftarrow x_{p,t} + \left[\, W^{\mathrm{down}} u_t \,\right]_p \quad p \in \mathcal{C}, \qquad W^{\mathrm{down}} = 0\ \mathrm{at\ init}",
    # FlyFormer-2, mushroom-body memory (MBMemory, src/flymind.py)
    13: r"z_t = \mathrm{LN}\!\left([\,x_{p,t}\,]_{p \in \mathcal{K} \cup \mathcal{O}}\right), \qquad v_t = W^{V} z_t",
    14: r"k^{h}_t = \frac{\mathrm{top}_{5\%}\!\left(\mathrm{ReLU}(W^{K,h} z^{\mathcal{K}}_t)\right)}{\Vert \cdot \Vert}, \qquad \beta^{h}_t = \mathrm{sigmoid}\!\left(W^{\beta,h} x_{\mathrm{DAN},t}\right)",
    15: r"y^{h}_t = \sum_{s < t} \left(\gamma^{h}\right)^{t-s}\, \beta^{h}_s\, \left(k^{h}_t \cdot k^{h}_s\right)\, v^{h}_s",
    16: r"x_{p,t} \leftarrow x_{p,t} + \left[\, W^{\mathrm{out}} y_t \,\right]_p \quad p \in \mathcal{O}, \qquad W^{\mathrm{out}} = 0\ \mathrm{at\ init}",
}


def eq_image(name, nums, note=None):
    h = LINE_IN * len(nums) + (0.32 if note else 0.08)
    fig = plt.figure(figsize=(W_IN, h))
    for i, n in enumerate(nums):
        y = 1 - (i + 0.5) * LINE_IN / h
        fig.text(0.5, y, f"${EQ[n]}$", fontsize=FS, color=INK, ha="center", va="center")
        fig.text(0.985, y, f"$({n})$", fontsize=FS, color=INK, ha="right", va="center")
    if note:
        fig.text(0.5, 0.12 / h, note, fontsize=9.5, color="#5b6372", ha="center", va="center", style="italic")
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=DPI, facecolor="white")
    plt.close(fig)


eq_image("eq_io", [1, 9])
eq_image("eq_step1_membrane", [2])
eq_image("eq_step2_temporal", [3])
eq_image("eq_step3_synaptic", [4, 5, 6, 7])
eq_image("eq_step4_mlp", [8])
eq_image("eq_cx_mixer", [10, 11, 12],
         note=r"$\mathcal{C}$: the 5 central-complex populations; width 512. The broadcast ablation writes $W^{\mathrm{down}}u_t$ to all 64 populations.")
eq_image("eq_mb_memory", [13, 14, 15, 16],
         note=r"$\mathcal{K}$: Kenyon cells, $\mathcal{O}$: mushroom-body output populations; 4 heads, 4,096 keys, $\gamma = \mathrm{sigmoid}(\cdot)$, init. $\approx 0.95$.")

# ---------------------------------------------------------------- results table, booktabs style
ROWS = [
    ("FlyFormer", "10M", "2.151", "2.100", "+2.4%"),
    ("FlyFormer, MoE population MLP", "10M", "2.130", "2.100", "+1.4%"),
    ("FlyFormer", "300M", "1.805", "1.694", "+6.5%"),
    ("FlyFormer-2, mushroom-body memory$^{\\dagger}$", "10M", r"$-0.18\%$ vs FlyFormer", "", "all 3 seeds"),
    ("FlyFormer-2, CX broadcast to all pops$^{\\dagger}$", "10M", "2.190", "", "= shuffled wiring"),
]
HEAD = ("Model", "Tokens", "FlyFormer", "Transformer", "Gap")
COLS = [0.02, 0.50, 0.61, 0.80, 0.99]
ALIGN = ["left", "left", "left", "left", "right"]
row_h = 0.30
h = row_h * (len(ROWS) + 1) + 0.85
fig = plt.figure(figsize=(W_IN, h))
Y = lambda r: 1 - (0.32 + row_h * (r + 0.5)) / h          # r = 0 is the header
hl = lambda yin, lw: fig.add_artist(plt.Line2D([0.02, 0.99], [1 - yin / h] * 2, color=INK, lw=lw))
fig.text(0.02, 1 - 0.14 / h, "Table 1. FineWeb held-out bits per byte (lower is better).",
         fontsize=10.5, color=INK, ha="left", va="center")
hl(0.28, 1.2)
for c, (x, a) in enumerate(zip(COLS, ALIGN)):
    fig.text(x, Y(0), HEAD[c], fontsize=11, color=INK, ha=a, va="center", weight="bold")
hl(0.32 + row_h, 0.6)
for r, row in enumerate(ROWS, start=1):
    for c, (x, a) in enumerate(zip(COLS, ALIGN)):
        fig.text(x, Y(r), row[c], fontsize=11, color=INK, ha=a, va="center")
hl(0.32 + row_h * (len(ROWS) + 1), 1.2)
fig.text(0.02, 1 - (0.32 + row_h * (len(ROWS) + 1) + 0.28) / h,
         "Seed 1234 from the Track A and 300M-token logs; matched transformer = 5 layers, 46.2M / 98.8M params.\n"
         "$^{\\dagger}$3-seed results quoted from Evidence so far.",
         fontsize=8.5, color="#5b6372", ha="left", va="center")
fig.savefig(os.path.join(OUT, "table_results.png"), dpi=DPI, facecolor="white")
plt.close(fig)
print("ok")
