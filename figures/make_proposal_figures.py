"""Figures and equation images for docs/FlyMind-5_Proposal.docx.
Usage: python make_proposal_figures.py <popgraph.json> <out_dir>
Everything drawn from data is computed here: the 5-brain partition (greedy modularity on the
64-population graph), the inter-brain routing prior, and the scale-gap chart (numbers from the
Track A and 300M-token logs, seed 1234)."""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from networkx.algorithms import community as nxc

matplotlib.rcParams["mathtext.fontset"] = "dejavusans"
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]

G = json.load(open(sys.argv[1], encoding="utf-8"))
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)

INK, QUIET, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
BLUE_LIGHT, BLUE_DARK = "#84b9f3", "#1b64be"
BCOL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]     # categorical slots 1-5, fixed order
W_IN, DPI = 6.27, 220                                               # A4 text width at 1 in margins


def tint(hexc, a=0.14):
    r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(int(255 - a * (255 - v)) for v in (r, g, b))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=DPI, facecolor="white")
    plt.close(fig)


def canvas(h, xmax=100.0):
    fig = plt.figure(figsize=(W_IN, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, xmax * h / W_IN)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title=None, lines=(), fc="white", ec=AXIS, lw=1.0, tsize=8.5, lsize=7.2, tcolor=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw))
    n = len(lines) + (1 if title else 0)
    step = 3.0
    y0 = y + h / 2 + step * (n - 1) / 2
    if title:
        ax.text(x + w / 2, y0, title, ha="center", va="center", fontsize=tsize, color=tcolor, weight="bold")
        y0 -= step
    for ln in lines:
        ax.text(x + w / 2, y0, ln, ha="center", va="center", fontsize=lsize, color=QUIET)
        y0 -= step


def arrow(ax, p, q, both=False, color=QUIET, lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=8, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0))


# ================================================================ 5-brain partition from the wiring
P, E = G["pops"], G["edges"]                 # edge = [pre, post, weight, dale]
U = nx.Graph()
U.add_nodes_from(range(64))
for a, b, w, d in E:
    if a != b:
        U.add_edge(a, b, weight=U.get_edge_data(a, b, {"weight": 0})["weight"] + w)
comms = nxc.greedy_modularity_communities(U, weight="weight", cutoff=5, best_n=5)
Q = nxc.modularity(U, comms, weight="weight")


def sig(c):                                    # identify each community by its anatomy
    sup = {}
    for p in c:
        for k, n in P[p]["lab"].get("superclass", []):
            sup[k] = sup.get(k, 0) + n
    return sup


def name_of(c):
    s = sig(c)
    if s.get("ol_intrinsic", 0) > 0.5 * sum(s.values()):
        return 0
    if 41 in c:                                # Kenyon cells: the central learning/navigation brain
        return 2
    if s.get("vnc_sensory", 0) > 2000:
        return 1
    if s.get("descending_neuron", 0) > 300:
        return 3
    return 4


NAMES = ["Visual", "Sensorimotor", "Central", "Premotor", "Hub"]
SUB = ["optic lobe", "VNC sensory + intrinsic", "CX + mushroom body + AL", "descending + ascending", "central-brain intrinsic"]
brains = [None] * 5
for c in comms:
    brains[name_of(c)] = sorted(c)
assert all(b is not None for b in brains), "partition naming failed"
of = {p: i for i, b in enumerate(brains) for p in b}
Wm = np.zeros((64, 64))                        # [post, pre]
for a, b, w, d in E:
    Wm[b, a] = w
R = np.zeros((5, 5))                           # R[b, c]: share of brain b's input that comes from brain c
for b in range(5):
    for c in range(5):
        R[b, c] = Wm[np.ix_(brains[b], brains[c])].sum()
R = R / R.sum(1, keepdims=True)
info = {"modularity": round(Q, 3), "brains": [
    {"name": NAMES[i], "anatomy": SUB[i], "pops": brains[i], "n_pops": len(brains[i]),
     "neurons": int(sum(P[p]["n"] for p in brains[i])),
     "sensory": sum(1 for p in brains[i] if p < 10), "descending": sum(1 for p in brains[i] if 10 <= p < 18)}
    for i in range(5)], "routing_prior": np.round(R, 3).tolist(),
    "within_brain_share": round(float(sum(Wm[np.ix_(b, b)].sum() for b in brains) / Wm.sum()), 3)}
json.dump(info, open(os.path.join(OUT, "partition.json"), "w"), indent=1)

fig = plt.figure(figsize=(W_IN, 3.55))
ax = fig.add_axes([0.13, 0.05, 0.47, 0.83])
order = [p for b in brains for p in b]
M = Wm[np.ix_(order, order)]
ax.imshow(np.where(M > 0, M, np.nan), cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#0e3d7e"]),
          vmin=0, vmax=np.percentile(M[M > 0], 97), interpolation="nearest")
s = 0
for i, b in enumerate(brains):
    n = len(b)
    ax.add_patch(Rectangle((s - 0.5, s - 0.5), n, n, fill=False, ec=BCOL[i], lw=2))
    ax.text(-2.0, s + n / 2 - 0.5, NAMES[i], ha="right", va="center", fontsize=7.5, color=INK)
    ax.add_patch(Rectangle((-1.6, s - 0.3), 0.9, n - 0.4, fc=BCOL[i], ec="none", clip_on=False))
    s += n
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_color(AXIS)
ax.set_title("64 populations, sorted by brain", fontsize=8.5, color=INK, loc="left", pad=6)
ax.set_xlabel("presynaptic population", fontsize=7.5, color=QUIET, labelpad=4)
ax2 = fig.add_axes([0.72, 0.2, 0.26, 0.26 * W_IN / 3.55])
ax2.imshow(R, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#1b64be"]), vmin=0, vmax=1)
for b in range(5):
    for c in range(5):
        ax2.text(c, b, f"{R[b, c]:.2f}", ha="center", va="center", fontsize=6.8, color="white" if R[b, c] > 0.5 else INK)
ax2.set_xticks(range(5)); ax2.set_yticks(range(5))
ax2.set_xticklabels([n[:3] for n in NAMES], fontsize=7, color=QUIET)
ax2.set_yticklabels(NAMES, fontsize=7, color=QUIET)
ax2.tick_params(length=0)
for sp in ax2.spines.values():
    sp.set_color(AXIS)
ax2.set_title("Routing prior: share of input\nto brain (row) from brain (column)", fontsize=8.5, color=INK, loc="left", pad=6)
save(fig, "fig_partition")

# ================================================================ FlyMind-5 architecture
fig, ax = canvas(5.0)
box(ax, 22, 72.5, 56, 6, "Tokens  →  embedding E  (d = 512)", tsize=8.5)
box(ax, 14, 62.5, 72, 6.5, "Sensory projection", ["written only into the 10 sensory populations"])
arrow(ax, (50, 72.5), (50, 69))
bw, gap, x0 = 16.8, 2.0, 2.0
ANAT = ["optic lobe", "VNC sensory, intrinsic", "CX, mushroom body, AL", "descending, ascending", "central-brain intrinsic"]
for i in range(5):
    x = x0 + i * (bw + gap)
    b = info["brains"][i]
    box(ax, x, 39.5, bw, 17.5, NAMES[i], [ANAT[i], f"{b['n_pops']} populations", f"{b['neurons']:,} neurons", "state-space + window"],
        fc=tint(BCOL[i]), ec=BCOL[i], lw=1.4, lsize=6.4)
    arrow(ax, (x + bw / 2, 62.5), (x + bw / 2, 57))
    arrow(ax, (x + bw / 2, 39.5), (x + bw / 2, 34.5), both=True)
box(ax, x0, 20.5, 92, 14, "Hierarchical Population Attention (HPA)",
    ["each brain pools its states into dyadic summaries  z[b, ℓ, k]  (about 2N per brain)",
     r"token t reads  5 · $\log_2 t$  summaries through a 5 × 5 router with bias  R[b, c] + λ[ℓ]",
     "gated residual write back into every brain (gate γ starts at 0)"],
    fc=tint(BLUE, 0.10), ec=BLUE, lw=1.6, lsize=7.0)
ax.plot([96, 96], [20.5, 57], color=QUIET, lw=1.0)
ax.plot([95, 96], [20.5, 20.5], color=QUIET, lw=1.0)
ax.plot([95, 96], [57, 57], color=QUIET, lw=1.0)
ax.text(96.8, 38.7, "× L layers", fontsize=8.5, color=INK, rotation=90, va="center", ha="left", weight="bold")
box(ax, x0, 3, 44, 11.5, "Readout with QIRA-2",
    ["8 descending populations → tied embedding", "per-brain halting, ridge transport maps", "closed-form heads, updated on device"])
box(ax, x0 + 48, 3, 44, 11.5, "Outputs",
    ["next token", "ICD-10 codes with evidence spans", "in-silico lesion maps"])
arrow(ax, (25, 20.5), (25, 14.5))
arrow(ax, (46, 8.75), (50, 8.75))
save(fig, "fig_architecture")

# ================================================================ HPA dyadic summaries
fig, ax = canvas(3.3)
N, T, WIN = 16, 13, 4
cw, x0, y0, rh = 5.0, 12.0, 7.5, 5.6
digits = [(3, 0), (2, 2), (0, 12)]             # 13 = 1101b -> blocks [0,8), [8,12), [12,13)
for lvl in range(5):
    y = y0 + (lvl + 1) * (rh + 1.2)
    ax.text(x0 - 1.5, y + rh / 2, f"level {lvl}", ha="right", va="center", fontsize=7.5, color=QUIET)
    for k in range(N >> lvl):
        xs = x0 + k * (1 << lvl) * cw
        sel = (lvl, k) in digits
        done = (k + 1) * (1 << lvl) <= T
        ax.add_patch(Rectangle((xs + 0.25, y), (1 << lvl) * cw - 0.5, rh, fc=BLUE if sel else ("#efefef" if done else "white"),
                               ec=BLUE if sel else AXIS, lw=0.8))
        if sel:
            ax.text(xs + (1 << lvl) * cw / 2, y + rh / 2, f"z[b, {lvl}, {k}]" if lvl else f"z[b,\n{lvl}, {k}]", ha="center", va="center",
                    fontsize=7.5 if lvl else 5.6, color="white", weight="bold", linespacing=1.0)
for t in range(N):                              # token row
    xs = x0 + t * cw
    isq = t == T
    ax.add_patch(Rectangle((xs + 0.25, y0), cw - 0.5, rh, fc=INK if isq else ("white" if t < T else "#f6f6f6"),
                           ec=ORANGE if T - WIN <= t < T else AXIS, lw=1.8 if T - WIN <= t < T else 0.8))
    ax.text(xs + cw / 2, y0 + rh / 2, str(t), ha="center", va="center", fontsize=7.5,
            color="white" if isq else (INK if t < T else "#aaaaaa"))
ax.text(x0 - 1.5, y0 + rh / 2, "tokens", ha="right", va="center", fontsize=7.5, color=QUIET)
ax.text(x0, 3.0, "blue = summaries read by token 13     orange outline = local window (w = 4)     grey = complete, not read     white = future",
        fontsize=6.9, color=QUIET, va="center")
save(fig, "fig_hpa_dyadic")

# ================================================================ QIRA-2
fig, ax = canvas(3.5)
L, halt = 8, [2, 3, 8, 5, 6]                    # illustrative halting layers
gx, gy, cs = 15.0, 11.0, 4.6
ax.text(gx - 12, 53, "Per-brain halting on an easy token (illustrative)", fontsize=8.5, color=INK, weight="bold")
for r in range(5):
    y = gy + (4 - r) * (cs + 2.2)
    ax.text(gx - 1.2, y + cs / 2, NAMES[r], ha="right", va="center", fontsize=7.3, color=INK)
    for l in range(L):
        run = l < halt[r]
        ax.add_patch(Rectangle((gx + l * cs + 0.3, y), cs - 0.6, cs, fc=BCOL[r] if run else "white", ec=BCOL[r] if run else AXIS,
                               lw=0.8, ls="-" if run else (0, (2, 2))))
    if halt[r] < L:
        xa, xb = gx + halt[r] * cs + 0.3, gx + L * cs + 0.6
        arrow(ax, (xa, y + cs / 2), (xb, y + cs / 2), color=INK, lw=0.9)
        ax.text(xb + 1.2, y + cs / 2, "T", fontsize=7.5, color=INK, ha="left", va="center", style="italic")
for l in range(L):
    ax.text(gx + l * cs + cs / 2, gy - 2.2, str(l + 1), ha="center", va="center", fontsize=6.8, color=QUIET)
ax.text(gx + L * cs / 2, gy - 5.6, "layer", ha="center", va="center", fontsize=7.3, color=QUIET)
ax.text(gx - 12, 1.6, "filled = computed    dashed = skipped    T = ridge transport map", fontsize=6.8, color=QUIET)
rx = 60.0
ax.text(rx, 53, "Closed-form learning on the device", fontsize=8.5, color=INK, weight="bold")
box(ax, rx, 40.5, 38, 8, "Frozen features h", ["final state of the descending populations"])
box(ax, rx, 28, 38, 8, r"Ridge head  $W = A^{-1}B$", ["suggests ICD-10 codes with evidence spans"])
box(ax, rx, 15.5, 38, 8, "Clinician accepts or corrects", ["label y; also the dopamine write signal"])
box(ax, rx, 3, 38, 8, r"Rank-1 update of $A^{-1}$ and $W$", [r"$O(d^2)$ per note, no gradients, no cloud"], fc=tint(BLUE, 0.10), ec=BLUE, lw=1.4)
for ya, yb in ((40.5, 36), (28, 23.5), (15.5, 11)):
    arrow(ax, (rx + 19, ya), (rx + 19, yb))
ax.add_patch(FancyArrowPatch((rx, 7), (rx, 32), connectionstyle="arc3,rad=-0.55", arrowstyle="-|>", mutation_scale=8, lw=1.0, color=BLUE))
save(fig, "fig_qira2")

# ================================================================ complexity (derived from the construction)
fig = plt.figure(figsize=(W_IN, 2.9))
ax = fig.add_axes([0.11, 0.17, 0.72, 0.74])
Ns = np.array([2 ** k for k in range(8, 16)])
Wd = 64
tr, hp = Ns.astype(float), 5 * (Wd + 5 * np.log2(Ns))     # all five brains together
ax.plot(Ns, tr, color=ORANGE, lw=2, marker="o", ms=4)
ax.plot(Ns, hp, color=BLUE, lw=2, marker="o", ms=4)
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks(Ns); ax.set_xticklabels([f"{n // 1024}k" if n >= 1024 else str(n) for n in Ns], fontsize=7.5, color=QUIET)
ax.tick_params(axis="y", labelsize=7.5, labelcolor=QUIET, length=0); ax.tick_params(axis="x", length=0)
ax.minorticks_off()
ax.grid(axis="y", color=GRID, lw=0.6)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.set_xlabel("context length N (tokens)", fontsize=8, color=QUIET)
ax.set_ylabel("keys read per token, per layer", fontsize=8, color=QUIET); ax.set_ylim(150, 60000)
ax.text(Ns[-1] * 1.12, tr[-1], "Transformer\nN", fontsize=8, color=INK, va="center")
ax.text(Ns[-1] * 1.12, hp[-1], "FlyMind-5 HPA\n" + r"5 × (w + 5 $\log_2 N$)", fontsize=8, color=INK, va="center")
i8 = list(Ns).index(8192)
ax.annotate(f"8k context: {int(tr[i8]):,} vs {int(hp[i8])} keys ({tr[i8] / hp[i8]:.0f}× fewer)", xy=(8192, hp[i8]), xytext=(1300, 250),
            fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8))
ax.set_title("Derived from the construction with w = 64, all five brains; not yet measured", fontsize=8, color=QUIET, loc="left", pad=6)
save(fig, "fig_complexity")

# ================================================================ scale gap (seed 1234, local logs)
ff10 = {"FineWeb": 2.1511, "Dolma": 2.2625, "PMC": 2.0015, "Sangraha (Hindi)": 1.4053}
tr10 = {"FineWeb": 2.1000, "Dolma": 2.1985, "PMC": 1.9130, "Sangraha (Hindi)": 1.3450}
ff300 = {"FineWeb": 1.8046, "Dolma": 1.9256, "PMC": 1.4471, "Sangraha (Hindi)": 1.0546}
tr300 = {"FineWeb": 1.6943, "Dolma": 1.8299, "PMC": 1.3388, "Sangraha (Hindi)": 0.9443}
gap = {"10M": {k: 100 * (ff10[k] / tr10[k] - 1) for k in ff10}, "300M": {k: 100 * (ff300[k] / tr300[k] - 1) for k in ff300}}
json.dump(gap, open(os.path.join(OUT, "scale_gap.json"), "w"), indent=1)
fig = plt.figure(figsize=(W_IN, 2.7))
ax = fig.add_axes([0.09, 0.13, 0.89, 0.72])
keys = list(ff10)
bwid = 0.34
for j, (lab, col) in enumerate((("10M", BLUE_LIGHT), ("300M", BLUE_DARK))):
    xs = np.arange(4) + (j - 0.5) * (bwid + 0.03)
    vals = [gap[lab][k] for k in keys]
    ax.bar(xs, vals, bwid, color=col, label=f"{lab} training tokens")
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.25, f"+{v:.1f}%", ha="center", va="bottom", fontsize=7.5, color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels(keys, fontsize=8, color=INK)
ax.tick_params(axis="y", labelsize=7.5, labelcolor=QUIET, length=0); ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 13.5)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.set_ylabel("bits per byte above transformer (%)", fontsize=8, color=QUIET)
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.2), labelcolor=INK)
save(fig, "fig_scale_gap")

# ================================================================ roadmap
fig, ax = canvas(2.55)
x0, mw = 3.0, 7.83
months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
for i, m in enumerate(months):
    ax.text(x0 + (i + 0.5) * mw, 37.5, m, ha="center", va="center", fontsize=7.3, color=QUIET)
    ax.plot([x0 + i * mw] * 2, [12, 35.5], color=GRID, lw=0.6)
ax.plot([x0 + 12 * mw] * 2, [12, 35.5], color=GRID, lw=0.6)
phases = [(0, 2, "1 · Substrate", ["5-way split", "50M models, 3 seeds"]),
          (2, 5, "2 · Routing at scale", ["HPA vs all baselines", "100M params, 2B tokens"]),
          (5, 8, "3 · On-device clinical", ["QIRA-2, phone runtime", "CodiEsp, MIMIC-IV"]),
          (8, 12, "4 · Pilots and scale", ["hospital pilots", "image-text"])]
for i, (a, b, t, ls) in enumerate(phases):
    box(ax, x0 + a * mw + 0.4, 19.5, (b - a) * mw - 0.8, 14.5, t, ls, fc=tint(BLUE, 0.10 if i != 1 else 0.22), ec=BLUE, lw=1.2,
        tsize=7.6, lsize=6.6)
gates = [(2, "G1, G2", "stable; real beats shuffled"), (5, "G3, G4", "within 1%; 3× less memory"), (8, "G5, G6", "phone < 200 ms; < 1% forgetting")]
for m, g, d in gates:
    x = x0 + m * mw
    ax.add_patch(Polygon([(x, 16.6), (x + 1.5, 14.3), (x, 12), (x - 1.5, 14.3)], fc=INK, ec="white", lw=1, zorder=5))
    ax.text(x, 8.8, g, ha="center", va="center", fontsize=7.6, color=INK, weight="bold")
    ax.text(x, 5.6, d, ha="center", va="center", fontsize=6.8, color=QUIET)
ax.text(x0, 1.2, "2027 · diamonds are go/no-go gates: a phase starts only when the gates before it pass", fontsize=6.8, color=QUIET, va="center")
save(fig, "fig_roadmap")

# ================================================================ plan figures (sections 2, 5, 7, 8 of the plan)
# shared scaffold of the six architectures
fig, ax = canvas(2.5)
xs = [1.5, 18, 34.5, 66, 82.5]
labs = [("Tokens", ["Qwen2.5 tokenizer"]), ("Attention in", ["token self-attention"]), None, ("Attention out", ["token self-attention"]), ("Logits", ["next token"])]
for x, l in zip(xs, labs):
    if l:
        box(ax, x, 17, 14.5, 11, l[0], l[1], tsize=7.6, lsize=6.6)
box(ax, 34.5, 7, 29.5, 31, None, [], fc=tint(BLUE, 0.10), ec=BLUE, lw=1.5)
ax.text(49.25, 35, "Male fly connectome", ha="center", va="center", fontsize=8, color=INK, weight="bold")
ax.text(49.25, 32, "166,700 neurons · Dale signs", ha="center", va="center", fontsize=6.6, color=QUIET)
box(ax, 36, 19.5, 8, 8, "Sensory", [], tsize=6.8)
box(ax, 54.5, 19.5, 8, 8, "Descend.", [], tsize=6.8)
box(ax, 45.2, 17.5, 8.1, 12, "Neuron", ["type 1–6"], fc="white", ec=INK, lw=1.2, tsize=7, lsize=6.4)
ax.text(49.25, 11.5, "state · attn · spiking · ff · moe · attnff", ha="center", va="center", fontsize=6.6, color=INK)
for a, b in ((16, 18), (32.5, 36), (44, 45.2), (53.3, 54.5), (62.5, 66), (80.5, 82.5)):
    arrow(ax, (a, 23.5), (b, 23.5))
ax.text(1.5, 2.5, "Text enters only through sensory neurons and leaves only through descending neurons; only the neuron type changes between the six architectures.",
        fontsize=6.6, color=QUIET, va="center")
save(fig, "fig_plan_scaffold")

# measured relative cost per token (section 2 of the plan)
cost = [("ff", 1), ("moe", 2.3), ("state, no content term", 7), ("spiking", 9), ("attnff", 12), ("state, with content term", 24), ("attn", 36)]
fig = plt.figure(figsize=(W_IN, 2.3))
ax = fig.add_axes([0.27, 0.16, 0.66, 0.8])
ys = np.arange(len(cost))[::-1]
ax.barh(ys, [c for _, c in cost], 0.62, color=BLUE)
for y, (n, c) in zip(ys, cost):
    ax.text(c + 0.5, y, f"{c:g}×", va="center", fontsize=7.8, color=INK)
ax.set_yticks(ys); ax.set_yticklabels([n for n, _ in cost], fontsize=7.8, color=INK)
ax.tick_params(axis="x", labelsize=7.5, labelcolor=QUIET, length=0); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 40); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
for sp in ("top", "right", "bottom"):
    ax.spines[sp].set_visible(False)
ax.spines["left"].set_color(AXIS)
ax.set_xlabel("cost per token relative to ff (1 brain, same real subgraph)", fontsize=7.8, color=QUIET)
save(fig, "fig_plan_cost")

# data mix (section 5 of the plan)
mix = [("FineWeb-Edu", 22.5), ("Dolma 3", 10), ("PMC Open Access", 30), ("Sangraha Hindi", 22.5), ("MIMIC ICD", 15)]
fig, ax = canvas(1.15)
x = 2.0
for i, (n, v) in enumerate(mix):
    wv = v * 0.96
    ax.add_patch(Rectangle((x + 0.25, 6.5), wv - 0.5, 6, fc=BCOL[i], ec="none"))
    ax.text(x + wv / 2, 9.5, f"{v:g}%", ha="center", va="center", fontsize=8, color=INK if i == 3 else "white", weight="bold")
    ax.text(x + wv / 2, 3.6, n, ha="center", va="center", fontsize=7.3, color=INK)
    x += wv
ax.text(2.25, 15.5, "Share of training tokens by source (MIMIC only with a Data Use Agreement)", fontsize=7.5, color=QUIET, va="center")
save(fig, "fig_plan_datamix")

# four-week schedule (section 7 of the plan)
fig, ax = canvas(3.3)
x0, dw = 27.0, 2.36
rows = [("Setup, speed tests, XL check", 1, 2, 0), ("Baselines (transformer, GRU)", 2, 2, 0), ("1 brain: ff, attnff, spiking, state, attn", 2, 9, 0),
        ("moe: 1, 10, 50 expert brains", 9, 10, 1), ("10 brains", 11, 16, 1), ("50 brains", 15, 18, 2),
        ("Controls: shuffled wiring, seed 2", 16, 20, 2), ("Decision meeting and memo", 20, 21, 2),
        ("Large baselines, multi-GPU test", 22, 23, 3), ("Winner: full long run", 24, 30, 3)]
top = 47.0
for wk in range(4):
    a, b = (1, 8, 15, 22)[wk], (7, 14, 21, 30)[wk]
    ax.add_patch(Rectangle((x0 + (a - 1) * dw, 3.5), (b - a + 1) * dw, top - 3.5, fc="#f6f6f6" if wk % 2 == 0 else "white", ec="none"))
    ax.text(x0 + ((a - 1) + (b - a + 1) / 2) * dw, top + 2, f"Week {wk + 1}  (days {a}–{b})", ha="center", va="center", fontsize=7.3, color=QUIET)
for r, (n, a, b, wk) in enumerate(rows):
    y = top - 4.0 - r * 4.1
    ax.text(x0 - 1, y + 1.4, n, ha="right", va="center", fontsize=6.9, color=INK)
    ax.add_patch(FancyBboxPatch((x0 + (a - 1) * dw + 0.2, y), (b - a + 1) * dw - 0.4, 2.8, boxstyle="round,pad=0,rounding_size=0.6",
                                fc=BLUE if wk < 3 else BLUE_DARK, ec="none"))
for d in (7, 14, 21, 30):
    x = x0 + d * dw
    ax.add_patch(Polygon([(x, 3.6), (x + 1.1, 2.0), (x, 0.4), (x - 1.1, 2.0)], fc=INK, ec="white", lw=0.8, zorder=5, clip_on=False))
ax.text(x0 - 1, 2.0, "go / no-go review", ha="right", va="center", fontsize=6.9, color=INK)
save(fig, "fig_plan_schedule")

# decision rule (section 8 of the plan)
fig, ax = canvas(2.45)
steps = [("1 · Architecture", ["rank six at 1 brain", "teachability, then ppl"]), ("2 · Brain count", ["10 / 50 must beat 1", "at the 1M checkpoint"]),
         ("3 · Topology", ["real beats shuffled", "by more than seed spread"]), ("4 · Cost", ["gain per GPU-hour"]),
         ("5 · Size", ["long, or XL if it fits", "and 50 beats 10"])]
sw, sg = 17.4, 2.0
for i, (t, ls) in enumerate(steps):
    x = 1.5 + i * (sw + sg)
    box(ax, x, 22, sw, 12, t, ls, fc=tint(BLUE, 0.10) if i != 2 else tint(ORANGE, 0.16), ec=BLUE if i != 2 else ORANGE, lw=1.3, tsize=7.5, lsize=6.4)
    if i:
        arrow(ax, (x - sg, 28), (x, 28))
box(ax, 70, 4, 28.5, 10, "Winner", ["(architecture, brain count, size)"], fc=INK, ec=INK, tcolor="white", tsize=8, lsize=6.6)
ax.texts[-1].set_color("#dddddd")
arrow(ax, (89.5, 22), (89.5, 14))
box(ax, 26, 4, 34, 10, "No fly model is scaled", ["report the negative result"], ec=ORANGE, lw=1.3, tsize=7.6, lsize=6.6)
arrow(ax, (49, 22), (49, 14), color=ORANGE)
ax.text(50, 18, "no fly variant beats its shuffled control", fontsize=6.6, color=QUIET, va="center")
save(fig, "fig_plan_decision")

# ================================================================ cover: the 64 populations as a wiring ring
fig = plt.figure(figsize=(W_IN, 2.7))
ax = fig.add_axes([0.0, 0.0, 0.62, 1.0])
ax.set_aspect("equal"); ax.axis("off")
ring = [p for b in brains for p in b]
ang = {p: 2 * math.pi * (i + 0.5) / 64 + math.pi / 2 for i, p in enumerate(ring)}
xy = {p: (math.cos(a), math.sin(a)) for p, a in ang.items()}
wmax = max(w for _, _, w, _ in E)
for a, b, w, d in sorted(E, key=lambda e: e[2]):
    if a == b:
        continue
    same = of[a] == of[b]
    (x1, y1), (x2, y2) = xy[a], xy[b]
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), connectionstyle="arc3,rad=0.25", arrowstyle="-", lw=0.3 + 1.6 * w / wmax,
                                 color=BCOL[of[a]] if same else "#b9b9b9", alpha=0.75 if same else 0.45, zorder=2 if same else 1))
for p in ring:
    ax.scatter(*xy[p], s=14 + 0.9 * math.sqrt(P[p]["n"]), color=BCOL[of[p]], edgecolor="white", linewidth=0.8, zorder=3)
ax.set_xlim(-1.18, 1.18); ax.set_ylim(-1.18, 1.18)
axl = fig.add_axes([0.62, 0.0, 0.38, 1.0]); axl.axis("off"); axl.set_xlim(0, 1); axl.set_ylim(0, 1)
axl.text(0.0, 0.9, "The male fly brain as 64 populations", fontsize=8.5, color=INK, weight="bold", va="center")
axl.text(0.0, 0.81, "521 real pathways · dot size = neurons", fontsize=7.2, color=QUIET, va="center")
for i in range(5):
    y = 0.66 - i * 0.115
    axl.scatter([0.03], [y], s=48, color=BCOL[i])
    axl.text(0.09, y, f"{NAMES[i]}", fontsize=8, color=INK, va="center", weight="bold")
    axl.text(0.09, y - 0.048, f"{info['brains'][i]['n_pops']} populations · {info['brains'][i]['neurons']:,} neurons", fontsize=6.8, color=QUIET, va="center")
axl.text(0.0, 0.06, "grey = pathways between brains", fontsize=6.8, color=QUIET, va="center")
save(fig, "fig_cover")

# ================================================================ parameter counts (section 3 of the plan)
sizes = ["short 1", "short 10", "short 50", "long 1", "long 10", "long 50", "XL 10", "XL 50"]
fam = [("state · attn · spiking", [99.5, 182.1, 484.0, 214.8, 303.7, 633.9, 563.8, 1543.6], BLUE),
       ("ff · attnff", [96.7, 160.4, 443.7, 191.0, 260.8, 571.1, 474.1, 838.3], ORANGE),
       ("moe", [114.5, 242.0, 808.6, 285.0, 564.2, 1805.2, 913.9, 2370.5], "#00b894")]
fig = plt.figure(figsize=(W_IN, 2.7))
ax = fig.add_axes([0.1, 0.13, 0.7, 0.8])
for n, v, col in fam:
    for lo, hi in ((0, 3), (3, 6), (6, 8)):
        ax.plot(range(lo, hi), v[lo:hi], color=col, lw=2, marker="o", ms=4.5, mec="white", mew=0.8)
    ax.text(7.2, v[-1], n, fontsize=7.8, color=INK, va="center")
for xsep in (2.5, 5.5):
    ax.axvline(xsep, color=GRID, lw=0.8)
ax.set_xticks(range(8)); ax.set_xticklabels(sizes, fontsize=7.5, color=INK)
ax.tick_params(axis="y", labelsize=7.5, labelcolor=QUIET, length=0); ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 2600); ax.set_xlim(-0.4, 7.4)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.set_ylabel("parameters (millions)", fontsize=8, color=QUIET)
save(fig, "fig_plan_params")

# ================================================================ one-H100 budget ranges (section 6.1 of the plan)
bud = [("1 · state", 3, 8), ("2 · attn", 4.5, 12), ("3 · spiking", 1, 3), ("4 · ff", 2 / 24, 5 / 24), ("5 · moe", 0.4, 2.3), ("6 · attnff", 0.6, 2.4)]
lab = ["3–8 days", "4.5–12 days", "1–3 days", "2–5 h", "0.4–2.3 days", "0.6–2.4 days"]
fig = plt.figure(figsize=(W_IN, 2.2))
ax = fig.add_axes([0.14, 0.2, 0.8, 0.76])
ys = np.arange(6)[::-1]
for y, (n, lo, hi), l in zip(ys, bud, lab):
    ax.barh(y, max(hi - lo, 0.12), 0.5, left=lo, color=BLUE)
    ax.text(hi + 0.25, y, l, va="center", fontsize=7.8, color=INK)
ax.set_yticks(ys); ax.set_yticklabels([n for n, _, _ in bud], fontsize=7.8, color=INK)
ax.tick_params(axis="x", labelsize=7.5, labelcolor=QUIET, length=0); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 14.5); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
for sp in ("top", "right", "bottom"):
    ax.spines[sp].set_visible(False)
ax.spines["left"].set_color(AXIS)
ax.set_xlabel("days of one H100 for all three brain counts (estimated range)", fontsize=7.8, color=QUIET)
save(fig, "fig_plan_budget")

# ================================================================ old plan -> findings -> FlyMind-5
fig, ax = canvas(3.25)
cols = [(1.5, "The October plan asked"), (34.5, "The month found"), (67.5, "FlyMind-5 does")]
rows4 = [(["Six neuron types", "× 1, 10, 50 copies of one brain"], ["Stateful models learn fastest;", "stateful variants cost 7–36× ff"], ["Five state-space brains", "cut from the real wiring"]),
         (["Real wiring against", "shuffled wiring"], ["Real wins on all 3 seeds", "(−0.8% bits per byte)"], ["Wiring sets the partition", "and the routing prior"]),
         (["Token attention in and out", "of the wiring"], ["44% of step time; gap to transformer", "2.4% at 10M → 6.5% at 300M tokens"], ["HPA: w local tokens +", r"5 · $\log_2 t$ summaries per token"]),
         (["Learning by", "backpropagation only"], ["Circuit memory helps (−0.18%);", "broadcast mixing does not"], ["QIRA-2: closed-form updates", "on the device, no gradients"])]
bwid, bh, gapy = 31.0, 9.2, 2.0
for x, t in cols:
    ax.text(x + bwid / 2, 48.6, t, ha="center", va="center", fontsize=8.5, color=INK, weight="bold")
for r, row in enumerate(rows4):
    y = 35.5 - r * (bh + gapy)
    for cI, ((x, _), lines) in enumerate(zip(cols, row)):
        new = cI == 2
        ax.add_patch(FancyBboxPatch((x, y), bwid, bh, boxstyle="round,pad=0,rounding_size=1.2", fc=tint(BLUE, 0.12) if new else "white",
                                    ec=BLUE if new else AXIS, lw=1.4 if new else 1.0))
        for k, ln in enumerate(lines):
            ax.text(x + bwid / 2, y + bh / 2 + 1.5 - 3.0 * k, ln, ha="center", va="center", fontsize=7.2, color=INK,
                    weight="bold" if (new and k == 0) else "normal")
    for xa in (cols[0][0] + bwid, cols[1][0] + bwid):
        arrow(ax, (xa + 0.2, y + bh / 2), (xa + 1.8, y + bh / 2))
save(fig, "fig_old_vs_new")

# ================================================================ equations (mathtext, Computer Modern)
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
    10: r"u_t = W^{\mathrm{up}}\, \mathrm{LN}\!\left([\,x_{p,t}\,]_{p \in \mathcal{C}}\right), \qquad u_t \leftarrow u_t + W^{O}\, \mathrm{MHA}_{8}^{\mathrm{causal}}\!\left(R(q),\, R(k),\, v\right)_t",
    11: r"x_{p,t} \leftarrow x_{p,t} + \left[\, W^{\mathrm{down}} u_t \,\right]_p \quad p \in \mathcal{C}, \qquad W^{\mathrm{down}} = 0\ \mathrm{at\ init}",
    12: r"k^{h}_t = \frac{\mathrm{top}_{5\%}\!\left(\mathrm{ReLU}(W^{K,h} z^{\mathcal{K}}_t)\right)}{\Vert \cdot \Vert}, \qquad \beta^{h}_t = \mathrm{sigmoid}\!\left(W^{\beta,h} x_{\mathrm{DAN},t}\right)",
    13: r"y^{h}_t = \sum_{s < t} \left(\gamma^{h}\right)^{t-s}\, \beta^{h}_s\, \left(k^{h}_t \cdot k^{h}_s\right)\, v^{h}_s, \qquad x_{p,t} \leftarrow x_{p,t} + \left[\, W^{\mathrm{out}} y_t \,\right]_p \quad p \in \mathcal{O}",
    14: r"h_{i,t} = \alpha_{i,t} \odot h_{i,t-1} + \left(1 - \alpha_{i,t}\right) \odot \phi\!\left(\sum_{j \in \mathcal{B}_b} s_{ij}\, c_{ij}\, g_{ij,t}\, W_b\, h_{j,t-1} + U_i\, x_t\right)",
    15: r"\alpha_{i,t} = \mathrm{sigmoid}\!\left(W^{\alpha}_i\, [\, h_{i,t-1},\, x_t \,]\right), \qquad g_{ij,t} = \mathrm{sigmoid}\!\left(a_{ij} + u_i \cdot x_t\right)",
    16: r"z_{b,0,t} = W^{z}_b\, \mathrm{vec}(h_{b,t}), \qquad z_{b,\ell,k} = f_{\ell}\!\left(z_{b,\ell-1,2k},\ z_{b,\ell-1,2k+1}\right)",
    17: r"a_{b,t}(c,\ell,k) = \mathrm{softmax}_{c,\,(\ell,k) \in D(t)}\!\left(\frac{q_{b,t} \cdot \kappa_{c,\ell,k}}{\sqrt{d}} + R_{bc} + \lambda_{\ell}\right)",
    18: r"h_{b,t} \leftarrow h_{b,t} + \gamma_b\, W^{O}_b \sum_{c}\ \sum_{(\ell,k) \in D(t)} a_{b,t}(c,\ell,k)\, v_{c,\ell,k}, \qquad \gamma_b = 0\ \mathrm{at\ init}",
    19: r"R_{bc} = \log \frac{n_{c \rightarrow b}}{\sum_{c'} n_{c' \rightarrow b}} + \delta_{bc}",
    20: r"\mathcal{L} = \mathcal{L}_{\mathrm{LM}} + \lambda_{1}\, \mathcal{L}_{\mathrm{align}} + \lambda_{2}\, \mathcal{L}_{\mathrm{pred}} + \lambda_{3}\, \mathcal{L}_{\mathrm{route}} + \lambda_{4}\, \mathcal{L}_{\mathrm{div}} + \lambda_{5}\, \mathcal{L}_{\mathrm{halt}}",
    21: r"p^{(\ell)}_{b,t} = \mathrm{sigmoid}\!\left(w_b \cdot \bar{h}^{(\ell)}_{b,t}\right), \qquad \mathrm{brain}\ b\ \mathrm{halts\ at\ the\ first}\ \ell\ \mathrm{with}\ p^{(\ell)}_{b,t} > \tau",
    22: r"\hat{h}^{(L)}_{b,t} = T_{b,\ell}\, h^{(\ell)}_{b,t}, \qquad T_{b,\ell} = \left(H_{\ell}^{\top} H_{\ell} + \lambda I\right)^{-1} H_{\ell}^{\top} H_{L}",
    23: r"W = A^{-1} B, \qquad A = \sum_n h_n h_n^{\top} + \lambda I, \qquad B = \sum_n h_n y_n^{\top}",
    24: r"P \leftarrow P - \frac{P\, h\, h^{\top} P}{1 + h^{\top} P\, h}, \qquad W \leftarrow W + P\, h \left(y - W^{\top} h\right)^{\top}, \qquad P = A^{-1}",
    25: r"A = \sum_{s} A_s + \xi_A, \qquad B = \sum_{s} B_s + \xi_B, \qquad \xi \sim \mathrm{Gaussian\ DP\ noise}",
}
LINE_IN, FS = 0.5, 12


def eq_image(name, nums):
    h = LINE_IN * len(nums) + 0.06
    matplotlib.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=(W_IN, h))
    for i, n in enumerate(nums):
        y = 1 - (i + 0.5) * LINE_IN / h
        fig.text(0.47, y, f"${EQ[n]}$", fontsize=FS, color=INK, ha="center", va="center")
        fig.text(0.995, y, f"$({n})$", fontsize=FS, color=INK, ha="right", va="center")
    save(fig, name)


eq_image("eq_flyformer_io", [1, 9])
eq_image("eq_flyformer_hop", [2, 3, 4, 5, 6, 7, 8])
eq_image("eq_ff2_cx", [10, 11])
eq_image("eq_ff2_mb", [12, 13])
eq_image("eq_hpa_a", [14, 15])
eq_image("eq_hpa_b", [16])
eq_image("eq_hpa_c", [17, 18, 19])
eq_image("eq_loss", [20])
eq_image("eq_qira_halt", [21, 22])
eq_image("eq_qira_ridge", [23, 24, 25])
print(json.dumps(info)[:1500])
print(json.dumps(gap))
