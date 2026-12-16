"""FlyBrain NLP Playground: try the fly-connectome language model on everyday NLP tasks.

Tasks: sentiment, summarisation, clinical specialty, ICD-10 coding, similar-note search (FAISS), a view of the
64 brain populations while the model reads, and batch runs over a CSV. Every task can run on FlyFormer (wired like
the male fruit-fly connectome) and on the size-matched transformer control, side by side.

    streamlit run deploy/playground/app.py
Environment: FLYMIND_REPO (weights repo), FLYMIND_LOCAL (folder with the same files, offline),
FLYMIND_ACCESS_TOKEN (if set, visitors must enter it before anything loads).
"""
import html
import json
import math
import os
import sys
import time
from argparse import Namespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "src"), os.path.join(os.path.dirname(os.path.dirname(HERE)), "src")):
    if os.path.isdir(p):
        sys.path.insert(0, p)
import flytasks as ft  # noqa: E402

REPO = os.environ.get("FLYMIND_REPO", "Pras13/flymind-clinical")
LOCAL = os.environ.get("FLYMIND_LOCAL", "")
TOKEN = os.environ.get("FLYMIND_ACCESS_TOKEN", "")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)
torch.set_num_threads(max(1, os.cpu_count() or 1))

MODELS = {"FlyFormer (fly connectome)": "flyformer", "Transformer (control)": "transformer"}
COLOR = {"flyformer": "#c2185b", "transformer": "#0b6e99"}
NAME = {v: k for k, v in MODELS.items()}

st.set_page_config(page_title="FlyBrain NLP Playground", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
.block-container{padding-top:1.2rem;max-width:1320px}
h1,h2,h3,h4{font-family:'Space Grotesk',Inter,sans-serif;letter-spacing:-.01em}
.hero{border-radius:16px;padding:20px 24px;margin-bottom:14px;background:#fbeef3;border:1px solid #f1cfdc;display:flex;gap:22px;align-items:center}
.hero h1{font-size:34px;margin:0 0 6px;color:#16131c}.hero p{margin:0;color:#4a4453;font-size:16px;max-width:70ch}
.hero svg{flex:none;width:120px;height:auto}
div[data-testid="stMetric"]{background:#f6f4f8;border:1px solid #ece8f0;border-radius:12px;padding:10px 14px}
div[data-testid="stExpander"]{border-radius:12px}
.stTabs [data-baseweb="tab-list"]{gap:4px;flex-wrap:wrap}
.stTabs [data-baseweb="tab"]{background:#f6f4f8;border-radius:999px;padding:6px 14px;height:auto}
.stTabs [aria-selected="true"]{background:#c2185b;color:#fff}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
.ev{line-height:2;font-size:15.5px}.ev span{border-radius:4px;padding:1px 0}
.muted{color:#5f5869;font-size:13.5px}
.ev span{color:#16131c}
</style>""", unsafe_allow_html=True)


# ============================================================================ access
if TOKEN and st.session_state.get("ok") != TOKEN:
    st.markdown('<div class="hero"><h1>FlyBrain NLP Playground</h1><p>This deployment needs an access token.</p></div>', unsafe_allow_html=True)
    t = st.text_input("Access token", type="password")
    if t:
        if t == TOKEN:
            st.session_state["ok"] = TOKEN
            st.rerun()
        st.error("That token is not right.")
    st.stop()


# ============================================================================ loading
def fetch(name):
    if LOCAL and os.path.exists(os.path.join(LOCAL, name)):
        return os.path.join(LOCAL, name)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, name)


@st.cache_resource(show_spinner=False)
def load_model(key):
    ck = torch.load(fetch(f"{key}_tasks.pt"), map_location="cpu", weights_only=False)
    a = Namespace(**ck["args"]); a.data_dir = os.path.dirname(fetch("popgraph_P64_k8_min5_sub0_v1_real.npz"))
    tok = ft.fm.load_tokenizer()
    bb = getattr(ft.fm, ft.fm.ARCHS[a.arch])(None, a, len(tok))
    bb.load_state_dict(ck["backbone"])
    tm = ft.TaskModel(bb.eval(), len(ck["labels"]["icd"]), len(ck["labels"]["specialty"]))
    tm.heads.load_state_dict(ck["heads"])
    meta = {k: ck[k] for k in ("labels", "task_args", "metrics", "args")}
    meta["eos"] = tok.convert_tokens_to_ids("<|endoftext|>")
    return tok, tm.to(DEV).eval(), meta


@st.cache_data(show_spinner=False)
def assets():
    j = lambda n: json.load(open(os.path.join(HERE, "assets", n), encoding="utf-8"))
    return j("icd10cm_categories.json"), j("popgraph.json"), j("examples.json")


@st.cache_resource(show_spinner=False)
def vector_index():
    import faiss
    z = np.load(os.path.join(HERE, "assets", "mts_index.npz"))
    idx = {}
    for key, col in (("flyformer", "fly"), ("transformer", "transformer")):
        v = z[col].astype("float32")
        ix = faiss.IndexFlatIP(v.shape[1]); ix.add(v)
        idx[key] = ix
    meta = pd.DataFrame({"specialty": z["specialty"], "description": z["description"], "sample": z["sample"], "text": z["text"]})
    return idx, meta, faiss.__version__


ICD_NAMES, POPG, EXAMPLES = assets()


def pop_names():
    out = []
    for q in POPG["pops"]:
        L = q["lab"]
        sup = L.get("superclass", [["?", 0]])[0][0]
        cls = (L.get("class") or [[None, 0]])[0][0]
        typ = (L.get("type") or [[None, 0]])[0][0]
        if q["role"] == "output":
            n = f"Descending {typ}"
        elif q["role"] == "input":
            n = f"Sensory: {(cls or sup).replace('_', ' ')}"
        elif cls in ("Kenyon_Cell", "MBON", "DAN", "CX"):
            n = {"Kenyon_Cell": "Mushroom body KC", "MBON": "Mushroom body output", "DAN": "Dopamine", "CX": f"Central complex {typ}"}[cls]
        elif sup.startswith("ol") or sup == "visual_projection":
            n = f"Optic {typ}"
        elif sup.startswith("vnc"):
            n = f"Nerve cord {typ}"
        else:
            n = f"Central {typ}"
        out.append(f"{q['id']:02d} {n}")
    return out


POP_NAMES = pop_names()


REGIONS = {"ol_l": (.13, .33, .10, .19), "ol_r": (.87, .33, .10, .19), "cb": (.5, .30, .27, .17), "mb": (.64, .20, .06, .06),
           "cx": (.5, .31, .07, .04), "al": (.42, .43, .07, .04), "neck": (.5, .585, .035, .06), "vnc": (.5, .82, .10, .15)}
REGION_LABEL = {"ol_l": "Optic lobe", "ol_r": "Optic lobe", "cb": "Central brain", "mb": "Mushroom body", "cx": "Central complex",
                "al": "Antennal lobe", "neck": "Descending (neck)", "vnc": "Ventral nerve cord"}


def pop_region(q):
    L = q["lab"]
    sup = L.get("superclass", [["?", 0]])[0][0]
    cls = (L.get("class") or [[None, 0]])[0][0]
    if q["role"] == "output":
        return "neck"
    if cls in ("Kenyon_Cell", "MBON") or (q["role"] == "mod" and cls == "DAN"):
        return "mb"
    if cls == "CX":
        return "cx"
    if cls in ("ALPN", "ALLN") or (sup == "cb_sensory" and cls == "olfactory"):
        return "al"
    if sup.startswith("ol") or sup == "visual_projection":
        return "ol"
    if sup.startswith("vnc") or sup == "ascending_neuron":
        return "vnc"
    return "cb"


@st.cache_data(show_spinner=False)
def brain_layout():
    """Schematic positions: each population sits in the region of its dominant neuron class (not measured coordinates)."""
    groups = {}
    for q in POPG["pops"]:
        groups.setdefault(pop_region(q), []).append(q["id"])
    xy = {}
    for r, ids in groups.items():
        for i, pid in enumerate(ids):
            reg, k, n = r, i, len(ids)
            if r == "ol":
                reg, k, n = ("ol_l" if i % 2 == 0 else "ol_r"), i // 2, (len(ids) + 1) // 2
            cx, cy, rx, ry = REGIONS[reg]
            rr, th = math.sqrt((k + .5) / n) * .8, k * 2.39996
            xy[pid] = (cx + rx * rr * math.cos(th), cy + ry * rr * math.sin(th))
    return xy


def brain_figure(act, title):
    """Fly CNS schematic: region outlines, the real population-to-population connections, nodes coloured by activity."""
    xy = brain_layout()
    fig = go.Figure()
    for r, (cx, cy, rx, ry) in REGIONS.items():
        small = r in ("mb", "cx", "al")
        fig.add_shape(type="circle", x0=cx - rx * 1.15, x1=cx + rx * 1.15, y0=cy - ry * 1.15, y1=cy + ry * 1.15, layer="below",
                      line=dict(color="#c2185b" if small else "#b9b0c4", width=1.2, dash="dot" if small else "solid"),
                      fillcolor="rgba(0,0,0,0)" if small else "#f8f4fa")
        if r != "ol_r":
            fig.add_annotation(x=cx, y=cy - ry * 1.15 - .025 if not small else cy + ry * 1.15 + .02, text=REGION_LABEL[r], showarrow=False,
                               font=dict(size=12, color="#9c0f47" if small else "#5f5869"))
    a = np.asarray(act, float); a = (a - a.min()) / (np.ptp(a) or 1)
    ex, ey = [], []
    for src, dst, w, _ in POPG["edges"]:
        if src != dst and w > .04:
            (x1, y1), (x2, y2) = xy[src], xy[dst]
            ex += [x1, x2, None]; ey += [y1, y2, None]
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="rgba(194,24,91,.13)", width=1), hoverinfo="skip", showlegend=False))
    ids = sorted(xy)
    size = [8 + 3.2 * math.log10(POPG["pops"][i]["n"] + 10) for i in ids]
    role = [POPG["pops"][i]["role"] for i in ids]
    fig.add_trace(go.Scatter(x=[xy[i][0] for i in ids], y=[xy[i][1] for i in ids], mode="markers",
                             marker=dict(size=size, color=[a[i] for i in ids], cmin=0, cmax=1,
                                         colorscale=[[0, "#ffffff"], [.35, "#f4b6cc"], [1, "#9c0f47"]],
                                         line=dict(width=[2.4 if r_ in ("input", "output") else 1 for r_ in role],
                                                   color=["#0b6e99" if r_ == "input" else "#16131c" if r_ == "output" else "#9c8fa8" for r_ in role]),
                                         colorbar=dict(title="activity", thickness=10, len=.5)),
                             text=[f"{POP_NAMES[i]}<br>{POPG['pops'][i]['n']:,} neurons · {role[k]}<br>activity {a[i]:.0%} of range" for k, i in enumerate(ids)],
                             hovertemplate="%{text}<extra></extra>", showlegend=False))
    fig.update_layout(title=title, height=560, margin=dict(l=0, r=0, t=40, b=0), paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      xaxis=dict(visible=False, range=[0, 1]), yaxis=dict(visible=False, range=[1.0, .05], scaleanchor="x"))
    return fig


# ============================================================================ model calls
def encode(key, text, n):
    tok, tm, meta = load_model(key)
    return ft.pad(ft.encode(tok, [text], n), meta["eos"], DEV)


def classify(key, task, text):
    """Probabilities, plus the task head's attention over tokens (the evidence it pooled)."""
    tok, tm, meta = load_model(key)
    x, v = encode(key, text, meta["task_args"]["cls_len"])
    t0 = time.perf_counter()
    h, v = tm.features(x, v)
    hd = tm.heads[task]
    p = torch.softmax(hd(h, v).float(), -1)[0].cpu().numpy()
    s = torch.einsum("btd,qd->bqt", h, hd.q) / math.sqrt(h.shape[-1])
    att = torch.softmax(s, -1)[0, 0].float().cpu().numpy()
    return p, att, [tok.decode([i]) for i in x[0].tolist()], time.perf_counter() - t0


def icd(key, text, k=12):
    tok, tm, meta = load_model(key)
    ta = Namespace(**meta["task_args"])
    t0 = time.perf_counter()
    ids = ft.encode(tok, [text], ta.icd_len * ta.icd_chunks)
    p = torch.sigmoid(ft.icd_logits(tm, ids, ta.icd_len, ta.icd_chunks, meta["eos"], DEV).float())[0].cpu().numpy()
    thr = float(meta["metrics"]["icd"]["threshold"])
    top = np.argsort(-p)[:k]
    lab = meta["labels"]["icd"]
    df = pd.DataFrame({"code": [lab[i] for i in top], "description": [ICD_NAMES.get(lab[i], "") for i in top],
                       "probability": p[top].round(3), "above threshold": p[top] >= thr})
    return df, thr, len(ids[0]), time.perf_counter() - t0


def summarize(key, text, max_new=40, penalty=1.3):
    """The app's greedy decoder (repetition penalty, no repeated trigram), keeping each step's top 5 candidates."""
    tok, tm, meta = load_model(key)
    ta = Namespace(**meta["task_args"])
    eos = meta["eos"]
    src, _ = ft.sum_example(tok, text, "", eos, ta.sum_src, ta.sum_tgt)
    ids = torch.tensor([src], device=DEV)
    out, steps = [], []
    t0 = time.perf_counter()
    for _ in range(max_new):
        r = torch.zeros_like(ids); r[:, 0] = 1
        f, _, _ = tm.bb.run(ids, r)
        lg = tm.bb.logits(f[-1]).float().view(-1)
        if out:
            seen = torch.tensor(sorted(set(out)), device=DEV)
            lg[seen] = torch.where(lg[seen] > 0, lg[seen] / penalty, lg[seen] * penalty)
        if len(out) >= 2:
            for i in range(len(out) - 2):
                if out[i] == out[-2] and out[i + 1] == out[-1]:
                    lg[out[i + 2]] = float("-inf")
        pr = torch.softmax(lg, -1)
        top = pr.topk(5)
        nxt = int(lg.argmax())
        steps.append({"chosen": "<end>" if nxt == eos else tok.decode([nxt]),
                      **{f"#{j + 1}": f"{tok.decode([int(i)])!r} {float(v):.0%}" for j, (v, i) in enumerate(zip(top.values, top.indices))}})
        if nxt == eos:
            break
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], device=DEV)], 1)
    return tok.decode(out).strip(), pd.DataFrame(steps), len(src), time.perf_counter() - t0


def embed(key, text):
    tok, tm, meta = load_model(key)
    x, v = encode(key, text, meta["task_args"]["cls_len"])
    h, v = tm.features(x, v)
    hd = tm.heads["specialty"]
    s = torch.einsum("btd,qd->bqt", h, hd.q) / math.sqrt(h.shape[-1])
    z = torch.einsum("bqt,btd->bqd", torch.softmax(s, -1), h)[:, 0].float().cpu().numpy()
    return (z / np.linalg.norm(z, axis=1, keepdims=True)).astype("float32")


def brain_activity(text, n=256):
    """RMS state of all 64 populations after the input and after each of the 9 synaptic hops, per token."""
    tok, tm, meta = load_model("flyformer")
    x, v = encode("flyformer", text, n)
    bb = tm.bb
    r = torch.zeros_like(x); r[:, 0] = 1
    s, pos, mask, _ = bb.embed(x, r)
    rms = lambda z: z.float().pow(2).mean(-1).sqrt()[:, 0].cpu().numpy()       # [P, T]
    states = [rms(s)]
    for blk in bb.blocks:
        s = blk(s, pos, mask)
        states.append(rms(s))
    return np.stack(states), [tok.decode([i]) for i in x[0].tolist()]          # [hop, P, T]


# ============================================================================ rendering helpers
def evidence(tokens, att, color="194,24,91"):
    a = np.asarray(att, float); a = a / (a.max() or 1)
    parts = []
    for t, w in zip(tokens, a):
        w = float(np.sqrt(w))
        fg = "#ffffff" if w > .6 else "#16131c"
        parts.append(f'<span style="background:rgba({color},{w:.2f});color:{fg}">{html.escape(t)}</span>')
    return '<div class="ev">' + "".join(parts) + "</div>"


def prob_bars(labels, p, key, n=5):
    order = np.argsort(-p)[:n]
    fig = go.Figure(go.Bar(x=p[order][::-1], y=[labels[i] for i in order][::-1], orientation="h", marker_color=COLOR[key],
                           text=[f"{v:.0%}" for v in p[order][::-1]], textposition="outside"))
    fig.update_layout(height=40 + 34 * len(order), margin=dict(l=10, r=40, t=10, b=10), xaxis=dict(range=[0, 1.15], visible=False),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def which_models():
    return [MODELS[m] for m in st.session_state.get("models", [list(MODELS)[0]])] or ["flyformer"]


def columns_for(keys):
    return st.columns(len(keys), gap="large") if len(keys) > 1 else [st.container()]


def note_examples():
    ex = {"Discharge-style case (CodiEsp)": EXAMPLES["codiesp"][0]["text"], "Second case (CodiEsp)": EXAMPLES["codiesp"][1]["text"]}
    ex.update({f"Transcription: {e['label']} {i + 1} (MTSamples)": e["text"] for i, e in enumerate(EXAMPLES["mtsamples"])})
    return ex


SENT_EX = {  # written for this app as examples
    "Positive review": "A warm, funny and beautifully acted film that never loses its heart.",
    "Negative review": "The plot drags, the jokes fall flat and the ending makes no sense at all.",
    "Mixed review": "The visuals are stunning, but the story is thin and the characters are forgettable.",
    "Patient feedback": "The nurses were kind and explained everything, though the wait in the clinic was far too long.",
}


# ============================================================================ sidebar
with st.sidebar:
    st.markdown("### FlyBrain NLP Playground")
    st.caption("A language model whose computation runs through 64 neuron populations of the male fruit-fly brain.")
    st.multiselect("Models", list(MODELS), default=[list(MODELS)[0]], key="models",
                   help="Pick both to compare the fly-wired model with a transformer of the same size, trained the same way.")
    st.caption(f"Running on {'GPU' if DEV == 'cuda' else 'CPU'}.")
    st.divider()
    st.markdown("**Held-out scores (1 seed)**")
    st.dataframe(pd.DataFrame({"Task": ["Sentiment (SST-2)", "Specialty (MTSamples)", "ICD-10 micro F1", "Summary ROUGE-L"],
                               "FlyFormer": [0.646, 0.798, 0.193, 0.309], "Transformer": [0.705, 0.835, 0.285, 0.344]}).set_index("Task"),
                 width="stretch")
    st.warning("Research prototype, not a medical device. Clinical outputs must be checked by a qualified person.")

BRAIN_SVG = ('<svg viewBox="0 0 120 110" aria-hidden="true"><g fill="#f6d3e0" stroke="#c2185b" stroke-width="2">'
             '<ellipse cx="18" cy="38" rx="15" ry="26"/><ellipse cx="102" cy="38" rx="15" ry="26"/><ellipse cx="60" cy="36" rx="36" ry="24"/>'
             '<rect x="54" y="58" width="12" height="12" rx="5"/><ellipse cx="60" cy="88" rx="14" ry="19"/></g>'
             '<g fill="#c2185b"><circle cx="48" cy="30" r="4"/><circle cx="66" cy="26" r="3"/><circle cx="74" cy="42" r="4"/><circle cx="56" cy="44" r="3"/>'
             '<circle cx="16" cy="34" r="3"/><circle cx="104" cy="44" r="3"/><circle cx="60" cy="86" r="3"/><circle cx="60" cy="64" r="2.5"/></g></svg>')
st.markdown('<div class="hero">' + BRAIN_SVG + '<div><h1>FlyBrain NLP Playground</h1><p>Type or paste text, pick a task, and see what a fly-wired language model makes of it, '
            'where it looked, and how its brain populations lit up. About 100M parameters, fine-tuned on public data '
            '(SST-2, MTSamples, CodiEsp).</p></div></div>', unsafe_allow_html=True)

with st.spinner("Loading model weights (first visit only)…"):
    for k in which_models():
        load_model(k)

tabs = st.tabs(["Sentiment", "Summarize", "Clinical specialty", "ICD-10 coding", "Similar notes", "Brain view", "Batch", "About"])

# ============================================================================ sentiment
with tabs[0]:
    st.markdown("Positive or negative tone. The head was trained on film reviews (SST-2), so short opinions work best.")
    pick = st.selectbox("Example", list(SENT_EX), key="s_pick")
    text = st.text_area("Text", value=SENT_EX[pick], height=110, key=f"s_text_{pick}")
    if st.button("Analyse sentiment", type="primary", key="s_go") and text.strip():
        keys = which_models()
        for col, k in zip(columns_for(keys), keys):
            with col:
                p, att, toks, dt = classify(k, "sentiment", text)
                lab = "Positive" if p[1] >= .5 else "Negative"
                st.markdown(f"#### {NAME[k]}")
                st.metric("Sentiment", lab, f"{max(p):.0%} confident", delta_color="off")
                st.progress(float(p[1]), text=f"positive {p[1]:.0%}")
                st.markdown("**Where it looked** (darker = more weight in the sentiment head)")
                st.markdown(evidence(toks, att), unsafe_allow_html=True)
                st.caption(f"{len(toks)} tokens · {dt * 1000:.0f} ms")

# ============================================================================ summarize
with tabs[1]:
    st.markdown("A one-line summary written token by token. It was trained to write MTSamples' one-line descriptions of medical "
                "transcriptions, so it does best on clinical notes; on other text it tends to copy the opening.")
    ex = note_examples()
    pick = st.selectbox("Example", list(ex), index=2, key="m_pick")
    text = st.text_area("Text", value=ex[pick], height=220, key=f"m_text_{pick}")
    mx = st.slider("Longest summary (tokens)", 10, 80, 40, key="m_len")
    if st.button("Summarize", type="primary", key="m_go") and text.strip():
        keys = which_models()
        for col, k in zip(columns_for(keys), keys):
            with col, st.spinner(f"{NAME[k]} is writing…"):
                s, steps, n, dt = summarize(k, text, mx)
                st.markdown(f"#### {NAME[k]}")
                st.success(s or "(no summary produced)")
                st.caption(f"read {n} tokens · wrote {len(steps)} · {dt:.1f} s")
                with st.expander("Each step's top 5 candidates"):
                    st.dataframe(steps, hide_index=True, width="stretch")

# ============================================================================ specialty
with tabs[2]:
    st.markdown("Which of 10 medical specialties a transcription belongs to (trained on MTSamples).")
    ex = note_examples()
    pick = st.selectbox("Example", list(ex), index=2, key="c_pick")
    text = st.text_area("Clinical text", value=ex[pick], height=220, key=f"c_text_{pick}")
    if st.button("Classify", type="primary", key="c_go") and text.strip():
        keys = which_models()
        for col, k in zip(columns_for(keys), keys):
            with col:
                p, att, toks, dt = classify(k, "specialty", text)
                labels = load_model(k)[2]["labels"]["specialty"]
                st.markdown(f"#### {NAME[k]}")
                st.plotly_chart(prob_bars(labels, p, k), width="stretch", key=f"c_fig_{k}")
                with st.expander("Where it looked"):
                    st.markdown(evidence(toks, att), unsafe_allow_html=True)
                st.caption(f"{len(toks)} tokens · {dt * 1000:.0f} ms")

# ============================================================================ ICD
with tabs[3]:
    st.markdown("ICD-10-CM category suggestions (first three characters) for a case report, from 393 categories seen in CodiEsp. "
                "The model reads up to 3 × 512 tokens.")
    ex = note_examples()
    pick = st.selectbox("Example", list(ex), index=0, key="i_pick")
    text = st.text_area("Case text", value=ex[pick], height=220, key=f"i_text_{pick}")
    gold = {"Discharge-style case (CodiEsp)": EXAMPLES["codiesp"][0]["codes"], "Second case (CodiEsp)": EXAMPLES["codiesp"][1]["codes"]}.get(pick)
    if gold:
        st.caption("Gold categories for this public case: " + ", ".join(gold))
    if st.button("Suggest codes", type="primary", key="i_go") and text.strip():
        keys = which_models()
        for col, k in zip(columns_for(keys), keys):
            with col:
                df, thr, n, dt = icd(k, text)
                if gold:
                    df.insert(1, "in gold", df.code.isin(gold))
                st.markdown(f"#### {NAME[k]}")
                st.dataframe(df, hide_index=True, width="stretch",
                             column_config={"probability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
                st.caption(f"threshold {thr:.2f} · {n} tokens · {dt * 1000:.0f} ms")

# ============================================================================ similar notes
with tabs[4]:
    idx, vmeta, fv = vector_index()
    st.markdown(f"Find the most similar of {len(vmeta):,} public MTSamples transcriptions. Each note is stored as one 512-number vector "
                f"from the model's specialty head, in an open-source FAISS {fv} index; search ranks by cosine similarity.")
    ex = note_examples()
    pick = st.selectbox("Example", list(ex), index=3, key="v_pick")
    text = st.text_area("Query text", value=ex[pick], height=160, key=f"v_text_{pick}")
    k_nn = st.slider("Results", 3, 15, 6, key="v_k")
    if st.button("Search", type="primary", key="v_go") and text.strip():
        keys = which_models()
        for col, k in zip(columns_for(keys), keys):
            with col:
                D, I = idx[k].search(embed(k, text), k_nn)
                res = vmeta.iloc[I[0]].assign(similarity=D[0].round(3))
                vote = res.specialty.value_counts()
                st.markdown(f"#### {NAME[k]}")
                st.write(f"Neighbours vote: **{vote.index[0]}** ({vote.iloc[0]} of {k_nn})")
                st.dataframe(res[["similarity", "specialty", "description"]], hide_index=True, width="stretch")
                with st.expander("Read the closest note"):
                    st.write(res.text.iloc[0] + "…")

# ============================================================================ brain view
with tabs[5]:
    st.markdown("How strongly each of FlyFormer's 64 brain populations responds while it reads your text. A token enters only "
                "through the 10 sensory populations; after 9 synaptic hops the 8 descending populations are read out.")
    text = st.text_area("Text", value=SENT_EX["Patient feedback"], height=110, key="b_text")
    if st.button("Show brain activity", type="primary", key="b_go") and text.strip():
        S, toks = brain_activity(text)
        st.session_state["b_res"] = (S, toks)
    if "b_res" in st.session_state:
        S, toks = st.session_state["b_res"]
        hop = st.slider("After hop (0 = input only)", 0, S.shape[0] - 1, S.shape[0] - 1, key="b_hop")
        c1, c2 = st.columns([1.5, 1], gap="large")
        with c1:
            st.plotly_chart(brain_figure(S[hop].mean(1), f"Brain after hop {hop}, mean over tokens"), width="stretch", key="b_brain")
            st.caption("Schematic: populations sit in the region of their main neuron class. Blue rings: sensory input. Dark rings: descending output.")
        with c2:
            mean = S.mean(2)                                                        # [hop, P]
            top = np.argsort(-mean[hop])[:8]
            fig2 = go.Figure([go.Scatter(x=list(range(S.shape[0])), y=mean[:, p], name=POP_NAMES[p], mode="lines+markers") for p in top])
            fig2.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), title="Most active populations across hops",
                               xaxis_title="hop", yaxis_title="mean RMS", legend=dict(font=dict(size=10)), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig2, width="stretch", key="b_lines")
            st.caption("RMS of each population's 48-number state vector. Rows are named after the most common neuron class or type in the population.")
        with st.expander("Every population, every token (heatmap)"):
            M = S[hop]
            fig = go.Figure(go.Heatmap(z=M, x=[f"{i}:{t}" for i, t in enumerate(toks)], y=POP_NAMES, colorscale=[[0, "#ffffff"], [.4, "#f4b6cc"], [1, "#9c0f47"]],
                                       colorbar=dict(title="RMS")))
            fig.update_layout(height=900, margin=dict(l=10, r=10, t=30, b=10), title=f"Population state per token, after hop {hop}",
                              yaxis=dict(autorange="reversed", tickfont=dict(size=10)), xaxis=dict(tickfont=dict(size=10)),
                              paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch", key="b_heat")

# ============================================================================ batch
with tabs[6]:
    st.markdown("Upload a CSV with a `text` column. Each row gets the tasks you tick; download the result as CSV.")
    up = st.file_uploader("CSV file", type=["csv"], key="x_up")
    tasks = st.multiselect("Tasks", ["sentiment", "specialty", "icd", "summary"], default=["sentiment", "specialty"], key="x_tasks")
    if up is not None:
        df = pd.read_csv(up)
        if "text" not in df.columns:
            st.error("The file needs a column named text.")
        else:
            df = df.head(200)
            st.caption(f"{len(df)} rows (the first 200 are used).")
            if st.button("Run batch", type="primary", key="x_go"):
                bar = st.progress(0.0)
                rows = []
                for i, t in enumerate(df.text.astype(str)):
                    row = {}
                    for k in which_models():
                        tag = "fly" if k == "flyformer" else "tf"
                        if "sentiment" in tasks:
                            p, *_ = classify(k, "sentiment", t)
                            row[f"{tag}_sentiment"], row[f"{tag}_positive_p"] = ("positive" if p[1] >= .5 else "negative"), round(float(p[1]), 3)
                        if "specialty" in tasks:
                            p, *_ = classify(k, "specialty", t)
                            row[f"{tag}_specialty"] = load_model(k)[2]["labels"]["specialty"][int(p.argmax())]
                        if "icd" in tasks:
                            d, *_ = icd(k, t)
                            row[f"{tag}_icd"] = " ".join(d[d["above threshold"]].code)
                        if "summary" in tasks:
                            row[f"{tag}_summary"] = summarize(k, t, 32)[0]
                    rows.append(row)
                    bar.progress((i + 1) / len(df))
                out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
                st.dataframe(out, width="stretch")
                st.download_button("Download results (CSV)", out.to_csv(index=False), "flybrain_results.csv", "text/csv")

# ============================================================================ about
with tabs[7]:
    st.markdown("""
**What the model is.** FlyFormer (99.8M parameters) replaces a transformer's hidden layers with 64 neuron populations from the
male *Drosophila* central nervous system (166,700 neurons, coarse-grained). Each token is written into the 10 sensory
populations; 9 synaptic hops each run attention over earlier tokens inside every population, then attention between
populations along the 521 strongest real connections; the 8 descending-neuron populations are read out. The control is a
5-layer transformer of the same size (98.8M), pretrained on the same 300M tokens and fine-tuned with the same recipe.

**What it can and cannot do.** The task heads were trained only on SST-2 (film-review sentiment), MTSamples (specialty and
one-line descriptions) and CodiEsp (ICD-10 categories). Other tasks, such as translation, question answering or entity
extraction, have no trained head here. On every held-out score so far the transformer is ahead (sidebar, 1 seed each).

**Data.** Public data only. Nothing you type is stored by this app.
""")
