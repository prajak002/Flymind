"""
FlyMind Clinical: ICD-10-CM coding, specialty triage, sentiment and summaries from a language model whose
core is wired like the male fruit-fly connectome (FlyFormer), with a size-matched transformer as control.

Weights are pulled at start-up from the Hugging Face model repo in FLYMIND_REPO (default Pras13/flymind-clinical).
Run locally:  streamlit run app.py
Research prototype, not a medical device: every suggested code needs review by a certified coder.
"""
import io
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

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
import flytasks as ft  # noqa: E402
import flyqira as fq  # noqa: E402

REPO = os.environ.get("FLYMIND_REPO", "Pras13/flymind-clinical")
LOCAL = os.environ.get("FLYMIND_LOCAL", "")          # optional folder holding the same files, for offline runs
torch.set_num_threads(max(1, os.cpu_count() or 1))
torch.set_grad_enabled(False)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

st.set_page_config(page_title="FlyMind Clinical", page_icon="assets/icon.png" if os.path.exists(os.path.join(ROOT, "assets/icon.png")) else None,
                   layout="wide", initial_sidebar_state="expanded")

MODELS = {"FlyFormer (fly connectome)": "flyformer", "Transformer-5L (control)": "transformer"}
COLORS = {"flyformer": "#e0457b", "transformer": "#1240e0"}
st.markdown("""<style>
.block-container{padding-top:1.4rem;max-width:1400px}
h1,h2,h3{font-family:'Space Grotesk',Inter,sans-serif;letter-spacing:-.01em}
.hero{background:#1240e0;color:#fff;border-radius:14px;padding:18px 22px;margin-bottom:14px}
.hero h1{color:#fff;font-size:30px;margin:0 0 4px}
.hero p{margin:0;opacity:.9;font-size:15px}
.pill{display:inline-block;background:#eef2ff;color:#1240e0;border-radius:999px;padding:2px 10px;font-size:13px;font-weight:600;margin:0 6px 6px 0}
.codechip{display:inline-block;background:#1240e0;color:#fff;border-radius:999px;padding:3px 11px;font:600 14px ui-monospace,Consolas,monospace;margin:0 6px 6px 0}
.small{font-size:13px;color:#5b6280}
</style>""", unsafe_allow_html=True)


# ============================================================================ loading
def fetch(name):
    if LOCAL and os.path.exists(os.path.join(LOCAL, name)):
        return os.path.join(LOCAL, name)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, name)


@st.cache_resource(show_spinner=False)
def graph_dir():
    """FlyFormer needs only the cached 64-population graph, which lives next to the weights."""
    p = fetch("popgraph_P64_k8_min5_sub0_v1_real.npz")
    return os.path.dirname(p)


@st.cache_resource(show_spinner=False)
def load_model(key):
    ck = torch.load(fetch(f"{key}_tasks.pt"), map_location="cpu", weights_only=False)
    gd = graph_dir()
    a = Namespace(**ck["args"]); a.data_dir = gd
    tok = ft.fm.load_tokenizer()
    cls = getattr(ft.fm, ft.fm.ARCHS[a.arch])
    bb = cls(None, a, len(tok))
    bb.load_state_dict(ck["backbone"])
    tm = ft.TaskModel(bb.eval(), len(ck["labels"]["icd"]), len(ck["labels"]["specialty"]))
    tm.heads.load_state_dict(ck["heads"])
    return tok, tm.to(DEV).eval(), {k: ck[k] for k in ("labels", "task_args", "metrics", "args")}


@st.cache_resource(show_spinner=False)
def load_qira(hop):
    Q = torch.load(fetch(f"flyformer_qira_hop{hop}.pt"), map_location=DEV, weights_only=False)
    return Q


@st.cache_data
def assets():
    j = lambda n: json.load(open(os.path.join(ROOT, "assets", n), encoding="utf-8"))
    return j("icd10cm_categories.json"), j("popgraph.json"), j("examples.json"), j("results.json")


ICD_NAMES, POPG, EXAMPLES, RESULTS = assets()


# ============================================================================ inference
class Halted:
    """Classification through QIRA-Fly: a share b of tokens stops after hop d and is carried up by ridge maps."""

    def __init__(self, tm, Q, b):
        self.tm, self.Q, self.d, self.b = tm, Q, int(Q["info"]["hop"]), b

    def classify(self, task, ids, valid):
        r = torch.zeros_like(ids); r[:, 0] = 1
        f, keep = fq.run_halted(self.tm.bb, ids, r, self.d, self.b, "transport", "learned", self.Q)
        return self.tm.heads[task](self.tm.bb.norm(f), valid & keep)


def eos_of(tok):
    return tok.convert_tokens_to_ids("<|endoftext|>")


def generate(bb, prompt, max_new, eos, penalty=1.3):
    """Greedy decoding with a no-repeat-trigram rule and a repetition penalty (small models loop otherwise)."""
    ids = torch.tensor([prompt], device=DEV)
    out = []
    for _ in range(max_new):
        r = torch.zeros_like(ids); r[:, 0] = 1
        f, _, _ = bb.run(ids, r)
        lg = bb.logits(f[-1]).float().view(-1)
        if out:
            seen = torch.tensor(sorted(set(out)), device=DEV)
            lg[seen] = torch.where(lg[seen] > 0, lg[seen] / penalty, lg[seen] * penalty)
        if len(out) >= 2:
            for i in range(len(out) - 2):
                if out[i] == out[-2] and out[i + 1] == out[-1]:
                    lg[out[i + 2]] = float("-inf")
        nxt = int(lg.argmax())
        if nxt == eos:
            break
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], device=DEV)], 1)
    return out


def predict(key, text, fast=None, want_summary=True, max_new=40):
    tok, tm, meta = load_model(key)
    ta = Namespace(**meta["task_args"])
    eos = eos_of(tok)
    runner = fast or tm
    out, t = {}, {}
    s = time.perf_counter()
    ids = ft.encode(tok, [text], ta.icd_len * ta.icd_chunks)
    p = torch.sigmoid(ft.icd_logits(runner, ids, ta.icd_len, ta.icd_chunks, eos, DEV).float())[0].cpu().numpy()
    out["icd"], out["icd_thr"], out["n_tokens"] = p, float(meta["metrics"]["icd"]["threshold"]), len(ids[0])
    t["ICD"] = time.perf_counter() - s
    for task in ("specialty", "sentiment"):
        s = time.perf_counter()
        x, v = ft.pad(ft.encode(tok, [text], ta.cls_len), eos, DEV)
        out[task] = torch.softmax(runner.classify(task, x, v).float(), -1)[0].cpu().numpy()
        t[task.capitalize()] = time.perf_counter() - s
    if want_summary:
        s = time.perf_counter()
        src, _ = ft.sum_example(tok, text, "", eos, ta.sum_src, ta.sum_tgt)
        out["summary"] = tok.decode(generate(tm.bb, src, max_new, eos)).strip()
        t["Summary"] = time.perf_counter() - s
    out["timing"] = t
    return out


def activity(text):
    """RMS state of every population after every synaptic hop, for this note (FlyFormer only)."""
    tok, tm, meta = load_model("flyformer")
    acts = []
    hooks = [b.register_forward_hook(lambda m, i, o: acts.append(o.float().pow(2).mean(-1).sqrt().mean((1, 2)).cpu().numpy()))
             for b in tm.bb.blocks]
    try:
        x, v = ft.pad(ft.encode(tok, [text], 384), eos_of(tok), DEV)
        tm.features(x, v)
    finally:
        for h in hooks:
            h.remove()
    return np.stack(acts)


def codes_table(key, res, k=12):
    labels = load_model(key)[2]["labels"]["icd"]
    p, thr = res["icd"], res["icd_thr"]
    top = np.argsort(-p)[:k]
    return pd.DataFrame({"accept": p[top] >= thr, "code": [labels[i] for i in top],
                         "description": [ICD_NAMES.get(labels[i], "") for i in top], "confidence": p[top].round(3)})


# ============================================================================ sidebar
with st.sidebar:
    st.markdown("### FlyMind Clinical")
    st.caption("Clinical NLP on a language model wired like a fruit-fly brain.")
    model_label = st.radio("Model", list(MODELS), index=0)
    KEY = MODELS[model_label]
    FAST_CFG = None
    if KEY == "flyformer":
        if st.toggle("Fast prefill (QIRA-Fly)", value=False,
                     help="After a chosen hop, most tokens stop updating. Their later states are carried up by "
                          "closed-form maps, one per population. This is quicker but less accurate on ICD."):
            hop = st.select_slider("Halting hop", options=[4, 6], value=6)
            share = st.slider("Tokens halted", 0.5, 0.9, 0.8, 0.1)
            FAST_CFG = (hop, share)
    want_sum = st.toggle("Generate a summary", value=True, help="Greedy generation adds a few seconds on CPU.")
    st.divider()
    m = RESULTS["clinical"]
    st.markdown("**Held-out scores**")
    st.dataframe(pd.DataFrame(m["rows"], columns=m["cols"]).set_index("Metric"), width="stretch")
    st.warning("Research prototype, not a medical device. A certified coder must review every code.", icon="⚠️")


def get_fast():
    if KEY != "flyformer" or FAST_CFG is None:
        return None
    return Halted(load_model("flyformer")[1], load_qira(FAST_CFG[0]), FAST_CFG[1])


with st.spinner("Loading the model weights (first visit only, about 30 s)…"):
    load_model(KEY)

st.markdown(f"""<div class="hero"><h1>FlyMind Clinical</h1><p>Paste a clinical note to get ICD-10-CM category suggestions, a specialty,
the tone and a one-line summary. The model is <b>{model_label}</b>, about 100M parameters, running on {"GPU" if DEV == "cuda" else "CPU"}.</p></div>""",
            unsafe_allow_html=True)

tab_note, tab_cmp, tab_batch, tab_brain, tab_res, tab_card = st.tabs(
    ["Code a note", "Compare models", "Batch to Excel", "Inside the fly brain", "Results", "Model card"])

# ============================================================================ code a note
EX = {f"CodiEsp case {i + 1}": e["text"] for i, e in enumerate(EXAMPLES["codiesp"])}
EX.update({f"MTSamples: {e['label']}": e["text"] for e in EXAMPLES["mtsamples"]})
GOLD = {f"CodiEsp case {i + 1}": e["codes"] for i, e in enumerate(EXAMPLES["codiesp"])}

with tab_note:
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        pick = st.selectbox("Start from an example, or paste your own note below", ["(my own note)"] + list(EX), index=1)
        if st.session_state.get("_pick") != pick:
            st.session_state["_pick"] = pick
            st.session_state["note"] = EX.get(pick, st.session_state.get("note", ""))
        note = st.text_area("Clinical note", key="note", height=360, placeholder="Paste a discharge summary, case report or transcription…")
        go_btn = st.button("Analyse note", type="primary", width="stretch")
        if pick in GOLD:
            st.caption("Gold ICD-10-CM categories for this public case: " + ", ".join(GOLD[pick]))
    with right:
        if go_btn and note.strip():
            with st.spinner("Reading the note…"):
                st.session_state["res"] = (KEY, FAST_CFG, note, predict(KEY, note, get_fast(), want_sum))
        r = st.session_state.get("res")
        if not r:
            st.info("Pick an example or paste a note, then press **Analyse note**.")
        else:
            rkey, rfast, rnote, res = r
            if rnote != note or rkey != KEY:
                st.caption("Results below are for the previous note or model. Press Analyse to refresh.")
            st.markdown("#### ICD-10-CM suggestions")
            df = codes_table(rkey, res)
            ed = st.data_editor(df, hide_index=True, width="stretch", key=f"ed_{hash(rnote)}_{rkey}",
                                column_config={"accept": st.column_config.CheckboxColumn("Accept", width="small"),
                                               "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f")},
                                disabled=["code", "description", "confidence"])
            final = ed[ed.accept].code.tolist()
            st.markdown("**Final codes** " + (" ".join(f'<span class="codechip">{c}</span>' for c in final) or "<span class='small'>none accepted</span>"),
                        unsafe_allow_html=True)
            st.download_button("Download codes (CSV)", ed[ed.accept].drop(columns="accept").to_csv(index=False),
                               "flymind_codes.csv", "text/csv")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### Specialty")
                lab = load_model(rkey)[2]["labels"]["specialty"]
                sp = pd.Series(res["specialty"], index=lab).sort_values(ascending=False).head(4)
                for name, v in sp.items():
                    st.progress(float(v), text=f"{name} · {v:.0%}")
            with c2:
                st.markdown("#### Tone")
                pos = float(res["sentiment"][1])
                st.metric("Sentiment", "Positive" if pos >= .5 else "Negative", f"{max(pos, 1 - pos):.0%} confident", delta_color="off")
            if "summary" in res:
                st.markdown("#### Summary")
                st.success(res["summary"] or "(the model produced no summary)")
            tt = res["timing"]
            st.caption(" · ".join(f"{k} {v * 1000:.0f} ms" for k, v in tt.items()) + f" · {res['n_tokens']} tokens · threshold {res['icd_thr']:.2f}"
                       + (f" · QIRA-Fly hop {rfast[0]}, {rfast[1]:.0%} halted" if rfast else ""))

# ============================================================================ compare
with tab_cmp:
    st.markdown("Run both backbones on the same note to see where the fly-wired model agrees with the transformer, and where it differs.")
    cnote = st.text_area("Note", value=list(EX.values())[0], height=200, key="cmp_note")
    if st.button("Compare", type="primary"):
        cols = st.columns(2, gap="large")
        for col, (lab_, key) in zip(cols, MODELS.items()):
            with col, st.spinner(f"{lab_}…"):
                load_model(key)
                res = predict(key, cnote, None, False)
                st.markdown(f"#### {lab_}")
                st.dataframe(codes_table(key, res, 8).drop(columns="accept"), hide_index=True, width="stretch",
                             column_config={"confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
                spl = load_model(key)[2]["labels"]["specialty"]
                st.write(f"Specialty: **{spl[int(res['specialty'].argmax())]}** · tone: **{'positive' if res['sentiment'][1] >= .5 else 'negative'}**")
                st.caption(f"ICD pass {res['timing']['ICD'] * 1000:.0f} ms on {DEV.upper()}")

# ============================================================================ batch
with tab_batch:
    st.markdown("Upload a CSV with a `text` column, or several .txt notes. You get one Excel workbook back, with codes, specialty and tone for every note.")
    ups = st.file_uploader("Notes", type=["csv", "txt"], accept_multiple_files=True)
    bsum = st.checkbox("Include summaries (slower)", value=False)
    if ups and st.button("Run batch", type="primary"):
        texts, names = [], []
        for u in ups:
            if u.name.lower().endswith(".csv"):
                d = pd.read_csv(u)
                col = "text" if "text" in d.columns else d.columns[0]
                texts += d[col].astype(str).tolist(); names += [f"{u.name}#{i + 1}" for i in range(len(d))]
            else:
                texts.append(u.read().decode("utf-8", "replace")); names.append(u.name)
        texts, names = texts[:200], names[:200]
        bar, rows, t0 = st.progress(0.0, text="Starting…"), [], time.time()
        labels, spl = load_model(KEY)[2]["labels"]["icd"], load_model(KEY)[2]["labels"]["specialty"]
        for i, t in enumerate(texts):
            res = predict(KEY, t, get_fast(), bsum)
            sel = [labels[j] for j in np.argsort(-res["icd"]) if res["icd"][j] >= res["icd_thr"]][:15]
            rows.append({"note": names[i], "icd10_categories": "; ".join(sel), "descriptions": "; ".join(ICD_NAMES.get(c, "") for c in sel),
                         "top_confidence": round(float(res["icd"].max()), 3), "specialty": spl[int(res["specialty"].argmax())],
                         "specialty_conf": round(float(res["specialty"].max()), 3),
                         "tone": "positive" if res["sentiment"][1] >= .5 else "negative", **({"summary": res["summary"]} if bsum else {}),
                         "text": t[:3000]})
            bar.progress((i + 1) / len(texts), text=f"{i + 1} of {len(texts)} notes")
        out = pd.DataFrame(rows)
        st.dataframe(out.drop(columns="text"), width="stretch", hide_index=True)
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            out.to_excel(xw, sheet_name="Predictions", index=False)
            pd.DataFrame({"field": ["model", "notes", "seconds", "qira", "disclaimer"],
                          "value": [model_label, len(out), round(time.time() - t0, 1), str(FAST_CFG),
                                    "Research prototype: codes need review by a certified coder."]}).to_excel(xw, sheet_name="Run info", index=False)
        st.download_button("Download Excel", buf.getvalue(), "flymind_batch.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")

# ============================================================================ brain
REGION = {"ol": (.15, .30, .12, .17), "olR": (.85, .30, .12, .17), "cb": (.5, .28, .22, .16), "neck": (.5, .53, .12, .035), "vnc": (.5, .77, .13, .18)}


def layout():
    groups = {"ol": [], "cb": [], "vnc": [], "neck": []}
    for p in POPG["pops"]:
        s = (p["lab"].get("superclass") or [[""]])[0][0]
        g = "neck" if p["role"] == "output" else "ol" if s.startswith(("ol", "visual")) else "vnc" if s.startswith("vnc") or s == "ascending_neuron" else "cb"
        groups[g].append(p["id"])
    pos = {}
    for g, ids in groups.items():
        parts = [(ids[0::2], "ol"), (ids[1::2], "olR")] if g == "ol" else [(ids, g)]
        for sub, reg in parts:
            cx, cy, rx, ry = REGION[reg]
            for k, i in enumerate(sub):
                a, r = k * 2.39996 + len(reg), math.sqrt((k + .5) / max(1, len(sub)))
                pos[i] = (cx + math.cos(a) * r * rx, 1 - (cy + math.sin(a) * r * ry))
    return pos


def name_of(p):
    c = (p["lab"].get("class") or [[None]])[0][0]
    s = (p["lab"].get("superclass") or [[""]])[0][0]
    return (c if c and c != "None" else s).replace("_", " ")


with tab_brain:
    st.markdown("FlyFormer's state is 64 populations taken from the male *Drosophila* CNS (166,700 neurons). A token enters only at the "
                "**sensory** populations (pink), moves only along the **521 real projections**, and is read out only from the **descending** populations (blue). "
                "Press play to watch a note's activity spread hop by hop.")
    bnote = st.text_area("Note to trace", value=list(EX.values())[0][:900], height=120, key="brain_note")
    pos = layout()
    roles = {p["id"]: p["role"] for p in POPG["pops"]}
    rc = {"input": "#e0457b", "output": "#1240e0", "mod": "#f2a93b", "other": "#8b93b3"}
    ex_, ey_ = [], []
    for s, d, w, dl in POPG["edges"]:
        ex_ += [pos[s][0], pos[d][0], None]; ey_ += [pos[s][1], pos[d][1], None]
    hover = [f"Population {p['id']} · {p['role']}<br>{p['n']:,} neurons, mostly {name_of(p)}" for p in POPG["pops"]]
    xs, ys = [pos[i][0] for i in range(64)], [pos[i][1] for i in range(64)]
    base = [6 + math.sqrt(p["n"]) / 9 for p in POPG["pops"]]
    if st.button("Trace this note", type="primary") or "act" not in st.session_state:
        with st.spinner("Running FlyFormer and recording every hop…"):
            st.session_state["act"] = activity(bnote)
    A = st.session_state["act"][:, :64]
    A = A / (A.max(axis=1, keepdims=True) + 1e-9)
    frames = [go.Frame(name=f"hop {h + 1}", traces=[1], data=[go.Scatter(x=xs, y=ys, marker=dict(size=[b * (0.6 + 1.2 * a) for b, a in zip(base, A[h])],
              color=A[h], colorscale=[[0, "#dfe3f3"], [.5, "#f59ab6"], [1, "#e0457b"]], cmin=0, cmax=1, line=dict(color=[rc[roles[i]] for i in range(64)], width=2)))])
              for h in range(len(A))]
    fig = go.Figure(data=[go.Scatter(x=ex_, y=ey_, mode="lines", line=dict(color="rgba(120,130,170,.18)", width=1), hoverinfo="skip"),
                          go.Scatter(x=xs, y=ys, mode="markers", text=hover, hoverinfo="text",
                                     marker=dict(size=base, color=A[0], colorscale=[[0, "#dfe3f3"], [.5, "#f59ab6"], [1, "#e0457b"]], cmin=0, cmax=1,
                                                 line=dict(color=[rc[roles[i]] for i in range(64)], width=2)))],
                    frames=frames)
    for t, x, y in [("optic lobe", .15, .47), ("central brain", .5, .95), ("optic lobe", .85, .47), ("descending", .5, .40), ("ventral nerve cord", .5, .0)]:
        fig.add_annotation(x=x, y=y, text=t, showarrow=False, font=dict(color="#5b6280", size=13))
    fig.update_layout(height=620, showlegend=False, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="#fbfbff",
                      xaxis=dict(visible=False, range=[-.02, 1.02]), yaxis=dict(visible=False, range=[-.04, 1.02], scaleanchor="x", scaleratio=.8),
                      updatemenus=[dict(type="buttons", x=0, y=1.02, xanchor="left", buttons=[dict(label="▶ Play hops", method="animate",
                                   args=[None, dict(frame=dict(duration=700, redraw=True), fromcurrent=True, transition=dict(duration=300))])])],
                      sliders=[dict(active=0, x=.12, len=.85, y=1.04, currentvalue=dict(prefix=""), steps=[dict(label=f"hop {h + 1}", method="animate",
                               args=[[f"hop {h + 1}"], dict(mode="immediate", frame=dict(duration=0, redraw=True))]) for h in range(len(A))])])
    st.plotly_chart(fig, width="stretch")
    st.caption("Node size and colour show each population's activity relative to the most active one at that hop. Outline colour gives the role: "
               "sensory (pink), descending (blue), modulatory (orange), intrinsic (grey). Hover a node to see what it is made of.")

# ============================================================================ results
with tab_res:
    R = RESULTS
    st.markdown("#### Language modelling: bits per byte, lower is better")
    c1, c2 = st.columns(2, gap="large")
    for col, (title, d) in zip((c1, c2), (("10M tokens (Track A, 49k vocab)", R["trackA"]), ("300M tokens (about 100M params each)", R["s300m"]))):
        with col:
            fig = go.Figure()
            for name, vals in d["series"].items():
                fig.add_bar(name=name, x=d["corpora"], y=vals, marker_color="#e0457b" if "Fly" in name else ("#1240e0" if "5L" in name else "#8fa5f5"))
            fig.update_layout(title=title, barmode="group", height=380, margin=dict(t=50, l=10, r=10, b=10), legend=dict(orientation="h", y=-.15))
            st.plotly_chart(fig, width="stretch")
    c3, c4 = st.columns(2, gap="large")
    with c3:
        p = R["probe"]
        fig = go.Figure([go.Scatter(x=p["tokens"], y=p[k], name=k, mode="lines+markers", line=dict(color="#e0457b" if "Fly" in k else "#1240e0", width=3))
                         for k in ("FlyFormer", "Transformer-5L")])
        fig.update_layout(title="Probe answer NLL as training grows (lower is better)", height=360, margin=dict(t=50, l=10, r=10, b=10),
                          xaxis=dict(type="category", title="pretraining tokens"), yaxis=dict(range=[1.5, 4]))
        st.plotly_chart(fig, width="stretch")
    with c4:
        q = R["qira"]
        fig = go.Figure([go.Bar(x=q["labels"], y=q["speedup"], marker_color="#e0457b", text=[f"{v:.2f}×" for v in q["speedup"]], textposition="outside")])
        fig.update_layout(title="QIRA-Fly prefill speedup, halting after hop 4", height=360, margin=dict(t=50, l=10, r=10, b=10), yaxis=dict(range=[0, 1.8]))
        st.plotly_chart(fig, width="stretch")
    st.markdown("#### Inference cost per 512-token note")
    st.dataframe(pd.DataFrame(R["cost"]["rows"], columns=R["cost"]["cols"]), hide_index=True, width="stretch")
    st.caption("One seed per run. The full write-up, caveats and reproduction scripts are at github.com/prajak002/Flymind.")

# ============================================================================ model card
with tab_card:
    meta = load_model(KEY)[2]
    st.markdown(f"""
#### {model_label}
- **Backbone:** `{meta['args']['arch']}`, preset `{meta['args'].get('preset', '')}`, pretrained on 300M tokens (FineWeb-Edu, Dolma, PMC, Sangraha), Qwen2.5 tokenizer.
- **Heads:** label-query attention pooling. ICD reads up to 3 × 512-token windows and max-pools the logits. Specialty and sentiment read 384 tokens.
- **Connectome:** MaleCNS v1.0 (Janelia, CC-BY 4.0), coarse-grained to 64 populations and 521 Dale-signed projections.

**Training data.** ICD: CodiEsp (CLEF eHealth 2020, CC-BY 4.0), English translation, ICD-10-CM categories with at least 3 training cases.
Specialty and summaries: MTSamples. Sentiment: SST-2. Code names: CMS ICD-10-CM order file.

**Limits.** There are only about 500 coded training cases, so rare categories are unreliable. Translated Spanish case reports
read differently from US discharge notes. Summaries come from a small model and can be wrong. For research and coder assistance only.
Never use these outputs for billing or care decisions without review by a qualified person.
""")
    st.json({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, list)} for k, v in meta["metrics"].items() if isinstance(v, dict)}, expanded=False)
