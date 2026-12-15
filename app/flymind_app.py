"""
FlyMind Clinical - Streamlit app for the FlyFormer clinical models.

  streamlit run app/flymind_app.py --server.port 8501 -- --tasks-dir tasks
  (from your PC: ssh -p <port> root@<host> -L 8501:localhost:8501, then open http://localhost:8501)

Tabs: ICD-10 coding, specialty triage, sentiment, summarization, batch (CSV in -> Excel out), fly wiring, model card.
Research prototype: not a medical device, never use its codes without a certified coder's review.
"""
import argparse
import glob
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import flymind as fm      # noqa: E402
import flytasks as ft     # noqa: E402
import flyqira as fq      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tasks-dir", default=os.path.join(ROOT, "tasks"))
ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "male_cns"))
ARGS, _ = ap.parse_known_args()

st.set_page_config(page_title="FlyMind Clinical", page_icon="🪰", layout="wide")

EXAMPLE = ("A 67-year-old man with a history of type 2 diabetes mellitus, essential hypertension and chronic kidney disease "
           "presented with crushing chest pain radiating to the left arm for two hours. ECG showed ST-segment elevation in "
           "leads II, III and aVF. Troponin was elevated. He was diagnosed with acute inferior myocardial infarction and "
           "underwent percutaneous coronary intervention. He also has hyperlipidemia and is a current smoker.")


# ============================================================================ loading (cached)
@st.cache_resource(show_spinner="Loading the fly-brain model…")
def load(path, devname, half):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    tok, bb, pa = ft.load_backbone_from_tasks(ck, devname, ARGS.data_dir)
    tm = ft.TaskModel(bb, len(ck["labels"]["icd"]), len(ck["labels"]["specialty"]))
    tm.heads.load_state_dict(ck["heads"])
    tm = tm.to(devname).eval()
    if half:
        tm = tm.to(torch.bfloat16)
    return tok, tm, ck


@st.cache_data
def icd_names():
    p = os.path.join(ROOT, "app", "icd10cm_categories.json")
    if os.path.exists(p):
        return json.load(open(p))
    try:
        from huggingface_hub import hf_hub_download
        df = pd.read_csv(hf_hub_download("TachyHealth/International_Classification_Diseases_Clinical_Modification_icd10cm_order_April_2024",
                                         "icd10cm-order-April-2024.csv", repo_type="dataset"))
        d = {r.Code: r["Long Description"] for _, r in df[df.Code.str.len() == 3].iterrows()}
        json.dump(d, open(p, "w"))
        return d
    except Exception:
        return {}


def pop_graph():
    fs = sorted(glob.glob(os.path.join(ARGS.data_dir, "popgraph_P64_*_real.npz")))
    if not fs:
        return None
    z = np.load(fs[0], allow_pickle=True)
    return {k: z[k] for k in z.files}


# ============================================================================ inference helpers
class Halted:
    """Wraps a TaskModel so classification heads read QIRA-Fly features: a fraction b of the tokens halts after
    hop d and is carried up by the closed-form transport maps."""

    def __init__(self, tm, Q, d, b):
        self.tm, self.Q, self.d, self.b = tm, Q, d, b

    def classify(self, task, ids, valid):
        r = torch.zeros_like(ids); r[:, 0] = 1
        f, keep = fq.run_halted(self.tm.bb, ids, r, self.d, self.b, "transport", "learned", self.Q)
        return self.tm.heads[task](self.tm.bb.norm(f), valid & keep)


@st.cache_resource
def load_qira(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.time()
    out = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, (time.time() - t) * 1000


@torch.no_grad()
def run_icd(tok, tm, ck, text, devname):
    ta = argparse.Namespace(**ck["task_args"])
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    ids = ft.encode(tok, [text], ta.icd_len * ta.icd_chunks)
    lg = ft.icd_logits(FAST or tm, ids, ta.icd_len, ta.icd_chunks, eos, devname)
    return torch.sigmoid(lg.float())[0].cpu().numpy(), float(ck["metrics"]["icd"]["threshold"])


@torch.no_grad()
def run_cls(tok, tm, ck, task, text, devname):
    ta = argparse.Namespace(**ck["task_args"])
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    ids, valid = ft.pad(ft.encode(tok, [text], ta.cls_len), eos, devname)
    return torch.softmax((FAST or tm).classify(task, ids, valid).float(), -1)[0].cpu().numpy()


@torch.no_grad()
def run_sum(tok, tm, ck, text, devname, max_new):
    ta = argparse.Namespace(**ck["task_args"])
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    src, _ = ft.sum_example(tok, text, "", eos, ta.sum_src, ta.sum_tgt)
    return tok.decode(ft.greedy(tm.bb, src, devname, max_new, eos)).strip()


@torch.no_grad()
def wiring_activity(tok, tm, text, devname):
    """Mean |state| of every population after every synaptic hop, for this note."""
    if not hasattr(tm.bb, "blocks"):
        return None
    acts = []
    hooks = [b.register_forward_hook(lambda m, i, o: acts.append(o.float().pow(2).mean(-1).sqrt().mean((1, 2)).cpu().numpy()))
             for b in tm.bb.blocks]
    try:
        eos = tok.convert_tokens_to_ids("<|endoftext|>")
        ids, valid = ft.pad(ft.encode(tok, [text], 512), eos, devname)
        tm.features(ids, valid)
    finally:
        for h in hooks:
            h.remove()
    return np.stack(acts)


# ============================================================================ UI
st.sidebar.title("🪰 FlyMind Clinical")
ckpts = sorted(glob.glob(os.path.join(ARGS.tasks_dir, "*", "tasks.pt")))
if not ckpts:
    st.error(f"No trained task models in {ARGS.tasks_dir}. Run `python src/flytasks.py train …` first.")
    st.stop()
names = [os.path.basename(os.path.dirname(p)) for p in ckpts]
default = next((i for i, n in enumerate(names) if "flyformer" in n), 0)
choice = st.sidebar.selectbox("Model", names, index=default)
devs = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
devname = st.sidebar.selectbox("Device", devs)
half = st.sidebar.toggle("bf16 weights (half the memory)", value=devname == "cuda")
tok, tm, ck = load(ckpts[names.index(choice)], devname, half)
m = ck["metrics"]
n_par = sum(p.numel() for p in tm.parameters())
n_emb = tm.bb.emb.weight.numel() + tm.bb.out_bias.numel()
st.sidebar.metric("Parameters", f"{n_par / 1e6:.1f} M", f"{(n_par - n_emb) / 1e6:.1f} M without vocabulary", delta_color="off")
st.sidebar.metric("Weights in memory", f"{n_par * (2 if half else 4) / 2**20:.0f} MB")
st.sidebar.caption(f"Backbone: **{ck['args']['arch']}** · preset {ck['args'].get('preset', '')}")
FAST = None
qfiles = sorted(glob.glob(os.path.join(os.path.dirname(ckpts[names.index(choice)]), "qira_hop*.pt")))
if qfiles and hasattr(tm.bb, "blocks"):
    st.sidebar.divider()
    if st.sidebar.toggle("⚡ Fast prefill (QIRA-Fly)", value=False,
                         help="Most tokens stop after hop d; their states are carried to later hops by closed-form maps."):
        qf = st.sidebar.selectbox("Halting hop", qfiles, format_func=lambda f: f"hop {f.split('hop')[-1][:-3]} of {len(tm.bb.blocks)}")
        b = st.sidebar.slider("Tokens halted", 0.0, 0.95, 0.8, 0.05)
        Q = load_qira(qf)
        if half:
            Q = {**Q, "maps": {k: v.to(torch.bfloat16) for k, v in Q["maps"].items()}}
        d = int(Q["info"]["hop"])
        FAST = Halted(tm, Q, d, b)
        L_ = len(tm.bb.blocks)
        st.sidebar.caption(f"Hops computed: {1 - b * (L_ - d) / L_:.0%} of full · learned selector "
                           f"(Spearman {Q['info']['spearman_low_harm_learned']:.2f} vs fixed {Q['info']['spearman_low_harm_fixed']:.2f})")
st.sidebar.warning("Research prototype. Not a medical device: every suggested code needs review by a certified coder.")

tabs = st.tabs(["ICD-10 coding", "Specialty triage", "Sentiment", "Summarization", "Batch → Excel", "Fly wiring", "Model card"])
names_icd = icd_names()

with tabs[0]:
    st.subheader("ICD-10-CM category suggestions")
    text = st.text_area("Clinical note", EXAMPLE, height=220, key="icd_text")
    k = st.slider("Show top", 3, 25, 10)
    if st.button("Suggest codes", type="primary"):
        (p, thr), ms = timed(lambda: run_icd(tok, tm, ck, text, devname))
        labels = ck["labels"]["icd"]
        top = np.argsort(-p)[:k]
        df = pd.DataFrame({"code": [labels[i] for i in top], "description": [names_icd.get(labels[i], "") for i in top],
                           "probability": p[top], "suggested": p[top] >= thr})
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"probability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
        st.caption(f"{ms:.0f} ms on {devname} · threshold {thr:.2f} (tuned on CodiEsp dev) · "
                   f"dev micro-F1 {m['icd']['micro_f1']:.3f}, top-50 micro-F1 {m['icd']['micro_f1_top50']:.3f}")

with tabs[1]:
    st.subheader("Route a transcription to a specialty")
    text = st.text_area("Transcription", EXAMPLE, height=200, key="spec_text")
    if st.button("Triage", type="primary"):
        p, ms = timed(lambda: run_cls(tok, tm, ck, "specialty", text, devname))
        df = pd.DataFrame({"specialty": ck["labels"]["specialty"], "probability": p}).sort_values("probability", ascending=False)
        st.bar_chart(df.set_index("specialty"), horizontal=True)
        st.caption(f"{ms:.0f} ms · test accuracy {m['specialty']['accuracy']:.3f}")

with tabs[2]:
    st.subheader("Sentiment")
    text = st.text_area("Text (patient feedback, review…)", "The nurses were kind and the discharge process was quick and clear.",
                        height=120, key="sent_text")
    if st.button("Analyse", type="primary"):
        p, ms = timed(lambda: run_cls(tok, tm, ck, "sentiment", text, devname))
        lab = int(p.argmax())
        st.metric("Sentiment", ["Negative", "Positive"][lab], f"{p[lab]:.0%} confident", delta_color="off")
        st.caption(f"{ms:.0f} ms · SST-2 accuracy {m['sentiment']['accuracy']:.3f}")

with tabs[3]:
    st.subheader("One-line summary of a transcription")
    text = st.text_area("Transcription", EXAMPLE, height=220, key="sum_text")
    n_new = st.slider("Max summary tokens", 16, 64, 40)
    if st.button("Summarize", type="primary"):
        s, ms = timed(lambda: run_sum(tok, tm, ck, text, devname, n_new))
        st.success(s or "(empty)")
        sm = m["summarize"]
        st.caption(f"{ms:.0f} ms · test ROUGE-L {sm['rougeL']:.3f} (first-sentence baseline {sm['lead1_rougeL']:.3f})")

with tabs[4]:
    st.subheader("Batch: upload notes, download an Excel workbook")
    up = st.file_uploader("CSV with a `text` column", type=["csv"])
    do_sum = st.checkbox("Also summarize (slower: generation)", value=False)
    if up is not None and st.button("Run all tasks", type="primary"):
        df = pd.read_csv(up)
        col = "text" if "text" in df.columns else df.columns[0]
        rows, bar = [], st.progress(0.0)
        labels, t0 = ck["labels"]["icd"], time.time()
        for i, t in enumerate(df[col].astype(str)):
            p, thr = run_icd(tok, tm, ck, t, devname)
            sel = [labels[j] for j in np.argsort(-p) if p[j] >= thr][:15]
            sp = run_cls(tok, tm, ck, "specialty", t, devname)
            se = run_cls(tok, tm, ck, "sentiment", t, devname)
            rows.append({"text": t[:2000], "icd10_categories": "; ".join(sel),
                         "icd10_descriptions": "; ".join(names_icd.get(c, "") for c in sel),
                         "top_icd_probability": float(p.max()),
                         "specialty": ck["labels"]["specialty"][int(sp.argmax())], "specialty_prob": float(sp.max()),
                         "sentiment": ["negative", "positive"][int(se.argmax())], "sentiment_prob": float(se.max()),
                         **({"summary": run_sum(tok, tm, ck, t, devname, 40)} if do_sum else {})})
            bar.progress((i + 1) / len(df))
        out = pd.DataFrame(rows)
        st.dataframe(out, width="stretch")
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            out.to_excel(xw, sheet_name="Predictions", index=False)
            pd.DataFrame({"field": ["model", "device", "notes", "seconds", "disclaimer"],
                          "value": [choice, devname, len(out), round(time.time() - t0, 2),
                                    "Research prototype; codes need certified-coder review."]}).to_excel(xw, sheet_name="Run info", index=False)
        st.download_button("Download Excel", buf.getvalue(), "flymind_predictions.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

with tabs[5]:
    st.subheader("Inside the fly brain")
    pg = pop_graph()
    if pg is None or not hasattr(tm.bb, "blocks"):
        st.info("Wiring view is available for FlyFormer models only.")
    else:
        import plotly.graph_objects as go
        roles = pg["roles"].astype(str)
        order = np.argsort([["input", "mod", "other", "output"].index(r) for r in roles], kind="stable")
        lab = [f"{roles[i][:3]}{i}" for i in order]
        c1, c2 = st.columns(2)
        with c1:
            W = np.where(pg["mask"], np.exp(pg["prior"]) * np.sign(pg["dale"]), np.nan)[np.ix_(order, order)]
            fig = go.Figure(go.Heatmap(z=W, x=lab, y=lab, colorscale="RdBu", zmid=0, colorbar=dict(title="share × sign")))
            fig.update_layout(title=f"Coarse-grained male CNS: {len(roles)} populations, {int(pg['mask'].sum())} real projections "
                                    "(rows = target, red = excitatory, blue = inhibitory)", height=560, yaxis_autorange="reversed")
            st.plotly_chart(fig, width="stretch")
        with c2:
            text = st.text_area("Note to trace through the brain", EXAMPLE, height=120, key="wire_text")
            A = wiring_activity(tok, tm, text, devname)
            if A is not None:
                A = A[:, :len(roles)][:, order]
                fig = go.Figure(go.Heatmap(z=A, x=lab, y=[f"hop {i + 1}" for i in range(len(A))], colorscale="Viridis"))
                fig.update_layout(title="Population activity after each synaptic hop (sensory → descending)", height=560)
                st.plotly_chart(fig, width="stretch")
        st.caption("Tokens enter only sensory populations and predictions are read only from descending populations. "
                   "Synaptic attention along these real projections is the only route between them (bypass test: exact 0).")

with tabs[6]:
    st.subheader("Model card")
    st.json({"backbone": ck["args"]["arch"], "preset": ck["args"].get("preset"), "metrics": {k: {kk: vv for kk, vv in v.items()
            if not isinstance(vv, list)} for k, v in m.items() if k != "setup"}, "setup": m.get("setup")})
    st.markdown("""
**Data.** ICD: CodiEsp (CLEF eHealth 2020, CC-BY 4.0), English machine translation, ICD-10-CM categories.
Specialty and summaries: MTSamples (Apache-2.0). Sentiment: SST-2. Code names: CMS ICD-10-CM order file (public domain).

**Limits.** 500 coded training cases is small: rare categories are unreliable. Translated Spanish case reports
differ from US discharge notes. Summaries come from a ~100M-parameter model pretrained on 300M tokens: short and
sometimes wrong. Use for research and coder assistance only.
""")
