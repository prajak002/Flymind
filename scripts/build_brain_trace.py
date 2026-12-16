"""Record what FlyFormer does inside while it reads a clinical note, for the brain-trace results page.

For each example note it stores: tokens, token embeddings, which sensory populations each token excites, the RMS
state of all 64 populations after every synaptic hop, temporal attention (token -> token) and synaptic attention
(population -> population) at every hop, the task heads' attention over tokens, the real predictions, and the summary
decoded token by token with its top candidates. A FAISS index over MTSamples (pooled specialty-head features) gives
nearest notes, a 2-D map of the corpus, and a k-NN specialty accuracy for FlyFormer and the transformer control.

    python scripts/build_brain_trace.py --out reports/brain_trace/data.json
"""
import argparse
import json
import math
import os
import sys
import time
from argparse import Namespace

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import flytasks as ft  # noqa: E402

fm = ft.fm
REPO = "Pras13/flymind-clinical"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)


def fetch(name):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, name)


def load_model(key):
    ck = torch.load(fetch(f"{key}_tasks.pt"), map_location="cpu", weights_only=False)
    a = Namespace(**ck["args"]); a.data_dir = os.path.dirname(fetch("popgraph_P64_k8_min5_sub0_v1_real.npz"))
    tok = fm.load_tokenizer()
    bb = getattr(fm, fm.ARCHS[a.arch])(None, a, len(tok))
    bb.load_state_dict(ck["backbone"])
    tm = ft.TaskModel(bb.eval(), len(ck["labels"]["icd"]), len(ck["labels"]["specialty"]))
    tm.heads.load_state_dict(ck["heads"])
    return tok, tm.to(DEV).eval(), ck


def r(x, n=3):
    return np.round(np.asarray(x, dtype=np.float64), n).tolist()


# ============================================================================ FlyFormer, step by step
def block_traced(blk, x, pos, mask):
    """FlyBlock.forward, unrolled so the temporal and synaptic attention weights can be kept."""
    d = x.shape[-1]
    h = blk._membrane(blk.n1(x), pos)
    q, k, v = fm._pmm(h, blk.Wqkv).split(d, -1)
    Pn, B, T, _ = q.shape
    qh, kh = fm._rope(blk._heads_t(q), pos), fm._rope(blk._heads_t(k), pos)
    logit = qh @ kh.transpose(-1, -2) / math.sqrt(qh.shape[-1])          # [P*th, B, T, T]
    att_t = torch.softmax(logit.masked_fill(~mask.transpose(0, 1), float("-inf")), -1).view(Pn, blk.th, B, T, T).mean(1)[:, 0]   # [P, T, T]
    x = x + blk._attend_t(q, k, v, pos, pos, mask)
    # synaptic attention, as in FlyBlock._synaptic
    hs = blk.n2(x)
    q, k, v = fm._pmm(hs, blk.Wqkv_s).split(d, -1)
    sh, dh = blk.sh, d // blk.sh
    tr = lambda t: t.reshape(Pn, B * T, sh, dh).permute(1, 2, 0, 3)
    q, k, v = tr(q), tr(k), tr(v)
    lg = (q @ k.transpose(-1, -2)) / math.sqrt(dh) + (blk.edge_bias + blk.prior_gain[:, None, None] * blk.prior)
    if blk.mod_gain is not None:
        m = hs[blk.mod_idx].mean(0).reshape(B * T, d) @ blk.mod_gain
        lg = lg + torch.tanh(m)[:, :, None, None] * blk.prior
    alpha = torch.softmax(lg + blk.neg, -1) * (blk.dale * (0.1 + 4.9 * torch.sigmoid(blk.rho)))   # [N, sh, P, P]
    y = (alpha @ v).permute(2, 0, 1, 3).reshape(Pn, B, T, d)
    x = x + fm._pmm(y, blk.Wo_s)
    return blk._mlp(x), att_t, alpha.mean(1)                             # alpha per token [N, P(target), P(source)]


def trace_flyformer(tok, tm, ids):
    bb = tm.bb
    x_ids = torch.tensor([ids], device=DEV)
    reset = torch.zeros_like(x_ids); reset[:, 0] = 1
    pos, mask = fm.segment_info(reset)
    e = bb.emb(x_ids)                                                    # [1, T, D]
    inj = torch.einsum("btd,kde->kbte", e, bb.inject)                    # one brain, no router
    T = len(ids)
    inj_rms = inj.view(1, 1, T, bb.n_in, bb.d).pow(2).mean(-1).sqrt()[0, 0].T    # [n_in, T]
    x, pos, mask, _ = bb.embed(x_ids, reset)
    rms = lambda s: s.float().pow(2).mean(-1).sqrt()[:, 0]               # [P, T]
    states, att_t, att_s, focus = [rms(x)], [], [], []
    for blk in bb.blocks:
        x, at, al = block_traced(blk, x, pos, mask)
        states.append(rms(x))
        att_t.append(at)                                                 # [P, T, T]
        att_s.append(al)                                                 # [T, P, P]
    y = bb.read_out(bb.n_out(x[bb.outp])).transpose(0, 1)               # [T, 1, D] -> stream
    ref, _, _ = bb.run(x_ids, reset)
    err = float((y - ref).abs().max())
    assert err < 1e-3, f"traced forward differs from the model by {err}"
    feats = bb.norm(y.transpose(0, 1))                                   # [1, T, D]
    S = torch.stack(states)                                              # [L+1, P, T]
    out = {
        "emb_norm": r(e[0].norm(dim=-1).cpu(), 2),
        "emb_strip": r(e[0, :, :24].cpu(), 2),                           # first 24 of D dims, per token
        "inject": r(inj_rms.cpu(), 3),
        "state": r(S.cpu(), 3),                                          # [hop, pop, token]
        "readout_norm": r(feats[0].norm(dim=-1).cpu(), 2),
        "check_max_abs_diff": err,
    }
    # temporal attention: mean over populations, and the busiest non-sensory population of each hop
    tmean, tfocus = [], []
    other = [i for i in range(bb.P) if i not in set(bb.inp.tolist())]
    for li, at in enumerate(att_t):
        tmean.append(r(at.mean(0).cpu(), 3))
        act = S[li + 1].mean(1)
        p = max(other, key=lambda i: float(act[i]))
        tfocus.append({"pop": p, "att": r(at[p].cpu(), 3)})
    out["att_temporal_mean"], out["att_temporal_focus"] = tmean, tfocus
    # synaptic attention on the graph's edges: mean over tokens, and for the last token
    m = bb.blocks[0].neg[: bb.P, : bb.P].isfinite().cpu().numpy()
    edges = [(int(t), int(s)) for t, s in zip(*np.nonzero(m)) if t != s]
    out["syn_edges"] = edges                                             # (target, source)
    out["syn_mean"] = [r([float(al.mean(0)[t, s]) for t, s in edges], 4) for al in att_s]
    out["syn_last"] = [r([float(al[-1][t, s]) for t, s in edges], 4) for al in att_s]
    return out, feats


def head_attention(tm, feats, task, queries=None):
    hd = tm.heads[task]
    s = torch.einsum("btd,qd->bqt", feats, hd.q if queries is None else hd.q[queries]) / math.sqrt(feats.shape[-1])
    return torch.softmax(s, -1)[0]                                       # [Q, T]


def generate_traced(bb, prompt, max_new, eos, tok, penalty=1.3):
    """The app's greedy decoder, keeping the top 5 candidates of every step."""
    ids = torch.tensor([prompt], device=DEV)
    out, steps = [], []
    for _ in range(max_new):
        rr = torch.zeros_like(ids); rr[:, 0] = 1
        f, _, _ = bb.run(ids, rr)
        lg = bb.logits(f[-1]).float().view(-1)
        if out:
            seen = torch.tensor(sorted(set(out)), device=DEV)
            lg[seen] = torch.where(lg[seen] > 0, lg[seen] / penalty, lg[seen] * penalty)
        if len(out) >= 2:
            for i in range(len(out) - 2):
                if out[i] == out[-2] and out[i + 1] == out[-1]:
                    lg[out[i + 2]] = float("-inf")
        p = torch.softmax(lg, -1)
        top = p.topk(5)
        nxt = int(lg.argmax())
        steps.append({"tok": tok.decode([nxt]), "cands": [[tok.decode([int(i)]), round(float(v), 4)]
                                                          for v, i in zip(top.values, top.indices)]})
        if nxt == eos:
            steps[-1]["tok"] = "<end>"
            break
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], device=DEV)], 1)
    return tok.decode(out).strip(), steps


def predict(tok, tm, ck, text, icd_names, summary=True):
    ta = Namespace(**ck["task_args"])
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    labels = ck["labels"]
    res, t = {}, {}
    s = time.perf_counter()
    ids = ft.encode(tok, [text], ta.icd_len * ta.icd_chunks)
    p = torch.sigmoid(ft.icd_logits(tm, ids, ta.icd_len, ta.icd_chunks, eos, DEV).float())[0].cpu().numpy()
    thr = float(ck["metrics"]["icd"]["threshold"])
    top = np.argsort(-p)[:8]
    res["icd"] = [{"code": labels["icd"][i], "name": icd_names.get(labels["icd"][i], ""), "p": round(float(p[i]), 4),
                   "accept": bool(p[i] >= thr)} for i in top]
    res["icd_threshold"], res["icd_top_idx"] = thr, [int(i) for i in top]
    t["icd"] = time.perf_counter() - s
    for task in ("specialty", "sentiment"):
        s = time.perf_counter()
        x, v = ft.pad(ft.encode(tok, [text], ta.cls_len), eos, DEV)
        pr = torch.softmax(tm.classify(task, x, v).float(), -1)[0].cpu().numpy()
        names = labels["specialty"] if task == "specialty" else ["negative", "positive"]
        order = np.argsort(-pr)[:5]
        res[task] = [{"label": names[i], "p": round(float(pr[i]), 4)} for i in order]
        t[task] = time.perf_counter() - s
    if summary:
        s = time.perf_counter()
        src, _ = ft.sum_example(tok, text, "", eos, ta.sum_src, ta.sum_tgt)
        res["summary"], res["summary_steps"] = generate_traced(tm.bb, src, 32, eos, tok)
        t["summary"] = time.perf_counter() - s
    res["n_tokens"] = len(ids[0])
    res["seconds"] = {k: round(v, 3) for k, v in t.items()}
    return res


# ============================================================================ vector index (FAISS)
def pooled(tok, tm, ck, texts, bs=16):
    """Specialty-head attention pooling of the backbone features: one clinical vector per note."""
    ta = Namespace(**ck["task_args"])
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    hd = tm.heads["specialty"]
    out = []
    for i in range(0, len(texts), bs):
        x, v = ft.pad(ft.encode(tok, texts[i:i + bs], ta.cls_len), eos, DEV)
        h, v = tm.features(x, v)
        s = torch.einsum("btd,qd->bqt", h, hd.q) / math.sqrt(h.shape[-1])
        s = s.masked_fill(~v[:, None, :], float("-inf"))
        out.append(torch.einsum("bqt,btd->bqd", torch.softmax(s, -1), h)[:, 0].float().cpu())
    z = torch.cat(out).numpy().astype("float32")
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def knn_acc(index, train_lab, zq, q_lab, k=10):
    _, I = index.search(zq, k)
    hit = 0
    for row, y in zip(I, q_lab):
        votes = {}
        for j in row:
            votes[train_lab[j]] = votes.get(train_lab[j], 0) + 1
        hit += max(votes, key=votes.get) == y
    return hit / len(q_lab)


def population_meta():
    g = json.load(open(os.path.join(ROOT, "deploy/streamlit/assets/popgraph.json"), encoding="utf-8"))
    pops = []
    for q in g["pops"]:
        L = q["lab"]
        sup = L.get("superclass", [["?", 0]])[0][0]
        cls = (L.get("class") or [[None, 0]])[0][0]
        typ = (L.get("type") or [[None, 0]])[0][0]
        if q["role"] == "output":
            region, name = "neck", f"Descending {typ}"
        elif cls in ("Kenyon_Cell", "MBON") or (q["role"] == "mod" and cls == "DAN"):
            region, name = "mb", {"Kenyon_Cell": "Kenyon cells", "MBON": "MB output", "DAN": "Dopamine (PAM)"}[cls]
        elif cls == "CX":
            region, name = "cx", f"Central complex {typ}"
        elif cls in ("ALPN", "ALLN") or (sup == "cb_sensory" and cls == "olfactory"):
            region, name = "al", "Olfactory receptors" if cls == "olfactory" else f"Antennal lobe {cls}"
        elif sup.startswith("ol") or sup == "visual_projection":
            region, name = "ol", ("Photoreceptors " + typ) if cls == "visual" and q["role"] == "input" else f"Optic {typ}"
        elif sup.startswith("vnc") or sup == "ascending_neuron":
            region, name = "vnc", (f"{(cls or 'sensory').replace('_', ' ')}" if q["role"] == "input" else f"Nerve cord {typ}")
        else:
            region, name = "cb", (f"{cls.replace('_', ' ')} sensors" if q["role"] == "input" else f"Central {typ}")
        pops.append({"id": q["id"], "role": q["role"], "n": q["n"], "region": region, "name": name,
                     "superclass": sup, "class": cls, "type": typ})
    return pops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "reports/brain_trace/data.json"))
    ap.add_argument("--trace-tokens", type=int, default=56)
    ap.add_argument("--corpus", type=int, default=0, help="limit MTSamples notes in the index (0 = all train)")
    a = ap.parse_args()
    icd_names = json.load(open(os.path.join(ROOT, "app/icd10cm_categories.json"), encoding="utf-8"))
    ex = json.load(open(os.path.join(ROOT, "deploy/streamlit/assets/examples.json"), encoding="utf-8"))
    notes = [{"id": "codiesp-1", "source": "CodiEsp case 1 (public)", "text": ex["codiesp"][0]["text"], "gold_codes": ex["codiesp"][0]["codes"]},
             {"id": "codiesp-2", "source": "CodiEsp case 2 (public)", "text": ex["codiesp"][1]["text"], "gold_codes": ex["codiesp"][1]["codes"]}]
    notes.append({"id": "mts-1", "source": f"MTSamples: {ex['mtsamples'][0]['label']} (public)", "text": ex["mtsamples"][0]["text"],
                  "gold_specialty": ex["mtsamples"][0]["label"]})
    _, spec0, _ = ft.load_mtsamples(30)
    for want in ("Cardiovascular / Pulmonary", "Gastroenterology"):        # held-out dev notes, not seen in fine-tuning
        r_ = next((x for x in spec0["dev"] if x["medical_specialty"] == want), None)
        if r_:
            notes.append({"id": f"mts-dev-{want[:5]}", "source": f"MTSamples dev note: {want} (public, held out)",
                          "text": r_["transcription"], "gold_specialty": want})

    data = {"built": time.strftime("%Y-%m-%d %H:%M"), "device": DEV, "notes": []}
    tok, fly, ck_f = load_model("flyformer")
    tr, tm_t, ck_t = load_model("transformer")
    data["populations"] = population_meta()
    data["model"] = {"flyformer": {**fly.bb.cfg, **fly.bb.pg_info, "params_M": round(sum(p.numel() for p in fly.bb.parameters()) / 1e6, 1),
                                   "inp": fly.bb.inp.tolist(), "outp": fly.bb.outp.tolist()},
                     "transformer_params_M": round(sum(p.numel() for p in tm_t.bb.parameters()) / 1e6, 1),
                     "metrics": {"flyformer": ck_f["metrics"], "transformer": ck_t["metrics"]}}
    for n in notes:
        print("tracing", n["id"], flush=True)
        ids = tok(n["text"], add_special_tokens=False)["input_ids"][: a.trace_tokens]
        trc, feats = trace_flyformer(tok, fly, ids)
        trc["tokens"] = [tok.decode([i]) for i in ids]
        pf = predict(tok, fly, ck_f, n["text"], icd_names)
        pt = predict(tok, tm_t, ck_t, n["text"], icd_names)
        trc["head_att"] = {"specialty": r(head_attention(fly, feats, "specialty")[0].cpu(), 4),
                           "sentiment": r(head_attention(fly, feats, "sentiment")[0].cpu(), 4),
                           "icd": [{"code": c["code"], "att": r(row.cpu(), 4)} for c, row in
                                   zip(pf["icd"][:4], head_attention(fly, feats, "icd", pf["icd_top_idx"][:4]))]}
        data["notes"].append({**n, "trace": trc, "flyformer": pf, "transformer": pt})

    # ---- FAISS index over MTSamples train notes, k-NN specialty on the dev split
    import faiss
    mts, spec, spec_labels = ft.load_mtsamples(len(ck_f["labels"]["specialty"]))
    corpus = mts["train"][: a.corpus] if a.corpus else mts["train"]
    vdb = {"engine": f"FAISS {faiss.__version__} IndexFlatIP (cosine on unit vectors)", "n": len(corpus)}
    for key, (tk, tm, ck) in {"flyformer": (tok, fly, ck_f), "transformer": (tr, tm_t, ck_t)}.items():
        t0 = time.perf_counter()
        Z = pooled(tk, tm, ck, [c["transcription"] for c in corpus])
        index = faiss.IndexFlatIP(Z.shape[1]); index.add(Z)
        build = time.perf_counter() - t0
        sp_tr = [c for c in spec["train"]]; sp_dev = spec["dev"]
        Ztr, Zdv = pooled(tk, tm, ck, [c["transcription"] for c in sp_tr]), pooled(tk, tm, ck, [c["transcription"] for c in sp_dev])
        ix2 = faiss.IndexFlatIP(Ztr.shape[1]); ix2.add(Ztr)
        acc = knn_acc(ix2, [c["medical_specialty"] for c in sp_tr], Zdv, [c["medical_specialty"] for c in sp_dev])
        vdb[key] = {"dim": int(Z.shape[1]), "build_s": round(build, 1), "knn10_specialty_acc_dev": round(acc, 4),
                    "n_dev": len(sp_dev), "n_train_labelled": len(sp_tr)}
        if key == "flyformer":
            mu = Z.mean(0); U, S_, Vt = np.linalg.svd(Z - mu, full_matrices=False)
            xy = (Z - mu) @ Vt[:2].T
            vdb["map"] = [[round(float(p[0]), 3), round(float(p[1]), 3), c["medical_specialty"]] for p, c in zip(xy, corpus)]
            for n in data["notes"]:
                zq = pooled(tk, tm, ck, [n["text"]])
                D_, I_ = index.search(zq, 6)
                n["neighbours"] = [{"sim": round(float(dd), 4), "specialty": corpus[j]["medical_specialty"],
                                    "description": corpus[j]["description"][:160]} for dd, j in zip(D_[0], I_[0])]
                q2 = (zq - mu) @ Vt[:2].T
                n["map_xy"] = [round(float(q2[0, 0]), 3), round(float(q2[0, 1]), 3)]
    data["vector_db"] = vdb
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"))
    print("wrote", a.out, os.path.getsize(a.out) // 1024, "KB", flush=True)


if __name__ == "__main__":
    main()
