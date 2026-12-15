#!/usr/bin/env python3
"""
flyqira.py - QIRA-Fly: "Frozen but Not Forgotten" token halting for FlyFormer prefill.

QIRA (Pragya x RAAPID) halts most prompt tokens at an intermediate layer of an LLM and carries each frozen token's
keys/values up every later layer with one closed-form ridge map per layer, W(lam) = (G + lam I)^-1 (C + lam W0),
fitted once, model weights unchanged. A selector decides which tokens rest: a fixed score built on the purity of an
8 x 8 density matrix of the token's 16-token window (QIRA), or learned weights on 10 cues (QIRA-L).

In FlyFormer every block is one synaptic hop of the colony, so QIRA-Fly works per POPULATION:
  * all tokens run hops 1..d; then a fraction b of tokens halts (the last token never halts)
  * for every later hop l and population p, a ridge map carries the frozen token's state to the normalised state
    that hop l expects:  h_hat = [rms(x_d); 1] @ W_{l,p},  W = (G + lam I)^-1 (C + lam W0),
    with W0 the "re-project" solution (the frozen state through hop l's own norm). Active tokens still read the
    halted tokens' keys/values (and the membrane still sees them), computed from h_hat by hop l's own weights
  * the halted tokens' descending-population output is carried to the readout by one more map
  * synaptic attention, the population MLP and temporal-attention queries run for ACTIVE tokens only
Baselines: drop (halted tokens vanish), stale (frozen state through hop d's norm at every later hop),
reproject (frozen state through hop l's norm), oracle (exact states; active outputs must equal the full model).

  python src/flyqira.py fit  --tasks tasks/flyformer --hop 4         # maps + learned selector, ~1-2 min
  python src/flyqira.py eval --tasks tasks/flyformer --hop 4         # quality retention vs halted fraction, speed
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flymind as fm   # noqa: E402
import flytasks as ft  # noqa: E402

CUES = ["position", "neighbour_change", "neighbour_cosine", "stability", "last_token_attention",
        "spectral_gap", "layer_drift", "relative_norm", "purity", "inverse_rank"]


def rms(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def aug(x):
    return torch.cat([x, x.new_ones(*x.shape[:-1], 1)], -1)


def take(x, idx):
    """x [P, B, T, d], idx [B, k] -> [P, B, k, d]."""
    return x.gather(2, idx[None, :, :, None].expand(x.shape[0], -1, -1, x.shape[-1]))


def put(x, idx, val):
    return x.scatter(2, idx[None, :, :, None].expand(x.shape[0], -1, -1, x.shape[-1]), val)


# ============================================================================ full trace (calibration)
@torch.no_grad()
def trace(bb, ids, reset):
    x, pos, mask, _ = bb.embed(ids, reset)
    xs = [x]
    for blk in bb.blocks:
        x = blk(x, pos, mask)
        xs.append(x)
    return xs, pos, mask


# ============================================================================ selector cues
@torch.no_grad()
def cues(bb, xs, pos, mask, d, proj):
    """10 standardised cues per token, computed at the halting hop d. xs: states after each hop."""
    xd, xp = xs[d].float(), xs[d - 1].float()                        # cues always in fp32
    P, B, T, D = xd.shape
    z = rms(xd).mean(0)                                               # [B, T, D] colony summary of each token
    u = F.normalize(z @ proj.float(), dim=-1)                                 # squeeze each token to 8 numbers
    W = 16                                                            # the token and the 15 before it (same document)
    up = F.pad(u, (0, 0, W - 1, 0))
    win = up.unfold(1, W, 1).permute(0, 1, 3, 2)                      # [B, T, W, 8]
    valid = (torch.arange(W, device=u.device)[None, None] >= (W - 1 - pos)[..., None]).to(u.dtype)   # inside the doc
    win = win * valid[..., None]
    S = win.transpose(-1, -2) @ win                                   # [B, T, 8, 8]
    rho = S / S.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None].clamp_min(1e-9)
    purity = (rho * rho).sum((-1, -2))                                # tr(rho^2): 1/8 spread .. 1 one direction
    ev = torch.linalg.eigvalsh(rho)
    gap = ev[..., -1] - ev[..., -2]
    mean_w = F.normalize(win.sum(2), dim=-1)
    ncos = (u * mean_w).sum(-1)
    prev = torch.cat([u[:, :1], u[:, :-1]], 1)
    nchange = (u - prev).norm(dim=-1)
    stability = (rms(xd) * rms(xp)).mean(-1).mean(0)                 # cosine-like agreement of hop d-1 and d
    drift = (rms(xd) - rms(xp)).pow(2).mean(-1).sqrt().mean(0)
    rnorm = xd.pow(2).mean(-1).sqrt().mean(0)
    rnorm = rnorm / rnorm.mean(1, keepdim=True)
    # attention the last token pays to each token at hop d (population-averaged, through hop d's own projections)
    blk = bb.blocks[d]
    h = blk._membrane(blk.n1(xs[d]), pos)
    q, k, _ = fm._pmm(h, blk.Wqkv).split(D, -1)
    qh, kh = fm._rope(blk._heads_t(q), pos), fm._rope(blk._heads_t(k), pos)
    att = (qh[:, :, -1:] @ kh.transpose(-1, -2)).squeeze(2) / math.sqrt(qh.shape[-1])
    att = torch.softmax(att.float().masked_fill(~mask[:, 0, -1][None], float("-inf")), -1).mean(0)   # [B, T]
    relpos = pos.float() / pos.float().max(1, keepdim=True).values.clamp_min(1)
    C = torch.stack([relpos, nchange, ncos, stability, att * T, gap, drift, rnorm, purity, purity], -1)
    return C                                                          # [B, T, 10]; inverse rank == purity (as in QIRA)


def fixed_score(C):
    """QIRA fixed score s = 0.35 phi1 + 0.25 phi2 + 0.20 phi3 + 0.20 phi4 (phi2 = phi1 -> purity carries 0.60)."""
    z = (C - C.mean(1, keepdim=True)) / C.std(1, keepdim=True).clamp_min(1e-6)
    return 0.35 * z[..., 8] + 0.25 * z[..., 9] + 0.20 * z[..., 5] + 0.20 * z[..., 3]


def learned_score(C, w):
    z = (C - C.mean(1, keepdim=True)) / C.std(1, keepdim=True).clamp_min(1e-6)
    return z @ w


# ============================================================================ fitting the transport maps
@torch.no_grad()
def fit(bb, seqs, d, lam, dev, batch=8):
    """One ridge map per later hop and population (+ one for the readout), and the QIRA-L selector weights."""
    P, D, L = bb.Pn, bb.d, len(bb.blocks)
    G = torch.zeros(P, D + 1, D + 1, device=dev, dtype=torch.float64)
    Cl = {l: torch.zeros(P, D + 1, D, device=dev, dtype=torch.float64) for l in range(d + 1, L)}
    no = len(bb.outp)
    Go = torch.zeros(no, D + 1, D + 1, device=dev, dtype=torch.float64)
    Co = torch.zeros(no, D + 1, D, device=dev, dtype=torch.float64)
    proj = torch.linalg.qr(torch.randn(D, 8, generator=torch.Generator().manual_seed(0)))[0].to(dev)
    feats, n_tok, t0 = [], 0, time.time()
    for i in range(0, len(seqs), batch):
        ids, valid = ft.pad(seqs[i:i + batch], 0, dev)
        r = torch.zeros_like(ids); r[:, 0] = 1
        xs, pos, mask = trace(bb, ids, r)
        X = aug(rms(xs[d]))[:, valid].double()                         # [P, N, D+1]
        G += X.transpose(1, 2) @ X
        for l in Cl:
            Cl[l] += X.transpose(1, 2) @ bb.blocks[l].n1(xs[l])[:, valid].double()
        Xo = X[bb.outp]
        Go += Xo.transpose(1, 2) @ Xo
        Co += Xo.transpose(1, 2) @ bb.n_out(xs[L][bb.outp])[:, valid].double()
        feats.append((xs, pos, mask, valid))
        n_tok += int(valid.sum())
    eye = torch.eye(D + 1, device=dev, dtype=torch.float64)

    def solve(G_, C_, W0):
        s = lam * G_.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
        return torch.linalg.solve(G_ + s * eye, C_ + s * W0).float()

    def w0(norm_w):                                                   # re-project prior: rms(x) * gain, no bias
        W = torch.zeros(norm_w.shape[0], D + 1, D, device=dev, dtype=torch.float64)
        W[:, :D] = torch.diag_embed(norm_w.reshape(norm_w.shape[0], D).double())
        return W
    maps = {l: solve(G, Cl[l], w0(bb.blocks[l].n1.w)) for l in Cl}
    maps["out"] = solve(Go, Co, w0(bb.n_out.w))
    fit_s = time.time() - t0
    # ---- per-token harm on the calibration set (transport error of the token's own descending output) + cues
    Xc, Yh = [], []
    for xs, pos, mask, valid in feats:
        pred = fm._pmm(aug(rms(xs[d][bb.outp])), maps["out"])
        true = bb.n_out(xs[L][bb.outp])
        harm = (pred - true).pow(2).mean((0, 3)).sqrt() / true.pow(2).mean((0, 3)).sqrt().clamp_min(1e-6)   # [B, T]
        C = cues(bb, xs, pos, mask, d, proj)
        z = (C - C.mean(1, keepdim=True)) / C.std(1, keepdim=True).clamp_min(1e-6)
        Xc.append(z[valid]); Yh.append(harm[valid])
    Xc, Yh = torch.cat(Xc).double(), torch.cat(Yh).double()
    y = -(Yh - Yh.mean()) / Yh.std()                                  # high score = safe to halt
    w = torch.linalg.solve(Xc.T @ Xc + 1e-2 * len(Xc) * torch.eye(Xc.shape[1], device=dev, dtype=torch.float64), Xc.T @ y).float()
    rank = lambda t: t.argsort().argsort().double()
    sp_l = float(torch.corrcoef(torch.stack([rank(Xc.float() @ w), rank(-Yh)]))[0, 1])
    zf = 0.35 * Xc[:, 8] + 0.25 * Xc[:, 9] + 0.20 * Xc[:, 5] + 0.20 * Xc[:, 3]
    sp_f = float(torch.corrcoef(torch.stack([rank(zf), rank(-Yh)]))[0, 1])
    info = {"hop": d, "lambda": lam, "tokens": n_tok, "fit_seconds": fit_s, "spearman_low_harm_learned": sp_l,
            "spearman_low_harm_fixed": sp_f, "learned_weights": dict(zip(CUES, w.tolist()))}
    return {"maps": {str(k): v.cpu() for k, v in maps.items()}, "w": w.cpu(), "proj": proj.cpu(), "info": info}


# ============================================================================ halted prefill
@torch.no_grad()
def run_halted(bb, ids, reset, d, b, mode="transport", selector="learned", Q=None, oracle_xs=None):
    """Prefill with a fraction b of tokens halted after hop d. Returns stream features [B, T, D] and a mask of
    tokens whose features exist (drop: halted tokens have none)."""
    assert d >= 1, "halting hop must be >= 1"
    x, pos, mask, _ = bb.embed(ids, reset)
    x_prev = x
    for l in range(d):
        x_prev, x = x, bb.blocks[l](x, pos, mask)
    P, B, T, D = x.shape
    L = len(bb.blocks)
    k = int(b * T)
    if mode == "full" or k == 0:
        for l in range(d, L):
            x = bb.blocks[l](x, pos, mask)
        return bb.read_out(bb.n_out(x[bb.outp])), torch.ones(B, T, dtype=torch.bool, device=ids.device)
    if selector == "random":
        s = torch.rand(B, T, device=ids.device)
    else:
        C = cues(bb, {d: x, d - 1: x_prev}, pos, mask, d, Q["proj"].to(x.device))
        s = fixed_score(C) if selector == "fixed" else learned_score(C, Q["w"].float().to(x.device))
    s[:, -1] = float("-inf")                                          # the last token always runs to the top
    H = s.topk(k, 1).indices.sort(1).values                           # halted
    keep = torch.ones(B, T, dtype=torch.bool, device=ids.device).scatter(1, H, False)
    A = keep.nonzero()[:, 1].view(B, T - k)                           # active
    xd = x
    xa = take(x, A)
    xh = take(xd, H)
    posA = pos.gather(1, A)
    for l in range(d, L):
        blk = bb.blocks[l]
        ha = blk.n1(xa)
        if mode == "drop":
            hm = blk._membrane(ha, torch.arange(T - k, device=ids.device)[None].expand(B, -1))
            q, kk, v = fm._pmm(hm, blk.Wqkv).split(D, -1)
            mk = mask[:, :, A[0]][:, :, :, A[0]] if B == 1 else torch.stack([mask[i, :, A[i]][:, :, A[i]] for i in range(B)])
            xa = xa + blk._attend_t(q, kk, v, posA, posA, mk)
        else:
            if l == d:
                hh = blk.n1(xh)                                       # still exact at the halting hop
            elif mode == "stale":
                hh = bb.blocks[d].n1(xh)
            elif mode == "reproject":
                hh = blk.n1(xh)
            elif mode == "oracle":
                hh = blk.n1(take(oracle_xs[l], H))
            else:
                hh = fm._pmm(aug(rms(xh)), Q["maps"][str(l)].to(xh.device))
            h_all = put(put(torch.empty(P, B, T, D, device=x.device, dtype=x.dtype), A, ha), H, hh)
            hm = blk._membrane(h_all, pos)
            kk, v = fm._pmm(hm, blk.Wqkv[..., D:]).split(D, -1)
            q = fm._pmm(take(hm, A), blk.Wqkv[..., :D])
            mk = mask.gather(2, A[:, None, :, None].expand(B, 1, T - k, T))
            xa = xa + blk._attend_t(q, kk, v, posA, pos, mk)
        xa = blk._mlp(blk._synaptic(xa))
    ya = bb.read_out(bb.n_out(xa[bb.outp]))                           # [B, T-k, D]
    feats = ya.new_zeros(B, T, ya.shape[-1]).scatter(1, A[..., None].expand(-1, -1, ya.shape[-1]), ya)
    if mode == "drop":
        return feats, keep
    if mode == "oracle":
        oh = take(bb.n_out(oracle_xs[L][bb.outp]), H)
    elif mode in ("stale", "reproject"):
        oh = bb.n_out(take(xd[bb.outp], H))
    else:
        oh = fm._pmm(aug(rms(take(xd[bb.outp], H))), Q["maps"]["out"].to(xd.device))
    yh = bb.read_out(oh)
    feats = feats.scatter(1, H[..., None].expand(-1, -1, yh.shape[-1]), yh)
    return feats, torch.ones(B, T, dtype=torch.bool, device=ids.device)


# ============================================================================ task evaluation under halting
@torch.no_grad()
def task_scores(tm, tok, ck, data, d, b, mode, selector, Q, dev, n_icd=250, n_cls=300):
    ta = argparse.Namespace(**ck["task_args"])
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    bb = tm.bb

    def feats_of(ids_list, L):
        out = []
        for ids in ids_list:
            ids_t = torch.tensor([ids], device=dev)
            r = torch.zeros_like(ids_t); r[:, 0] = 1
            f, v = run_halted(bb, ids_t, r, d, b, mode, selector, Q)
            out.append((bb.norm(f), v))
        return out
    labels = ck["labels"]["icd"]
    li = {c: i for i, c in enumerate(labels)}
    icd_dev = data["icd"][1][:n_icd]
    gold = np.zeros((len(icd_dev), len(labels)), bool)
    for i, dd in enumerate(icd_dev):
        for c in dd["codes"]:
            if c in li:
                gold[i, li[c]] = True
    sc = []
    for dd in icd_dev:
        ids = ft.encode(tok, [dd["text"]], ta.icd_len * ta.icd_chunks)[0]
        lg = []
        for c in ft.chunks(ids, ta.icd_len, ta.icd_chunks):
            (h, v), = feats_of([c], ta.icd_len)
            lg.append(tm.heads["icd"](h, v))
        sc.append(torch.sigmoid(torch.cat(lg).max(0).values).cpu().numpy())
    thr = ck["metrics"]["icd"]["threshold"]
    micro, macro, _, _ = ft.prf_multilabel(np.stack(sc) >= thr, gold)
    res = {"icd_micro_f1": micro, "icd_p_at_5": ft.precision_at_k(np.stack(sc), gold, 5)}
    spec, spec_labels = data["spec"]
    si = {s: i for i, s in enumerate(spec_labels)}
    rows = spec["test"][:n_cls]
    correct = 0
    for r_ in rows:
        ids = ft.encode(tok, [r_["transcription"]], ta.cls_len)[0]
        (h, v), = feats_of([ids], ta.cls_len)
        correct += int(tm.heads["specialty"](h, v).argmax(-1).item() == si[r_["medical_specialty"]])
    res["specialty_acc"] = correct / len(rows)
    return res


@torch.no_grad()
def transport_error(bb, seqs, d, Q, dev):
    """Relative error of the halted tokens' normalised states at every later hop (the video's 'gap')."""
    L = len(bb.blocks)
    err = {m: np.zeros(L) for m in ("stale", "reproject", "transport")}
    n = 0
    for s in seqs:
        ids, valid = ft.pad([s], 0, dev)
        r = torch.zeros_like(ids); r[:, 0] = 1
        xs, pos, mask = trace(bb, ids, r)
        for l in range(d + 1, L):
            true = bb.blocks[l].n1(xs[l])
            preds = {"stale": bb.blocks[d].n1(xs[d]), "reproject": bb.blocks[l].n1(xs[d]),
                     "transport": fm._pmm(aug(rms(xs[d])), Q["maps"][str(l)].to(dev))}
            for m, p in preds.items():
                err[m][l] += float((p - true).norm() / true.norm())
        n += 1
    return {m: (v[d + 1:] / n).tolist() for m, v in err.items()}


@torch.no_grad()
def speed(bb, d, b, Q, dev, T=2048, reps=5):
    ids = torch.randint(0, 150000, (1, T), device=dev)
    r = torch.zeros_like(ids); r[:, 0] = 1
    out = {}
    for name, kw in (("full", dict(mode="full")), ("qira", dict(mode="transport", selector="learned"))):
        for _ in range(2):
            run_halted(bb, ids, r, d, b, Q=Q, **kw)
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        for _ in range(reps):
            run_halted(bb, ids, r, d, b, Q=Q, **kw)
        if dev == "cuda":
            torch.cuda.synchronize()
        out[name] = (time.time() - t) / reps * 1000
    out["speedup"] = out["full"] / out["qira"]
    return out


# ============================================================================ cli
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fit", "eval", "check"])
    ap.add_argument("--tasks", default="tasks/flyformer")
    ap.add_argument("--data-dir", default="data/male_cns")
    ap.add_argument("--hop", type=int, default=4, help="halting hop d (tokens run hops 1..d)")
    ap.add_argument("--lam", type=float, default=0.05, help="ridge strength towards the re-project solution")
    ap.add_argument("--calib", type=int, default=400, help="calibration notes")
    ap.add_argument("--budgets", default="0.5,0.7,0.8,0.9")
    ap.add_argument("--n-icd", type=int, default=250)
    ap.add_argument("--n-cls", type=int, default=300)
    a = ap.parse_args()
    dev = fm.device()
    torch.backends.cuda.matmul.allow_tf32 = True
    ck = torch.load(os.path.join(a.tasks, "tasks.pt"), map_location="cpu", weights_only=False)
    tok, bb, pa = ft.load_backbone_from_tasks(ck, dev, a.data_dir)
    tm = ft.TaskModel(bb, len(ck["labels"]["icd"]), len(ck["labels"]["specialty"])).to(dev)
    tm.heads.load_state_dict(ck["heads"]); tm.eval()
    ta = argparse.Namespace(**ck["task_args"])
    qpath = os.path.join(a.tasks, f"qira_hop{a.hop}.pt")
    if a.cmd == "check":                                              # oracle halting must reproduce the full model
        ids = torch.randint(0, 150000, (2, 300), device=dev); r = torch.zeros_like(ids); r[:, 0] = 1; r[1, 120] = 1
        xs, pos, mask = trace(bb, ids, r)
        full = bb.read_out(bb.n_out(xs[-1][bb.outp]))
        f0, _ = run_halted(bb, ids, r, a.hop, 0.0)
        fo, _ = run_halted(bb, ids, r, a.hop, 0.8, "oracle", "random", None, xs)
        print(f"b=0 vs full: {float((f0 - full).abs().max()):.2e}   oracle b=0.8 vs full: {float((fo - full).abs().max()):.2e}  (both must be ~0)")
        return
    data = ft.load_all(ta)
    if a.cmd == "fit":
        texts = [r_["transcription"] for r_ in data["mts"]["train"][: a.calib // 2]] + [x["text"] for x in data["icd"][0][: a.calib // 2]]
        seqs = ft.encode(tok, texts, ta.icd_len)
        Q = fit(bb, seqs, a.hop, a.lam, dev)
        torch.save(Q, qpath)
        print(json.dumps(Q["info"], indent=2))
        return
    Q = torch.load(qpath, map_location="cpu", weights_only=False)
    res = {"fit": Q["info"], "transport_error": transport_error(bb, ft.encode(tok, [r_["transcription"] for r_ in data["mts"]["test"][:40]], ta.icd_len), a.hop, Q, dev)}
    base = task_scores(tm, tok, ck, data, a.hop, 0.0, "full", "learned", Q, dev, a.n_icd, a.n_cls)
    res["full"] = base
    rows = []
    for b in (float(x) for x in a.budgets.split(",")):
        for mode, sel in (("drop", "learned"), ("stale", "learned"), ("reproject", "learned"),
                          ("transport", "fixed"), ("transport", "learned")):
            s = task_scores(tm, tok, ck, data, a.hop, b, mode, sel, Q, dev, a.n_icd, a.n_cls)
            row = {"halted": b, "mode": mode, "selector": sel, **s,
                   **{f"{k}_retention": s[k] / max(1e-9, base[k]) for k in s}}
            rows.append(row)
            fm.log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))
    res["grid"] = rows
    res["speed"] = {f"b{b}": speed(bb, a.hop, b, Q, dev) for b in (0.5, 0.8, 0.9)}
    res["flops_fraction_kept"] = {f"b{b}": 1 - b * (len(bb.blocks) - a.hop) / len(bb.blocks) for b in (0.5, 0.8, 0.9)}
    json.dump(res, open(os.path.join(a.tasks, f"qira_hop{a.hop}.json"), "w"), indent=2)
    print(json.dumps({"speed": res["speed"], "transport_error": res["transport_error"]}, indent=2))


if __name__ == "__main__":
    main()
