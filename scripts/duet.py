#!/usr/bin/env python3
"""FlyBrain Duet (docs/DUET_SPEC.md): a watch brain and a phone brain pretrained together on code-mixed bytes.

Both brains are byte-level models at the device sizes of scripts/device_export.py (watch 1.2M, phone 6.7M parameters)
and see the same windows. One run trains both:
    loss = CE(phone) + CE(watch) + alpha * KL(phone || watch) + beta * gate
  * alpha > 0: the phone brain teaches the watch brain online (teacher detached); alpha = 0 is the solo control.
  * gate ("dopamine"): a linear head on the watch brain's (detached) features predicts the watch brain's own surprise
    (bits) on the next byte; the cascade sends the most surprising bytes / chunks / turns to the phone.
Evaluation per language set (valid_<set>.bin): bits/byte of each brain; cascade bits/byte when a fraction f of
64-byte chunks goes to the phone (gate order, random order, oracle order); greedy speculative decoding with the watch
brain drafting gamma bytes and the phone brain verifying (teacher-forced on real text: a proxy for generation).
    python scripts/duet.py --brain fly --wiring real --alpha 1 --seed 1 --tokens 2e8 --out runs_duet/x --data runs_duet/data
brains: fly (FlyFormer, connectome wiring; --wiring real | shuffled) | tf (size-matched transformers)
Writes <out>/log.txt, and on success <out>/result.json, watch.pt, phone.pt.
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tiny_sweep as ts
from device_export import VOCAB

OPTS = ("--brain", "--wiring", "--alpha", "--beta", "--tau", "--seed", "--lr", "--lr-tf", "--tokens", "--batch",
        "--seq", "--ckpt", "--out", "--data", "--eval-windows", "--sets", "--set", "--set-watch", "--set-phone", "--init",
        "--save-every", "--reply-only")
LN2 = math.log(2)


def build_pair(a, brain, wiring, seed):
    arm = "tf" if brain == "tf" else wiring
    w, _ = ts.build(a, arm, "watch", seed)
    p, _ = ts.build(a, arm, "phone", seed)
    gate = nn.Linear(w.D, 1)
    nn.init.zeros_(gate.weight); nn.init.constant_(gate.bias, 2.0)
    return w, p, gate


def fwd(m, x):
    reset = torch.zeros_like(x); reset[:, 0] = 1
    feats, _, lb = m.run(x, reset)                                     # [T, B, D]
    return feats, m.logits(feats).float(), lb                          # logits [T, B, V]


def reply_mask(x):
    """[B, T] bool: the byte to predict after x[:, t] belongs to a reply (dialogue format: 0x01 person, 0x02 brain,
    0x03 end). True from a 0x02 up to and including the position whose target is the next 0x01 / 0x03, so the brain
    also learns where a reply stops. Bytes before the first marker of a window are not counted."""
    pos = torch.arange(x.shape[1], device=x.device).expand_as(x)
    last = torch.where((x >= 1) & (x <= 3), pos, torch.full_like(pos, -1)).cummax(1).values
    return x.gather(1, last.clamp_min(0)).eq(2) & last.ge(0)


def tool_mask(x, y):
    """[B, T] bool for corpora with tool calls (scripts/tool_chats.py: 0x04 call, 0x05 result): everything the brain
    itself writes. That is the reply as in reply_mask, the call after 0x04 up to and including the 0x05 that ends it,
    and the choice the brain makes after the person's message (0x04: call a tool, 0x02: just answer). The result
    after 0x05 and the 0x02 that follows it are written by the app and are not counted."""
    pos = torch.arange(x.shape[1], device=x.device).expand_as(x)
    last = torch.where((x >= 1) & (x <= 5), pos, torch.full_like(pos, -1)).cummax(1).values
    m = x.gather(1, last.clamp_min(0))
    return last.ge(0) & (m.eq(2) | m.eq(4) | (m.eq(1) & (y.eq(2) | y.eq(4))))


def losses(w, p, gate, x, y, alpha, beta, tau, reply_only=False):
    fw, lw, lbw = fwd(w, x)
    fp, lp, lbp = fwd(p, x)
    yt = y.t()
    wt = (tool_mask(x, y).t().reshape(-1).float() if reply_only == 2 else reply_mask(x).t().reshape(-1).float() if reply_only
          else torch.ones(yt.numel(), device=x.device))
    wt = wt / wt.sum().clamp_min(1)                                    # mean over the counted bytes
    ce_w = F.cross_entropy(lw.reshape(-1, VOCAB), yt.reshape(-1), reduction="none")
    ce_p = (F.cross_entropy(lp.reshape(-1, VOCAB), yt.reshape(-1), reduction="none") * wt).sum()
    cw = (ce_w * wt).sum()
    loss = ce_p + cw + lbw + lbp
    kl = torch.zeros((), device=x.device)
    if alpha > 0:
        t_log = F.log_softmax(lp.detach() / tau, -1)
        s_log = F.log_softmax(lw / tau, -1)
        kl = ((t_log.exp() * (t_log - s_log)).sum(-1).reshape(-1) * wt).sum() * tau * tau
        loss = loss + alpha * kl
    g = gate(fw.detach()).squeeze(-1).reshape(-1)                      # predicted surprise in bits
    gl = F.smooth_l1_loss(g, ce_w.detach() / LN2)
    loss = loss + beta * gl
    return loss, cw.item() / LN2, ce_p.item() / LN2, kl.item(), gl.item()


@torch.no_grad()
def per_byte(w, p, gate, va, T, n_win, dev):
    """Per-byte watch / phone surprise (bits), gate prediction and greedy agreement on n_win windows of va."""
    for m in (w, p, gate):
        m.eval()
    starts = np.linspace(0, len(va) - T - 2, n_win).astype(np.int64)
    out = {k: [] for k in ("w", "p", "g", "agree", "r")}
    for i in range(0, n_win, 64):
        idx = starts[i:i + 64]
        win = torch.from_numpy(np.stack([va[s:s + T + 1] for s in idx]).astype(np.int64)).to(dev)
        x, y = win[:, :-1], win[:, 1:].t()
        fw, lw, _ = fwd(w, x)
        _, lp, _ = fwd(p, x)
        nw = F.cross_entropy(lw.reshape(-1, VOCAB), y.reshape(-1), reduction="none").view_as(y) / LN2
        npb = F.cross_entropy(lp.reshape(-1, VOCAB), y.reshape(-1), reduction="none").view_as(y) / LN2
        out["w"].append(nw.t().cpu()); out["p"].append(npb.t().cpu())
        out["g"].append(gate(fw).squeeze(-1).t().cpu())
        out["agree"].append((lw.argmax(-1) == lp.argmax(-1)).t().cpu())
        out["r"].append(reply_mask(x).cpu())
    for m in (w, p, gate):
        m.train()
    return {k: torch.cat(v).numpy() for k, v in out.items()}           # [n_win, T]


def cascade(d, chunk=64, fracs=(0.0, 0.1, 0.2, 0.3, 0.5, 1.0), seed=0):
    """Bits/byte when the chunks ranked highest by gate / random / oracle are answered by the phone brain."""
    n, T = d["w"].shape
    c = T // chunk
    W = d["w"][:, :c * chunk].reshape(n * c, chunk).mean(1)
    P = d["p"][:, :c * chunk].reshape(n * c, chunk).mean(1)
    G = d["g"][:, :c * chunk].reshape(n * c, chunk).mean(1)
    orders = {"gate": np.argsort(-G), "random": np.random.default_rng(seed).permutation(n * c), "oracle": np.argsort(-(W - P))}
    res = {}
    for name, o in orders.items():
        row = {}
        for f in fracs:
            k = int(round(f * n * c))
            mix = W.copy(); mix[o[:k]] = P[o[:k]]
            row[str(f)] = float(mix.mean())
        res[name] = row
    # share of the watch -> phone gap closed by gate deferral at 20% (0 = random, 1 = oracle)
    r, gt, orc = res["random"]["0.2"], res["gate"]["0.2"], res["oracle"]["0.2"]
    res["gap_closed_at_0.2"] = float((r - gt) / max(1e-9, r - orc))
    res["gate_corr"] = float(np.corrcoef(d["g"].ravel(), d["w"].ravel())[0, 1])
    return res


def speculative(agree, gammas=(2, 4, 8)):
    """Greedy speculative decoding proxy: watch drafts gamma bytes, phone verifies; bytes produced per phone pass."""
    res = {"agree_rate": float(agree.mean())}
    for gm in gammas:
        tot_bytes, passes = 0, 0
        for row in agree:
            i, T = 0, len(row)
            while i < T:
                k = 0
                while k < gm and i + k < T and row[i + k]:
                    k += 1
                tot_bytes += k + 1; passes += 1; i += k + 1
        res[f"bytes_per_phone_pass_g{gm}"] = tot_bytes / passes
    return res


def run(a):
    E = json.loads(os.environ["DUET_ARGS"])
    ts.set_extra(E)                                                    # --set / --set-watch / --set-phone model options
    brain, wiring = E.get("brain", "fly"), E.get("wiring", "real")
    alpha, beta, tau = float(E.get("alpha", 1.0)), float(E.get("beta", 0.1)), float(E.get("tau", 1.0))
    seed = int(E.get("seed", 1))
    lr = float(E.get("lr_tf", 3e-3)) if brain == "tf" else float(E.get("lr", 3e-3))
    tokens, B, T = float(E.get("tokens", 2e8)), int(E.get("batch", 48)), int(E.get("seq", 256))
    out, data, n_win = E["out"], E.get("data", "runs_duet/data"), int(E.get("eval_windows", 512))
    sets = E.get("sets", "en,hi,bn,hiL,bnL,bnR").split(",")
    reply_only = int(E.get("reply_only", "0"))                         # 1: loss on the reply bytes only (dialogue corpora);
                                                                       # 2: also tool calls and the call-or-answer choice
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if os.environ.get("DUET_TF32") == "1":                             # faster float32 matmul on the GPU (large runs)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    wseed = seed                                                       # seed of the wiring (which shuffle) and of the initial weights
    if E.get("init") and os.path.exists(os.path.join(E["init"], "result.json")):   # fine-tuning keeps the wiring the starting
        r0 = json.load(open(os.path.join(E["init"], "result.json")))               # brains were trained with: a shuffled brain
        wseed = int(r0.get("wiring_seed", r0.get("seed", seed)))                   # must not get another shuffle under its weights
    w, p, gate = build_pair(a, brain, wiring, wseed)
    if brain == "fly" and E.get("ckpt", "1") == "1":                   # activation checkpointing per FlyFormer block:
        w.ckpt = p.ckpt = True                                         # same math, ~5x less GPU memory, slower
    if E.get("init"):                                                  # fine-tuning: start from a finished run's weights
        for m, f in ((w, "watch.pt"), (p, "phone.pt"), (gate, "gate.pt")):
            m.load_state_dict(torch.load(os.path.join(E["init"], f), map_location="cpu"))
    for m in (w, p, gate):
        m.to(dev)
    tr = np.frombuffer(open(os.path.join(data, "train.bin"), "rb").read(), np.uint8)
    vals = {}
    for s in sets:                                                     # missing sets are skipped; "all" = valid.bin
        f = os.path.join(data, "valid.bin" if s == "all" else f"valid_{s}.bin")
        if os.path.exists(f):
            v = np.frombuffer(open(f, "rb").read(), np.uint8)
            if len(v) > T + 2:
                vals[s] = v
    assert vals, f"no valid sets {sets} in {data}"
    steps = int(tokens // (B * T))
    warm = max(1, steps // 50)
    params = list(w.parameters()) + list(p.parameters()) + list(gate.parameters())
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    rng = np.random.default_rng(seed)
    npw, npp = ts.n_params(w), ts.n_params(p)
    state_f, save_every, s0, curve, spent = os.path.join(out, "state.pt"), int(E.get("save_every", 500)), 0, [], 0.0
    if os.path.exists(state_f):                                        # resume a run that was stopped part-way
        st = torch.load(state_f, map_location=dev, weights_only=False)
        w.load_state_dict(st["watch"]); p.load_state_dict(st["phone"]); gate.load_state_dict(st["gate"])
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng"]
        s0, curve, spent = st["step"], st["curve"], st["seconds"]
        log(f"resumed from step {s0}")

    def save_state(step, seconds):                                     # temp file first: a kill mid-write keeps the old one
        torch.save(dict(watch=w.state_dict(), phone=p.state_dict(), gate=gate.state_dict(), opt=opt.state_dict(),
                        sched=sched.state_dict(), rng=rng.bit_generator.state, step=step, curve=curve, seconds=seconds),
                   state_f + ".tmp")
        os.replace(state_f + ".tmp", state_f)

    log(f"duet {brain}/{wiring} alpha {alpha} beta {beta} tau {tau} seed {seed} lr {lr}: watch {npw:,} phone {npp:,} "
        f"parameters, {steps} steps x {B} x {T} bytes, {dev}, valid sets {list(vals)}; watch options "
        f"{ts.extras('watch') or 'none'}, phone options {ts.extras('phone') or 'none'}")
    t0 = time.time() - spent
    for s in range(s0, steps):
        idx = rng.integers(0, len(tr) - T - 1, B)
        win = torch.from_numpy(np.stack([tr[i:i + T + 1] for i in idx]).astype(np.int64)).to(dev, non_blocking=True)
        loss, bw, bp, kl, gl = losses(w, p, gate, win[:, :-1], win[:, 1:], alpha, beta, tau, reply_only)
        if not math.isfinite(loss.item()):
            log(f"step {s}: loss not finite, stopping")
            json.dump(dict(brain=brain, wiring=wiring, alpha=alpha, seed=seed, diverged_at=s), open(os.path.join(out, "result.json"), "w"))
            return
        loss.backward()
        torch.nn.utils.clip_grad_norm_(w.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(p.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if (s + 1) % max(1, steps // 10) == 0 or s + 1 == steps:
            d = per_byte(w, p, gate, vals.get("en", next(iter(vals.values()))), T, 64, dev)
            row = [s + 1, (s + 1) * B * T, float(d["w"].mean()), float(d["p"].mean())]
            curve.append(row)
            log(f"step {s + 1}/{steps} train watch {bw:.3f} phone {bp:.3f} kl {kl:.3f} gate {gl:.3f} | valid-en(64) "
                f"watch {row[2]:.3f} phone {row[3]:.3f} bits/byte, {(s + 1) * B * T / (time.time() - t0):,.0f} bytes/s")
        if save_every and (s + 1) % save_every == 0 and s + 1 < steps:
            save_state(s + 1, time.time() - t0)
    res = dict(brain=brain, wiring=wiring, alpha=alpha, beta=beta, tau=tau, seed=seed, wiring_seed=wseed, lr=lr, tokens=steps * B * T,
               extra_watch=ts.extras("watch"), extra_phone=ts.extras("phone"), reply_only=reply_only,
               batch=B, seq=T, params_watch=npw, params_phone=npp, eval_windows=n_win, curve=curve,
               seconds=time.time() - t0, sets={})
    for sname, v in vals.items():
        nw = min(n_win, max(8, (len(v) - T - 2) // T))
        d = per_byte(w, p, gate, v, T, nw, dev)
        res["sets"][sname] = dict(windows=nw, watch_bpb=float(d["w"].mean()), phone_bpb=float(d["p"].mean()),
                                  cascade=cascade(d), speculative=speculative(d["agree"]))
        if d["r"].any():                                               # dialogue sets: bits/byte on the reply bytes
            res["sets"][sname].update(watch_reply_bpb=float(d["w"][d["r"]].mean()), phone_reply_bpb=float(d["p"][d["r"]].mean()),
                                      reply_share=float(d["r"].mean()))
        r = res["sets"][sname]
        log(f"FINAL {sname}: watch {r['watch_bpb']:.4f} phone {r['phone_bpb']:.4f} bits/byte; cascade@20% gate "
            f"{r['cascade']['gate']['0.2']:.4f} random {r['cascade']['random']['0.2']:.4f} oracle "
            f"{r['cascade']['oracle']['0.2']:.4f}; agree {r['speculative']['agree_rate']:.3f}, "
            f"{r['speculative']['bytes_per_phone_pass_g4']:.2f} bytes/phone pass (gamma 4)")
    torch.save(w.state_dict(), os.path.join(out, "watch.pt"))
    torch.save(p.state_dict(), os.path.join(out, "phone.pt"))
    torch.save(gate.state_dict(), os.path.join(out, "gate.pt"))
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    if os.path.exists(state_f):
        os.remove(state_f)                                             # the final weights are saved; drop the resume state
    log("done")


if __name__ == "__main__":
    argv = sys.argv[1:]
    E, rest, i = {}, [], 0
    while i < len(argv):
        if argv[i] in OPTS:
            E[argv[i][2:].replace("-", "_")] = argv[i + 1]; i += 2
        else:
            rest.append(argv[i]); i += 1
    os.environ["DUET_ARGS"] = json.dumps(E)
    ts.fm.cmd_params = run
    sys.argv = [sys.argv[0], "params", "--preset", "s-flyformer-1", "--tokenizer", "smol49k"] + rest
    ts.fm.main()
