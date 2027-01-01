#!/usr/bin/env python3
"""FlyBrain-ASR (docs/DISTILL_SPEC.md, speech line): speech to text with FlyFormer-S blocks as the encoder.

  audio 16 kHz -> 80 log-mel bands (25 ms window, 10 ms hop, mean-normalised per utterance)
        -> two stride-2 convolutions (40 ms frames) -> FlyFormer-S blocks, attention over the whole utterance
        -> CTC over characters (Devanagari, Latin, digits, space, apostrophe).
The synaptic state path of each block still runs left to right; only the attention sees the whole utterance.
arms: real (connectome wiring) | shuffled (shuffled connectome, shuffle_seed = seed) | tf (transformer blocks matched
      to the FlyFormer-S parameter count). sizes: watch (256 wide, 10 layers), phone (384 wide, 14 layers).
Data (written by the speech data script): <data>/<split>.pcm (int16 mono 16 kHz, utterances concatenated) and
<data>/<split>.jsonl, one row per utterance {"off": first sample, "n": samples, "text": ..., "set": ...}.
    python scripts/flyasr.py --arm real --size watch --seed 1 --hours 100 --data D --train train --valid fleurs_hi_test,fleurs_en_test --out runs/x
    python scripts/flyasr.py --score runs/x --data D --valid lahaja,indicvoices_hi_test
    python scripts/flyasr.py --selftest        # synthetic tones, transformer blocks, CPU: the pipeline learns and decodes
Training: SpecAugment (2 frequency masks up to 15 bands, 2 time masks up to 5% of the frames) and speed perturbation
(0.9 / 1.0 / 1.1 by resampling), AdamW, warm-up then cosine. Writes <out>/log.txt, model.pt, vocab.json, result.json
(word and character error rate per valid set, greedy CTC decoding, no language model).
"""
import json
import math
import os
import re
import sys
import time
import unicodedata

sys.path.insert(0, os.environ.get("FLYMIND_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OPTS = ("--arm", "--size", "--seed", "--lr", "--hours", "--out", "--data", "--train", "--valid", "--score", "--set",
        "--batch-seconds", "--max-seconds", "--save-every", "--augment", "--train-hours")
ASR_SIZES = {"watch": dict(d_emb=256, layers=10), "phone": dict(d_emb=384, layers=14)}
SR, HOP, WIN, MELS = 16000, 160, 400, 80


# ----------------------------------------------------------------------------- text
def normalise(text):
    """Lower-case Latin, NFC, digits kept, everything that is not a letter, mark, digit or apostrophe becomes a space."""
    t = unicodedata.normalize("NFC", text).lower().replace("\u200c", "").replace("\u200d", "")
    t = "".join(c if (c.isalnum() or unicodedata.category(c).startswith("M") or c == "'") else " " for c in t)
    return re.sub(r"\s+", " ", t).strip()


def build_vocab(texts, min_count=5):
    count = {}
    for t in texts:
        for c in t:
            count[c] = count.get(c, 0) + 1
    chars = sorted(c for c, n in count.items() if n >= min_count or c == " ")
    return ["<blank>"] + chars                                         # id 0 = CTC blank; unknown characters are dropped


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error_rates(pairs):
    """pairs: [(reference, hypothesis)] -> (WER, CER), errors summed over the set."""
    we = wn = ce = cn = 0
    for ref, hyp in pairs:
        we += edit(ref.split(), hyp.split()); wn += len(ref.split())
        ce += edit(ref, hyp); cn += len(ref)
    return we / max(1, wn), ce / max(1, cn)


# ----------------------------------------------------------------------------- features
def mel_filters(n_fft=WIN, n_mels=MELS, sr=SR, fmin=20.0, fmax=7600.0):
    hz2mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    pts = torch.tensor([mel2hz(m) for m in np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)], dtype=torch.float32)
    freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    lo, mid, hi = pts[:-2, None], pts[1:-1, None], pts[2:, None]
    return torch.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)).clamp_min(0)      # [mels, bins]


class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("fb", mel_filters(), persistent=False)
        self.register_buffer("win", torch.hann_window(WIN), persistent=False)

    def forward(self, wav, n):
        """wav [B, S] float in [-1, 1], n [B] samples -> log-mel [B, T, 80], frames [B]."""
        spec = torch.stft(wav, WIN, HOP, WIN, self.win, center=True, return_complex=True).abs().pow(2)   # [B, bins, T]
        mel = torch.log((self.fb @ spec).clamp_min(1e-5)).transpose(1, 2)
        frames = 1 + n // HOP
        valid = (torch.arange(mel.shape[1], device=wav.device)[None] < frames[:, None])[..., None]
        mean = (mel * valid).sum(1, keepdim=True) / frames[:, None, None]
        return ((mel - mean) * valid) / 4.0, frames


def spec_augment(mel, frames, g, n_freq=2, F_max=15, n_time=2, t_share=0.05):
    B, T, M = mel.shape
    mel = mel.clone()
    for b in range(B):
        for _ in range(n_freq):
            w = int(torch.randint(0, F_max + 1, (1,), generator=g)); f0 = int(torch.randint(0, M - w + 1, (1,), generator=g))
            mel[b, :, f0:f0 + w] = 0
        L = int(frames[b])
        for _ in range(n_time):
            w = int(torch.randint(0, max(1, int(t_share * L)) + 1, (1,), generator=g)); t0 = int(torch.randint(0, max(1, L - w), (1,), generator=g))
            mel[b, t0:t0 + w] = 0
    return mel


# ----------------------------------------------------------------------------- model
class FlyASR(nn.Module):
    def __init__(self, blocks, D, vocab):
        super().__init__()
        self.front = Frontend()
        self.conv1, self.conv2 = nn.Conv1d(MELS, D, 3, 2, 1), nn.Conv1d(D, D, 3, 2, 1)
        self.blocks = blocks
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, vocab)

    @staticmethod
    def out_len(frames):
        l1 = (frames - 1) // 2 + 1
        return (l1 - 1) // 2 + 1

    def encode(self, mel, frames):
        x = F.gelu(self.conv1(mel.transpose(1, 2)))
        x = F.gelu(self.conv2(x)).transpose(1, 2)                      # [B, T', D]
        L = self.out_len(frames)
        T = x.shape[1]
        ok = torch.arange(T, device=x.device)[None] < L[:, None]       # [B, T']
        pos = torch.arange(T, device=x.device)[None].expand(x.shape[0], T)
        mask = ok[:, None, None, :].expand(-1, 1, T, T)                # every frame attends to every real frame
        x = x * ok[..., None]
        for blk in self.blocks:
            x = blk(x, pos, mask)
        return self.head(self.norm(x)), L

    def forward(self, wav, n, augment=None):
        mel, frames = self.front(wav, n)
        if augment is not None:
            mel = spec_augment(mel, frames, augment)
        return self.encode(mel, frames)


def greedy(logits, L, vocab):
    out = []
    for row, l in zip(logits.argmax(-1).cpu().tolist(), L.cpu().tolist()):
        prev, s = 0, []
        for i in row[:l]:
            if i != prev and i != 0:
                s.append(vocab[i])
            prev = i
        out.append(re.sub(r"\s+", " ", "".join(s)).strip())
    return out


# ----------------------------------------------------------------------------- data
class Split:
    def __init__(self, data, name, vocab=None, max_seconds=20.0):
        self.pcm = np.memmap(os.path.join(data, name + ".pcm"), dtype=np.int16, mode="r")
        rows = [json.loads(l) for l in open(os.path.join(data, name + ".jsonl"), encoding="utf-8") if l.strip()]
        for r in rows:
            r["text"] = normalise(r["text"])
        self.rows = [r for r in rows if r["text"] and SR * 0.3 <= r["n"] <= SR * max_seconds]
        self.dropped = len(rows) - len(self.rows)
        self.hours = sum(r["n"] for r in self.rows) / SR / 3600
        self.vocab = vocab

    def limit_hours(self, hours, seed=0):
        """Keep a random subset of about `hours` hours (the screen uses 100 hours)."""
        order = np.random.default_rng(seed).permutation(len(self.rows))
        keep, tot = [], 0
        for i in order:
            if tot >= hours * 3600 * SR:
                break
            keep.append(self.rows[i]); tot += self.rows[i]["n"]
        self.rows, self.hours = keep, tot / SR / 3600

    def batches(self, batch_seconds, rng=None):
        """Lists of row indices of similar length, each at most batch_seconds of padded audio; shuffled if rng."""
        order = np.argsort([r["n"] for r in self.rows], kind="stable")
        out, cur, longest = [], [], 0
        for i in order:
            n = self.rows[i]["n"]
            if cur and max(longest, n) * (len(cur) + 1) > batch_seconds * SR:
                out.append(cur); cur, longest = [], 0
            cur.append(int(i)); longest = max(longest, n)
        if cur:
            out.append(cur)
        if rng is not None:
            out = [out[i] for i in rng.permutation(len(out))]
        return out

    def load(self, idx, dev, speed=1.0):
        rows = [self.rows[i] for i in idx]
        wavs = [torch.from_numpy(np.asarray(self.pcm[r["off"]:r["off"] + r["n"]], dtype=np.float32) / 32768.0) for r in rows]
        if speed != 1.0:                                               # resampling: tempo and pitch change together
            wavs = [F.interpolate(w[None, None], size=max(1, int(len(w) / speed)), mode="linear", align_corners=False)[0, 0] for w in wavs]
        n = torch.tensor([len(w) for w in wavs])
        wav = torch.zeros(len(wavs), int(n.max()))
        for i, w in enumerate(wavs):
            wav[i, :len(w)] = w
        tgt = None
        if self.vocab is not None:
            ids = {c: i for i, c in enumerate(self.vocab)}
            tgt = [[ids[c] for c in r["text"] if c in ids] for r in rows]
        return wav.to(dev), n.to(dev), tgt, [r["text"] for r in rows]


@torch.no_grad()
def score(model, split, vocab, dev, batch_seconds=200):
    model.eval()
    pairs = []
    for idx in split.batches(batch_seconds):
        wav, n, _, refs = split.load(idx, dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits, L = model(wav, n)
        pairs += list(zip(refs, greedy(logits.float(), L, vocab)))
    model.train()
    wer, cer = error_rates(pairs)
    return dict(utterances=len(pairs), hours=split.hours, wer=wer, cer=cer, dropped=split.dropped, samples=pairs[:: max(1, len(pairs) // 5)][:5])


def ctc_step(model, wav, n, tgt, g):
    logits, L = model(wav, n, augment=g)
    lp = F.log_softmax(logits.float(), -1).transpose(0, 1)            # [T, B, V]
    tl = torch.tensor([len(t) for t in tgt], device=wav.device)
    flat = torch.tensor([i for t in tgt for i in t], device=wav.device)
    return F.ctc_loss(lp, flat, L, tl, blank=0, reduction="mean", zero_infinity=True)


def train(model, tr, valids, vocab, E, dev, log, out):
    lr, hours = float(E.get("lr", 5e-4)), float(E.get("hours", 100))
    bsec, seed, aug = float(E.get("batch_seconds", 400)), int(E.get("seed", 1)), E.get("augment", "1") == "1"
    rng, g = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    per_epoch = tr.batches(bsec)
    steps = max(1, int(round(hours / max(1e-9, tr.hours) * len(per_epoch))))
    warm = max(1, steps // 20)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))))
    state_f, save_every, s, curve, spent = os.path.join(out, "state.pt"), int(E.get("save_every", 500)), 0, [], 0.0
    if os.path.exists(state_f):
        st = torch.load(state_f, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng"]; g.set_state(st["g"])
        s, curve, spent = st["step"], st["curve"], st["seconds"]
        log(f"resumed from step {s}")
    log(f"{steps} steps, {len(per_epoch)} batches per pass over {tr.hours:.1f} hours, about {hours:.0f} audio hours in all, lr {lr}")
    t0, seen = time.time() - spent, 0.0
    while s < steps:
        for idx in tr.batches(bsec, rng):
            speed = float(rng.choice([0.9, 1.0, 1.1])) if aug else 1.0
            wav, n, tgt, _ = tr.load(idx, dev, speed)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                loss = ctc_step(model, wav, n, tgt, g if aug else None)
            if not math.isfinite(loss.item()):
                log(f"step {s}: loss not finite, batch skipped"); opt.zero_grad(set_to_none=True); continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            s += 1; seen += float(n.sum()) / SR / 3600
            if s % max(1, steps // 20) == 0 or s == steps:
                name, v = next(iter(valids.items()))
                r = score(model, v, vocab, dev)
                curve.append([s, r["wer"], r["cer"]])
                log(f"step {s}/{steps} ctc {loss.item():.3f} | {name} WER {100 * r['wer']:.1f}% CER {100 * r['cer']:.1f}% "
                    f"| {seen / max(1e-9, (time.time() - t0) / 3600):.0f}x real time")
            if save_every and s % save_every == 0 and s < steps:
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.bit_generator.state,
                                g=g.get_state(), step=s, curve=curve, seconds=time.time() - t0), state_f + ".tmp")
                os.replace(state_f + ".tmp", state_f)
            if s >= steps:
                break
    return dict(steps=steps, lr=lr, hours_seen=hours, batch_seconds=bsec, augment=aug, curve=curve, seconds=time.time() - t0)


# ----------------------------------------------------------------------------- building
def build(a, arm, size, seed, vocab_n, extra=""):
    import tiny_sweep as ts
    cfg = dict(ASR_SIZES[size])
    opts = f"arch=flyslice;d_emb={cfg['d_emb']};layers={cfg['layers']};mlp_mult=2.5;" + extra
    ts.EXTRA.clear(); ts.EXTRA.update({"*": ts.parse_set(opts)})
    ts.SIZES.setdefault(size, {}).update(dict(pop_dim=16, layers=cfg["layers"], d_emb=cfg["d_emb"], seq=512))
    lm, _ = ts.build(a, arm, size, seed)
    D = a.d_emb
    torch.manual_seed(2000 + seed)
    return FlyASR(lm.blocks, D, vocab_n), dict(arm=arm, size=size, d_emb=D, layers=len(lm.blocks), options=ts.extras(size))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def run(a):
    E = json.loads(os.environ["ASR_ARGS"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data, out = E["data"], E.get("score") or E["out"]
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())
    valid_names = [v for v in E.get("valid", "").split(",") if v]
    if E.get("score"):                                                 # score a finished run on more sets
        res = json.load(open(os.path.join(out, "result.json")))
        vocab = json.load(open(os.path.join(out, "vocab.json"), encoding="utf-8"))
        model, _ = build(a, res["arm"], res["size"], res["seed"], len(vocab), res.get("set", ""))
        model.load_state_dict(torch.load(os.path.join(out, "model.pt"), map_location="cpu")); model.to(dev)
        for v in valid_names:
            res["sets"][v] = score(model, Split(data, v, max_seconds=30), vocab, dev)
            log(f"SCORE {v}: WER {100 * res['sets'][v]['wer']:.2f}% CER {100 * res['sets'][v]['cer']:.2f}% ({res['sets'][v]['utterances']} utterances)")
        json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1, ensure_ascii=False)
        return
    arm, size, seed = E.get("arm", "real"), E.get("size", "watch"), int(E.get("seed", 1))
    tr = Split(data, E.get("train", "train"), max_seconds=float(E.get("max_seconds", 20)))
    if E.get("train_hours"):
        tr.limit_hours(float(E["train_hours"]), seed=0)                # the same subset for every arm and seed
    vocab_f = os.path.join(out, "vocab.json")
    vocab = json.load(open(vocab_f, encoding="utf-8")) if os.path.exists(vocab_f) else build_vocab(r["text"] for r in tr.rows)
    json.dump(vocab, open(vocab_f, "w", encoding="utf-8"), ensure_ascii=False)
    tr.vocab = vocab
    valids = {v: Split(data, v, max_seconds=30) for v in valid_names}
    model, info = build(a, arm, size, seed, len(vocab), E.get("set", ""))
    model.to(dev)
    log(f"FlyBrain-ASR {arm} {size} seed {seed}: {n_params(model):,} parameters ({info}), {len(vocab)} characters, "
        f"train {tr.hours:.1f} hours in {len(tr.rows):,} utterances ({tr.dropped} dropped by length or empty text), {dev}")
    res = dict(arm=arm, size=size, seed=seed, set=E.get("set", ""), params=n_params(model), vocab=len(vocab), train_hours=tr.hours,
               train_utterances=len(tr.rows), **train(model, tr, valids, vocab, E, dev, log, out), sets={})
    for name, v in valids.items():
        res["sets"][name] = score(model, v, vocab, dev)
        log(f"FINAL {name}: WER {100 * res['sets'][name]['wer']:.2f}% CER {100 * res['sets'][name]['cer']:.2f}% "
            f"({res['sets'][name]['utterances']} utterances, {res['sets'][name]['hours']:.1f} hours)")
    torch.save(model.state_dict(), os.path.join(out, "model.pt"))
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1, ensure_ascii=False)
    if os.path.exists(os.path.join(out, "state.pt")):
        os.remove(os.path.join(out, "state.pt"))
    log("done")


def selftest():
    """Synthetic 'speech': every character is a 60 ms tone of its own pitch. A small transformer-block model must
    learn to read it; checks features, lengths, CTC, augmentation, batching, decoding and the error rates."""
    import tempfile
    import flymind as fm
    assert normalise("Hello, World! नमस्ते दुनिया।  It's 5") == "hello world नमस्ते दुनिया it's 5"
    assert error_rates([("a b c", "a x c"), ("hello", "hello")]) == (1 / 4, 1 / 10)
    rng = np.random.default_rng(0)
    words = ["kya", "haal", "hai", "नमस्ते", "chai", "theek", "आज", "hello", "bye", "दिन"]
    chars = sorted(set("".join(words)))
    tone = {c: 300 + 150 * i for i, c in enumerate(chars)}

    def synth(text):
        seg = int(0.06 * SR)
        t = np.arange(seg) / SR
        parts = [np.zeros(seg) if c == " " else 0.5 * np.sin(2 * np.pi * tone[c] * t) for c in text]
        return (np.concatenate(parts + [np.zeros(seg)]) * 32767).astype(np.int16)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for name, n in (("train", 300), ("valid", 40)):
            rows, pcm, off = [], [], 0
            for _ in range(n):
                text = " ".join(rng.choice(words, int(rng.integers(2, 5))))
                w = synth(text)
                rows.append(dict(off=off, n=len(w), text=text, set="synthetic")); pcm.append(w); off += len(w)
            np.concatenate(pcm).tofile(os.path.join(d, name + ".pcm"))
            with open(os.path.join(d, name + ".jsonl"), "w", encoding="utf-8") as f:
                f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
        tr, va = Split(d, "train"), Split(d, "valid")
        vocab = build_vocab(r["text"] for r in tr.rows)
        tr.vocab = vocab
        torch.manual_seed(0)
        model = FlyASR(nn.ModuleList(fm.AttnBlock(64, 2.0) for _ in range(2)), 64, len(vocab))
        wav, n, tgt, _ = tr.load(tr.batches(20)[0], "cpu")
        logits, L = model(wav, n)
        assert logits.shape[1] == int(L.max()) and all(int(l) >= len(t) for l, t in zip(L, tgt)), "frames must cover the targets"
        before = score(model, va, vocab, "cpu")
        with tempfile.TemporaryDirectory() as o:
            train(model, tr, {"valid": va}, vocab, dict(lr="3e-3", hours=str(tr.hours * 30), batch_seconds="40", save_every="0"),
                  "cpu", print, o)
        after = score(model, va, vocab, "cpu")
        print(f"WER {100 * before['wer']:.0f}% -> {100 * after['wer']:.1f}%, CER {100 * before['cer']:.0f}% -> {100 * after['cer']:.1f}%; "
              f"samples {after['samples'][:2]}")
        assert after["cer"] < 0.2 < before["cer"], "the model did not learn the synthetic task"
        tr.pcm._mmap.close(); va.pcm._mmap.close()
    print("selftest ok")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--selftest" in argv:
        selftest(); sys.exit(0)
    E, rest, i = {}, [], 0
    while i < len(argv):
        if argv[i] in OPTS:
            E[argv[i][2:].replace("-", "_")] = argv[i + 1]; i += 2
        else:
            rest.append(argv[i]); i += 1
    os.environ["ASR_ARGS"] = json.dumps(E)
    import tiny_sweep as ts
    ts.fm.cmd_params = run
    sys.argv = [sys.argv[0], "params", "--preset", "s-flyformer-1", "--tokenizer", "smol49k"] + rest
    ts.fm.main()
