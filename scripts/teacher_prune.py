#!/usr/bin/env python3
"""Stage A of docs/DISTILL_SPEC.md: task-level structured compression of the Llama teacher.

    python scripts/teacher_prune.py eval   --model meta-llama/Llama-3.2-3B-Instruct --sets S --out A/T0
    python scripts/teacher_prune.py score  --model meta-llama/Llama-3.2-3B-Instruct --sets S --out A/scores
    python scripts/teacher_prune.py prune  --model ... --sets S --scores A/scores --variant A-task --keep 0.5 --out A/A-task_50
    python scripts/teacher_prune.py selftest          # tiny random model, CPU: pruning equals masking, save / load

score   For each task (hi, hing, en), on its 2,000 calibration conversations: for every MLP hidden unit, the mean over
        tokens of |activation x gradient of the summed reply loss|; for every attention head, the mean over tokens of
        |sum over the head's outputs of activation x gradient| (first-order effect of removing the unit / head).
prune   Keeps a share --keep of MLP units in every layer and the same share of attention heads, then runs the recovery
        fine-tune (LoRA rank 16 on every attention and MLP matrix, --steps steps, merged afterwards) and measures.
        Llama 3.2 uses grouped-query attention (3 query heads share 1 key/value head), so heads are removed as whole
        groups: a group's score is the sum of its query heads' scores.
        Variants: A-task (units ranked by their best rank over the three tasks, i.e. the union of the tasks' top units
        grown evenly to the kept count), A-hi / A-hing / A-en (one task's ranking), A-rand (random, --draw), A-mag
        (L2 norm of the weights attached to the unit / group), T0-ft (keep 1.0: the recovery fine-tune alone).
measures  reply bits/byte per task on the 500 evaluation conversations, parameters, file size (bf16), tokens/s.
Writes <out>/result.json; with --save 1 also the model (safetensors) and tokenizer.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
import torch.nn.functional as F

from distill_common import SYSTEM, TASKS, bits, encode_chat, is_llama3, pad_batch, read_jsonl


# ----------------------------------------------------------------------------- model helpers
def shape(model):
    c = model.config
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return len(model.model.layers), c.intermediate_size, c.num_attention_heads, c.num_key_value_heads, hd


def load(path, dev, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def pad_id(tok):
    if tok.pad_token_id is not None:
        return tok.pad_token_id
    e = tok.convert_tokens_to_ids("<|eot_id|>")
    return tok.eos_token_id if e in (None, tok.unk_token_id) else e


def encode_written(tok, c, task, max_tokens):
    """A conversation the teacher wrote itself (a row of teacher_generate.py, which has its seed number): the prompt
    it was written from, then the chat as "P: ..\\nA: .." text and the end token. The 'reply' is the whole written chat,
    so importance and loss are those of the teacher's real job, writing such chats."""
    import teacher_generate as tg
    p = tok(tg.prompt(tg.seed_of(task, c["i"]), tok), add_special_tokens=False)["input_ids"]
    body = " " + c["turns"][0][1] + "".join("\n" + ("A: " if b else "P: ") + t for b, t in c["turns"][1:])
    e = tok.convert_tokens_to_ids("<|eot_id|>")
    r = tok(body, add_special_tokens=False)["input_ids"] + [tok.eos_token_id if e in (None, tok.unk_token_id) else e]
    return (p + r)[:max_tokens], ([0] * len(p) + [1] * len(r))[:max_tokens], len(body.encode("utf-8"))


def batches(tok, convs, task, bs, max_tokens):
    """Length-sorted batches of (ids, attention, reply mask, reply bytes)."""
    rows = [encode_written(tok, c, task, max_tokens) if "topic" in c else
            encode_chat(tok, SYSTEM[task], [(b, t) for b, t in c["turns"]], max_tokens) for c in convs]
    rows = sorted((r for r in rows if sum(r[1]) > 0), key=lambda r: len(r[0]))       # also drops what the template refused
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        ids, att, rep = pad_batch([(r[0], r[1]) for r in chunk], pad_id(tok))
        yield torch.tensor(ids), torch.tensor(att), torch.tensor(rep), sum(r[2] for r in chunk)


def reply_nll(model, ids, att, rep):
    """Summed next-token loss on the reply tokens (nats)."""
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
    tgt, m = ids[:, 1:], rep[:, 1:].bool()
    return F.cross_entropy(logits[m].float(), tgt[m], reduction="sum")     # reply positions first: full float logits do not fit


@torch.no_grad()
def evaluate(model, tok, sets, dev, bs=16, max_tokens=1024):
    out = {}
    for task in TASKS:
        convs = read_jsonl(os.path.join(sets, f"{task}_eval.jsonl"))
        nll, nb, ntok, t0 = 0.0, 0, 0, time.time()
        for ids, att, rep, b in batches(tok, convs, task, bs, max_tokens):
            nll += reply_nll(model, ids.to(dev), att.to(dev), rep.to(dev)).item(); nb += b; ntok += int(att.sum())
        out[task] = dict(reply_bpb=bits(nll, nb), conversations=len(convs), reply_bytes=nb,
                         forward_tokens_per_s=ntok / max(1e-9, time.time() - t0))
    out["mean_reply_bpb"] = sum(out[t]["reply_bpb"] for t in TASKS) / len(TASKS)
    return out


@torch.no_grad()
def gen_speed(model, tok, dev, batch=32, new=64):
    """Sampled-generation speed on a fixed batch (new tokens per second)."""
    if is_llama3(tok):
        text = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nTell me about your day.<|eot_id|>" \
               "<|start_header_id|>assistant<|end_header_id|>\n\n"
    else:
        text = tok.apply_chat_template([dict(role="user", content="Tell me about your day.")], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"]] * batch, device=dev)
    t0 = time.time()
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=new,
                         min_new_tokens=new, pad_token_id=pad_id(tok), use_cache=True)
    return batch * (out.shape[1] - ids.shape[1]) / (time.time() - t0)


# ----------------------------------------------------------------------------- importance
def score_task(model, tok, convs, task, dev, bs, max_tokens):
    L, I, H, KV, hd = shape(model)
    unit = torch.zeros(L, I, device=dev)
    head = torch.zeros(L, H, device=dev)
    kept, hooks, ntok = {}, [], 0

    def keep(name):
        def hook(mod, args):
            x = args[0]
            x.retain_grad()
            kept[name] = x
        return hook

    emb_hook = model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    for l, layer in enumerate(model.model.layers):
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(keep(("u", l))))
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(keep(("h", l))))
    try:
        for ids, att, rep, _ in batches(tok, convs, task, bs, max_tokens):
            ids, att, rep = ids.to(dev), att.to(dev), rep.to(dev)
            with torch.enable_grad():
                reply_nll(model, ids, att, rep).backward()
            m = att.bool()
            for (kind, l), x in kept.items():
                s = (x.detach() * x.grad).float()                            # [B, T, I] or [B, T, H * hd]
                if kind == "u":
                    unit[l] += s.abs()[m].sum(0)
                else:
                    head[l] += s.view(*s.shape[:2], H, hd).sum(-1).abs()[m].sum(0)
            ntok += int(m.sum()); kept.clear()
    finally:
        emb_hook.remove()
        for h in hooks:
            h.remove()
    return (unit / ntok).cpu(), (head / ntok).cpu()


def magnitude(model):
    L, I, H, KV, hd = shape(model)
    unit, head = torch.zeros(L, I), torch.zeros(L, H)
    rep = H // KV
    for l, layer in enumerate(model.model.layers):
        m, at = layer.mlp, layer.self_attn
        unit[l] = (m.gate_proj.weight.float().pow(2).sum(1) + m.up_proj.weight.float().pow(2).sum(1)
                   + m.down_proj.weight.float().pow(2).sum(0)).sqrt().cpu()
        q = at.q_proj.weight.float().pow(2).sum(1).view(H, hd).sum(1) + at.o_proj.weight.float().pow(2).sum(0).view(H, hd).sum(1)
        kv = (at.k_proj.weight.float().pow(2).sum(1) + at.v_proj.weight.float().pow(2).sum(1)).view(KV, hd).sum(1)
        head[l] = (q + kv.repeat_interleave(rep) / rep).sqrt().cpu()
    return unit, head


# ----------------------------------------------------------------------------- selection
def topk_rows(score, k):
    return [torch.sort(torch.topk(row, k).indices).values for row in score]


def union_rank(scores, k):
    """Per layer: the k units with the best (lowest) rank in any task; ties by the sum of per-task normalised scores."""
    out = []
    for l in range(scores[0].shape[0]):
        ranks = torch.stack([torch.argsort(torch.argsort(s[l], descending=True)) for s in scores])     # [tasks, n]
        norm = sum(s[l] / s[l].sum().clamp_min(1e-30) for s in scores)
        key = ranks.min(0).values.float() - norm / (norm.max() + 1e-30) * 0.5                            # tie-break < 1 rank
        out.append(torch.sort(torch.topk(-key, k).indices).values)
    return out


def groups_of(head, rep):
    return head.view(head.shape[0], -1, rep).sum(-1)                                                     # [L, KV]


def select(variant, keep, sc, model, draw=0):
    """Kept MLP units and kept attention groups per layer."""
    L, I, H, KV, hd = shape(model)
    rep = H // KV
    ku, kg = max(1, round(keep * I)), max(1, round(keep * KV))
    if keep >= 1.0:
        return [torch.arange(I)] * L, [torch.arange(KV)] * L
    if variant == "A-rand":
        g = torch.Generator().manual_seed(1000 + draw)
        return ([torch.sort(torch.randperm(I, generator=g)[:ku]).values for _ in range(L)],
                [torch.sort(torch.randperm(KV, generator=g)[:kg]).values for _ in range(L)])
    if variant == "A-mag":
        u, h = magnitude(model)
        return topk_rows(u, ku), topk_rows(groups_of(h, rep), kg)
    if variant == "A-task":
        return (union_rank([sc[t]["unit"] for t in TASKS], ku),
                union_rank([groups_of(sc[t]["head"], rep) for t in TASKS], kg))
    task = variant[2:]
    assert task in TASKS, f"unknown variant {variant}"
    return topk_rows(sc[task]["unit"], ku), topk_rows(groups_of(sc[task]["head"], rep), kg)


def overlap(sc, model, keeps=(0.75, 0.5, 0.25)):
    """Mean Jaccard overlap between the per-task kept unit sets (and group sets) at each keep ratio."""
    L, I, H, KV, hd = shape(model)
    out = {}
    for keep in keeps:
        sets = {t: select("A-" + t, keep, sc, model) for t in TASKS}
        row = {}
        for i, a in enumerate(TASKS):
            for b in TASKS[i + 1:]:
                for name, j in (("units", 0), ("groups", 1)):
                    jac = [len(set(x.tolist()) & set(y.tolist())) / len(set(x.tolist()) | set(y.tolist()))
                           for x, y in zip(sets[a][j], sets[b][j])]
                    row[f"{a}-{b}_{name}"] = sum(jac) / len(jac)
        row["chance_units"] = keep / (2 - keep); out[str(keep)] = row
    return out


# ----------------------------------------------------------------------------- structured pruning
def sliced(lin, rows=None, cols=None):
    w = lin.weight.data
    if rows is not None:
        w = w[rows.to(w.device)]
    if cols is not None:
        w = w[:, cols.to(w.device)]
    new = nn.Linear(w.shape[1], w.shape[0], bias=lin.bias is not None, device=w.device, dtype=w.dtype)
    new.weight.data.copy_(w)
    if lin.bias is not None:
        new.bias.data.copy_(lin.bias.data if rows is None else lin.bias.data[rows.to(w.device)])
    new.weight.requires_grad_(False)
    return new


def dims(idx, width):
    return (idx[:, None] * width + torch.arange(width)[None]).reshape(-1)


def prune(model, units, groups):
    """Remove MLP units and attention groups in place; the tensors get smaller and the config is updated."""
    L, I, H, KV, hd = shape(model)
    rep = H // KV
    assert len({len(u) for u in units}) == 1 and len({len(g) for g in groups}) == 1, "same count in every layer"
    for layer, u, g in zip(model.model.layers, units, groups):
        m, at = layer.mlp, layer.self_attn
        m.gate_proj, m.up_proj, m.down_proj = sliced(m.gate_proj, rows=u), sliced(m.up_proj, rows=u), sliced(m.down_proj, cols=u)
        qd, kd = dims(dims(g, rep), hd), dims(g, hd)                    # query heads g*rep .. g*rep+rep-1 use kv head g
        at.q_proj, at.o_proj = sliced(at.q_proj, rows=qd), sliced(at.o_proj, cols=qd)
        at.k_proj, at.v_proj = sliced(at.k_proj, rows=kd), sliced(at.v_proj, rows=kd)
        for name, val in (("num_heads", len(g) * rep), ("num_key_value_heads", len(g)), ("head_dim", hd),
                          ("num_key_value_groups", rep)):
            if hasattr(at, name):
                setattr(at, name, val)
    c = model.config
    c.intermediate_size, c.num_key_value_heads, c.num_attention_heads, c.head_dim = len(units[0]), len(groups[0]), len(groups[0]) * rep, hd
    return model


def save_pruned(model, tok, units, groups, base, path):
    """Weights plus the kept indices. Not save_pretrained: its config check refuses a head count that does not divide
    the hidden size (18 heads at keep 0.75), although head_dim is set and the model runs."""
    from safetensors.torch import save_model
    os.makedirs(path, exist_ok=True)
    save_model(model, os.path.join(path, "pruned.safetensors"))
    torch.save(dict(base=base, units=[u.cpu() for u in units], groups=[g.cpu() for g in groups]), os.path.join(path, "prune.pt"))
    tok.save_pretrained(path)


def load_teacher(path, dev, dtype=torch.bfloat16):
    """A hub id / save_pretrained folder, or a folder written by save_pruned (base model pruned, then its weights)."""
    if not os.path.exists(os.path.join(path, "prune.pt")):
        return load(path, dev, dtype)
    from safetensors.torch import load_model
    info = torch.load(os.path.join(path, "prune.pt"))
    tok, model = load(info["base"], "cpu", dtype)
    prune(model, info["units"], info["groups"])
    load_model(model, os.path.join(path, "pruned.safetensors"))
    return tok, model.to(dev)


# ----------------------------------------------------------------------------- recovery fine-tune (LoRA, merged after)
class LoRA(nn.Module):
    def __init__(self, base, r=16, alpha=32):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        y = self.base(x)
        return y + (F.linear(F.linear(x.float(), self.A), self.B) * self.scale).to(y.dtype)

    def merged(self):
        self.base.weight.data += (self.B @ self.A * self.scale).to(self.base.weight.dtype)
        return self.base


LORA_ON = (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")), ("mlp", ("gate_proj", "up_proj", "down_proj")))


def recover(model, tok, sets, tasks, dev, steps, bs, lr, max_tokens, log, rank=16):
    for layer in model.model.layers:
        for part, names in LORA_ON:
            for n in names:
                setattr(getattr(layer, part), n, LoRA(getattr(getattr(layer, part), n), rank))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 50) * max(0.0, 1 - s / steps))
    data = []
    for t in tasks:
        data += list(batches(tok, read_jsonl(os.path.join(sets, f"{t}_calib.jsonl")), t, bs, max_tokens))
    g = torch.Generator().manual_seed(0)
    model.train()
    s, t0 = 0, time.time()
    while s < steps:
        for i in torch.randperm(len(data), generator=g).tolist():
            ids, att, rep, nb = data[i]
            ids, att, rep = ids.to(dev), att.to(dev), rep.to(dev)
            loss = reply_nll(model, ids, att, rep) / rep[:, 1:].sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            s += 1
            if s % 200 == 0 or s == steps:
                log(f"recover step {s}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f} s)")
            if s >= steps:
                break
    for layer in model.model.layers:
        for part, names in LORA_ON:
            for n in names:
                setattr(getattr(layer, part), n, getattr(getattr(layer, part), n).merged())
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return len(data)


# ----------------------------------------------------------------------------- commands
def n_params(model):
    return sum(p.numel() for p in model.parameters())


def measure(model, tok, a, dev, extra):
    res = dict(extra, params=n_params(model), size_bytes_bf16=2 * n_params(model), **evaluate(model, tok, a.sets, dev, a.batch, a.max_tokens))
    res["generate_tokens_per_s"] = gen_speed(model, tok, dev)
    return res


def cmd_eval(a, dev, log):
    tok, model = load(a.model, dev)
    res = measure(model, tok, a, dev, dict(variant="T0", keep=1.0, model=a.model))
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    log("T0 " + " ".join(f"{t} {res[t]['reply_bpb']:.4f}" for t in TASKS) + f" mean {res['mean_reply_bpb']:.4f} bits/byte; "
        f"{res['params']:,} parameters; {res['generate_tokens_per_s']:.0f} generated tokens/s")


def cmd_score(a, dev, log):
    tok, model = load(a.model, dev)
    sc = {}
    for task in TASKS:
        t0 = time.time()
        convs = read_jsonl(os.path.join(a.sets, f"{task}_calib.jsonl"))
        u, h = score_task(model, tok, convs, task, dev, a.batch, a.max_tokens)
        sc[task] = dict(unit=u, head=h)
        log(f"scores {task}: {len(convs)} conversations, {time.time() - t0:.0f} s")
    torch.save(sc, os.path.join(a.out, "scores.pt"))
    ov = overlap(sc, model)
    json.dump(dict(model=a.model, overlap=ov), open(os.path.join(a.out, "scores.json"), "w"), indent=1)
    log("overlap of per-task kept sets (Jaccard): " + json.dumps(ov))


def cmd_prune(a, dev, log):
    tok, model = load(a.model, dev)
    sc = torch.load(os.path.join(a.scores, "scores.pt")) if a.variant not in ("A-rand", "A-mag", "T0-ft") else None
    units, groups = select(a.variant, 1.0 if a.variant == "T0-ft" else a.keep, sc, model, a.draw)
    before = n_params(model)
    if a.variant != "T0-ft":
        prune(model, units, groups)
    log(f"{a.variant} keep {a.keep} draw {a.draw}: {before:,} -> {n_params(model):,} parameters; "
        f"{len(units[0])} MLP units and {len(groups[0])} attention groups per layer")
    res = dict(variant=a.variant, keep=a.keep, draw=a.draw, model=a.model, params_before=before, recover_steps=a.steps)
    if a.before == 1:
        res["before_recovery"] = evaluate(model, tok, a.sets, dev, a.batch, a.max_tokens)
        log("before recovery: mean reply bits/byte %.4f" % res["before_recovery"]["mean_reply_bpb"])
    tasks = [a.variant[2:]] if a.variant[2:] in TASKS else list(TASKS)
    if a.steps > 0:
        res["recover_batches"] = recover(model, tok, a.sets, tasks, dev, a.steps, a.train_batch, a.lr, a.max_tokens, log)
        res["recover_tasks"] = tasks
    res = measure(model, tok, a, dev, res)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    log(f"FINAL {a.variant} keep {a.keep}: " + " ".join(f"{t} {res[t]['reply_bpb']:.4f}" for t in TASKS)
        + f" mean {res['mean_reply_bpb']:.4f} bits/byte; {res['params']:,} parameters; "
        f"{res['generate_tokens_per_s']:.0f} generated tokens/s")
    if a.save == 1:
        save_pruned(model, tok, units, groups, a.model, os.path.join(a.out, "model"))
        log("saved " + os.path.join(a.out, "model"))
    if a.gen_out:                # write a corpus with this model while it is in memory (no second copy on disk)
        import teacher_generate as tg
        for item in a.gen.split(","):
            lang, nbytes = item.split("=")
            tg.generate(argparse.Namespace(model=f"{a.model} {a.variant} keep {a.keep}", lang=lang, bytes=float(nbytes),
                                           out=a.gen_out, batch=a.gen_batch, max_new=220, max_seeds=a.gen_max_seeds,
                                           temperature=0.8, top_p=0.95, opening="own", sets=a.sets), tok, model, dev)
            log(f"generated {lang} into {a.gen_out}")


def selftest():
    """Tiny random Llama-shaped model: (1) pruning == zeroing the removed units / heads in the full model;
    (2) keep 1.0 changes nothing; (3) save / load round trip; (4) merged LoRA == unmerged; (5) scores are finite."""
    import tempfile
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=97, hidden_size=48, intermediate_size=80, num_hidden_layers=3, num_attention_heads=6,
                      num_key_value_heads=2, max_position_embeddings=64)
    full = LlamaForCausalLM(cfg).eval()
    ids = torch.randint(0, 97, (3, 17))
    ref = full(input_ids=ids).logits
    L, I, H, KV, hd = shape(full)
    g = torch.Generator().manual_seed(1)
    units = [torch.sort(torch.randperm(I, generator=g)[:40]).values for _ in range(L)]
    groups = [torch.sort(torch.randperm(KV, generator=g)[:1]).values for _ in range(L)]
    hooks = []
    for layer, u, gr in zip(full.model.layers, units, groups):         # masked reference
        um = torch.zeros(I); um[u] = 1
        hm = torch.zeros(H * hd); hm[dims(dims(gr, H // KV), hd)] = 1
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(lambda m, args, um=um: (args[0] * um,)))
        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(lambda m, args, hm=hm: (args[0] * hm,)))
    masked = full(input_ids=ids).logits
    for h in hooks:
        h.remove()
    import copy
    same = prune(copy.deepcopy(full), [torch.arange(I)] * L, [torch.arange(KV)] * L)
    e0 = (same(input_ids=ids).logits - ref).abs().max().item()
    small = prune(copy.deepcopy(full), units, groups)
    e1 = (small(input_ids=ids).logits - masked).abs().max().item()
    with tempfile.TemporaryDirectory() as d:
        small.save_pretrained(d)
        again = AutoModelForCausalLM.from_pretrained(d).eval()
        e2 = (again(input_ids=ids).logits - masked).abs().max().item()
    with tempfile.TemporaryDirectory() as d:                            # save_pruned / load_teacher round trip

        class NoTok:
            def save_pretrained(self, path):
                pass
        full.save_pretrained(os.path.join(d, "base"))
        save_pruned(small, NoTok(), units, groups, os.path.join(d, "base"), os.path.join(d, "p"))
        info = torch.load(os.path.join(d, "p", "prune.pt"))
        from safetensors.torch import load_model
        again = prune(AutoModelForCausalLM.from_pretrained(info["base"]).eval(), info["units"], info["groups"])
        load_model(again, os.path.join(d, "p", "pruned.safetensors"))
        e2 = max(e2, (again(input_ids=ids).logits - masked).abs().max().item())
    for p in small.parameters():
        p.requires_grad_(False)
    lin = small.model.layers[0].mlp.up_proj
    lo = LoRA(lin, 4); lo.B.data.normal_()
    x = torch.randn(5, lin.in_features)
    y = lo(x); e3 = (lo.merged()(x) - y).abs().max().item()

    class Tok:                                                          # byte-level stand-in tokenizer
        pad_token_id = 0
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [b % 97 for b in text.encode("utf-8")][:20]}
    convs = [dict(turns=[[0, "kya haal hai"], [1, "sab badhiya"]]), dict(turns=[[0, "hello"], [1, "hi there"]])]
    u, h = score_task(small, Tok(), convs, "hing", "cpu", 2, 200)
    ok5 = bool(torch.isfinite(u).all() and torch.isfinite(h).all() and u.sum() > 0 and h.sum() > 0)
    sel = select("A-task", 0.5, {t: dict(unit=torch.rand(L, I), head=torch.rand(L, H)) for t in TASKS}, full)
    print(f"keep 1.0 max |diff| {e0:.2e}; pruned vs masked {e1:.2e}; after save/load {e2:.2e}; LoRA merge {e3:.2e}; "
          f"scores finite and non-zero {ok5}; A-task keeps {len(sel[0][0])} units, {len(sel[1][0])} groups; "
          f"{n_params(full):,} -> {n_params(small):,} parameters")
    assert e0 < 1e-5 and e1 < 1e-4 and e2 < 1e-4 and e3 < 1e-4 and ok5
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("eval", "score", "prune", "selftest"))
    ap.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
    ap.add_argument("--sets"); ap.add_argument("--scores"); ap.add_argument("--out")
    ap.add_argument("--variant", default="A-task"); ap.add_argument("--keep", type=float, default=0.5)
    ap.add_argument("--draw", type=int, default=0); ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--train-batch", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--save", type=int, default=0); ap.add_argument("--before", type=int, default=1)
    ap.add_argument("--gen-out", default=""); ap.add_argument("--gen", default="hing=9e7,en=6e7,hi=5e7")
    ap.add_argument("--gen-batch", type=int, default=768); ap.add_argument("--gen-max-seeds", type=int, default=10 ** 8)
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "result.json")) and a.cmd != "score" and not getattr(a, "gen_out", ""):
        print("already done:", a.out); return
    logf = open(os.path.join(a.out, "log.txt"), "a")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    {"eval": cmd_eval, "score": cmd_score, "prune": cmd_prune}[a.cmd](a, dev, log)


if __name__ == "__main__":
    main()
