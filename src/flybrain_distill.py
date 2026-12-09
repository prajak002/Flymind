#!/usr/bin/env python3
"""
flybrain_distill.py - fine-tune Qwen2.5-32B-Instruct on a SQuAD + SST-2 + LongBench-v2 mixture,
distil it into a FlyWire-connectome-constrained language model, and report accuracy and
perplexity for both on held-out data.

  python flybrain_distill.py all --data-dir data/flywire_783          # every stage, in order

or stage by stage (each caches its result in --work, final models go to --out):
  prepare        tokenise the three datasets into teacher / student examples
  teacher-train  QLoRA fine-tune the 32B on every training example        -> output/teacher_lora/
  teacher-label  cache the teacher's top-k next-token distribution at every answer token
  teacher-eval   teacher accuracy, EM/F1 and perplexity on the test sets
  student-train  distil into the fly brain (also --wiring shuffled / --arch gru controls)
                                                                          -> output/student_<tag>.pt
  evaluate       student metrics + final comparison table               -> output/results.md, .json

Data used
  rajpurkar/squad        train 87,599 -> train | validation 10,570 -> test   (EM / F1 / perplexity)
  stanfordnlp/sst2       train 67,349 -> train | validation 872    -> test   (accuracy / perplexity)
                         (the official SST-2 test split has hidden labels, so it cannot be scored)
  zai-org/LongBench-v2   503 examples, one split: seeded 50/50 -> 252 train | 251 test
                         (accuracy / perplexity; chance is 25%)

Every task is cast as "prompt -> answer tokens" with the Qwen tokenizer for BOTH models, so
perplexity = exp(mean NLL of the gold answer tokens, including the end-of-answer token) is
measured over identical token sequences and is directly comparable between 32B and fly brain.
Choice accuracy (SST-2, LongBench) is the argmax over the candidate answers' first tokens;
SQuAD accuracy is exact match of the greedy-decoded answer (official SQuAD normalisation).

Version 2 students (re-uses the cached teacher files, no 32B needed):
  python flybrain_distill.py students --data-dir data/flywire_783 --out output_v2
  = student-prompts (question-first prompts, verified against the cached teacher labels)
  + whole-brain fly (139,248 neurons), shuffled whole brain, GRU, then evaluate.

Smoke test on a laptop (tiny teacher, 16 examples per split):
  python flybrain_distill.py all --teacher-id Qwen/Qwen2.5-0.5B-Instruct --no-4bit --limit 16 ...
"""
import argparse
import collections
import json
import math
import os
import pickle
import re
import string
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 1234
SYSTEM = "You are a precise assistant. Reply with only the answer, nothing else."
TASKS = ("squad", "sst2", "longbench")


# ============================================================================ utilities
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pad(seqs, pad_id, side="right"):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        sl = slice(0, len(s)) if side == "right" else slice(L - len(s), L)
        ids[i, sl] = torch.tensor(s, dtype=torch.long)
        mask[i, sl] = 1
    return ids, mask


def token_batches(lengths, max_tokens, max_bs, shuffle=False, seed=SEED, solo_len=None):
    """Group examples of similar length so each padded batch holds <= max_tokens tokens.
    Examples longer than solo_len get a batch of their own: with no padding the model needs no
    attention mask, so SDPA can use its O(L)-memory flash kernel instead of the math kernel that
    materialises [heads, L, L] scores (5 GB per layer for one 8k-token LongBench example)."""
    lengths = np.asarray(lengths)
    solo = [] if solo_len is None else [[int(i)] for i in np.where(lengths > solo_len)[0]]
    keep = np.arange(len(lengths)) if solo_len is None else np.where(lengths <= solo_len)[0]
    batches, cur, cur_max = [], [], 0
    for i in keep[np.argsort(lengths[keep], kind="stable")]:
        m = max(cur_max, lengths[i])
        if cur and (m * (len(cur) + 1) > max_tokens or len(cur) >= max_bs):
            batches.append(cur)
            cur, m = [], lengths[i]
        cur.append(int(i))
        cur_max = m
    if cur:
        batches.append(cur)
    batches += solo
    if shuffle:
        np.random.default_rng(seed).shuffle(batches)
    return batches


def load_tokenizer(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.teacher_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def save_pickle(obj, path):
    with open(path + ".tmp", "wb") as f:
        pickle.dump(obj, f)
    os.replace(path + ".tmp", path)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ============================================================================ 1. prepare
def render(task, row):
    """-> (text before context, context, text after context, answer, choices, gold_idx, golds)"""
    if task == "squad":
        ans = row["answers"]["text"]
        return ("Read the passage and answer the question with the shortest span copied from the "
                "passage.\n\nPassage:\n", row["context"], "\n\nQuestion: " + row["question"],
                ans[0], None, None, list(ans))
    if task == "sst2":
        ch = ["negative", "positive"]
        return ("Is the sentiment of this movie-review sentence positive or negative?\n\nSentence: ",
                row["sentence"].strip(), "", ch[row["label"]], ch, int(row["label"]), None)
    ch = ["A", "B", "C", "D"]
    opts = "".join(f"\n({c}) {row['choice_' + c]}" for c in ch)
    return ("Read the text and answer the multiple-choice question.\n\n<text>\n", row["context"],
            "\n</text>\n\nQuestion: " + row["question"] + opts + "\n\nAnswer with the letter only.",
            row["answer"].strip(), ch, ch.index(row["answer"].strip()), None)


def middle_truncate(tok, text, n_tok):
    """Keep the first and last n_tok/2 tokens of the context (LongBench's official scheme)."""
    if n_tok <= 0:
        return ""
    if len(text) > n_tok * 16:                      # pre-cut huge contexts before tokenising
        h = n_tok * 8
        text = text[:h] + text[-h:]
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= n_tok:
        return text
    k = n_tok // 2
    return tok.decode(ids[:k]) + "\n[...]\n" + tok.decode(ids[len(ids) - (n_tok - k):])


def fit(tok, head, ctx, tail, n_ans, budget, wrap):
    """Largest middle-truncation of ctx so that wrap(prompt) + answer fits in budget tokens."""
    fixed = len(wrap(head + tail))
    allowed = budget - fixed - n_ans - 8
    while True:
        ids = wrap(head + middle_truncate(tok, ctx, allowed) + tail)
        if len(ids) + n_ans <= budget or allowed <= 0:
            return ids
        allowed = int(allowed * 0.9)


def build_examples(tok, task, rows, teacher_budget, student_budget, max_ans):
    end = tok.convert_tokens_to_ids("<|im_end|>")

    def t_wrap(content):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
        return tok.encode(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                          add_special_tokens=False)

    def s_wrap(content):
        return tok.encode(f"[{task}]\n{content}\nAnswer:\n", add_special_tokens=False)

    out = []
    for row in rows:
        head, ctx, tail, ans, choices, gold_idx, golds = render(task, row)
        ans_ids = tok.encode(ans, add_special_tokens=False)[:max_ans] + [end]
        cand = None
        if choices:
            cand = [tok.encode(c, add_special_tokens=False)[0] for c in choices]
            assert len(set(cand)) == len(cand), f"{task}: choices share a first token"
        out.append(dict(task=task, ans=ans_ids, cand=cand, gold_idx=gold_idx, golds=golds,
                        t_prompt=fit(tok, head, ctx, tail, len(ans_ids), teacher_budget, t_wrap),
                        s_prompt=fit(tok, head, ctx, tail, len(ans_ids), student_budget, s_wrap)))
    return out


def load_splits(a):
    """The exact train/test example order used by prepare (and re-used by student-prompts)."""
    from datasets import load_dataset
    lim = (lambda d: d.select(range(min(a.limit, len(d))))) if a.limit else (lambda d: d)
    sq = load_dataset("rajpurkar/squad")
    ss = load_dataset("stanfordnlp/sst2")
    lb = load_dataset("zai-org/LongBench-v2", split="train")
    perm = np.random.default_rng(SEED).permutation(len(lb))
    n_test = int(round(len(lb) * a.longbench_test_frac))
    lb_test, lb_train = lb.select(np.sort(perm[:n_test])), lb.select(np.sort(perm[n_test:]))
    return {"train": [(t, lim(d)) for t, d in [("squad", sq["train"]), ("sst2", ss["train"]), ("longbench", lb_train)]],
            "test": [(t, lim(d)) for t, d in [("squad", sq["validation"]), ("sst2", ss["validation"]), ("longbench", lb_test)]]}


def render_student_qf(task, row):
    """Student prompt with the question BEFORE the passage: a recurrent reader can't look back,
    so it has to know what to keep while it reads. SST-2 has no question and is unchanged."""
    if task == "squad":
        return ("Question: " + row["question"] + "\n\nAnswer with the shortest span copied from this passage."
                "\n\nPassage:\n", row["context"], "")
    if task == "sst2":
        return render(task, row)[:3]
    opts = "".join(f"\n({c}) {row['choice_' + c]}" for c in "ABCD")
    return ("Question: " + row["question"] + opts + "\n\nAnswer with the letter only. Text:\n", row["context"], "")


def cmd_student_prompts(a):
    """Add question-first student prompts (key s_prompt_qf) to the cached example files.
    Teacher prompts, answers and teacher labels are untouched; every answer is re-derived and
    checked so the cached teacher top-k labels stay aligned example by example."""
    paths = {s: os.path.join(a.work, f"examples_{s}.pkl") for s in ("train", "test")}
    exs = {s: load_pickle(p) for s, p in paths.items()}
    if all("s_prompt_qf" in e for s in exs for e in exs[s]):
        log("question-first student prompts already present"); return
    tok = load_tokenizer(a)
    end = tok.convert_tokens_to_ids("<|im_end|>")

    def s_wrap_for(task):
        return lambda content: tok.encode(f"[{task}]\n{content}\nAnswer:\n", add_special_tokens=False)

    for split, parts in load_splits(a).items():
        ex, k = exs[split], 0
        for task, d in parts:
            t0 = time.time()
            for row in d:
                e = ex[k]
                ans = tok.encode(render(task, row)[3], add_special_tokens=False)[:a.max_answer_tokens] + [end]
                if e["task"] != task or e["ans"] != ans:
                    raise SystemExit(f"{split} example {k} does not match the cache ({e['task']} vs {task}). "
                                     "Use the same --limit / --longbench-test-frac / --max-answer-tokens as prepare.")
                head, ctx, tail = render_student_qf(task, row)
                e["s_prompt_qf"] = fit(tok, head, ctx, tail, len(ans), a.student_max_len, s_wrap_for(task))
                k += 1
            log(f"{split}/{task}: {len(d):,} question-first prompts ({time.time() - t0:.0f}s)")
        if k != len(ex):
            raise SystemExit(f"{split}: rebuilt {k} examples but the cache has {len(ex)}")
        save_pickle(ex, paths[split])
        log(f"updated {paths[split]} (all {k:,} answers verified against the cache)")


def cmd_prepare(a):
    os.makedirs(a.work, exist_ok=True)
    if all(os.path.exists(os.path.join(a.work, f"examples_{s}.pkl")) for s in ("train", "test")):
        log("examples already prepared"); return
    tok = load_tokenizer(a)
    for split, parts in load_splits(a).items():
        budget = a.teacher_max_len if split == "train" else a.teacher_eval_max_len
        ex = []
        for task, d in parts:
            t0 = time.time()
            ex += build_examples(tok, task, d, budget, a.student_max_len, a.max_answer_tokens)
            log(f"{split}/{task}: {len(d):,} examples ({time.time() - t0:.0f}s)")
        save_pickle(ex, os.path.join(a.work, f"examples_{split}.pkl"))
        tl = np.array([len(e["t_prompt"]) for e in ex])
        log(f"{split}: {len(ex):,} examples, teacher prompt tokens mean {tl.mean():.0f} max {tl.max()}")


# ============================================================================ teacher
def load_teacher(a, adapter=None, train=False):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    kw = dict(dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32, attn_implementation="sdpa")
    if not a.no_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        kw["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(a.teacher_id, **kw)
    if a.no_4bit:
        model.to(device())
    gc = {"use_reentrant": False}
    if train:
        if a.no_4bit:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc)
            model.enable_input_require_grads()
        else:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                    gradient_checkpointing_kwargs=gc)
        model = get_peft_model(model, LoraConfig(
            r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        model.print_trainable_parameters()
    elif adapter and os.path.isdir(adapter):
        model = PeftModel.from_pretrained(model, adapter)
        model.eval()
    else:
        log("WARNING: no fine-tuned adapter found, using the zero-shot teacher")
        model.eval()
    return model


def teacher_answer_logits(model, batch, pad_id):
    """Logits at every answer position only: lm_head on gathered states, never [B, L, 152k]."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    dev = base.lm_head.weight.device
    ids, mask = pad([e["t_prompt"] + e["ans"][:-1] for e in batch], pad_id)
    am = None if bool(mask.all()) else mask.to(dev)          # unpadded -> causal flash path
    hs = base.model(input_ids=ids.to(dev), attention_mask=am, use_cache=False).last_hidden_state
    rows, cols = [], []
    for b, e in enumerate(batch):
        p = len(e["t_prompt"])
        rows += [b] * len(e["ans"])
        cols += range(p - 1, p - 1 + len(e["ans"]))
    h = hs[torch.tensor(rows, device=hs.device), torch.tensor(cols, device=hs.device)]
    logits = base.lm_head(h.to(base.lm_head.weight.dtype)).float()
    gold = torch.tensor([t for e in batch for t in e["ans"]], device=logits.device)
    return logits, gold


def cmd_teacher_train(a):
    path = os.path.join(a.out, "teacher_lora")
    if os.path.isdir(path):
        log("teacher adapter exists:", path); return
    ex = load_pickle(os.path.join(a.work, "examples_train.pkl"))
    tok = load_tokenizer(a)
    model = load_teacher(a, train=True)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    if torch.cuda.is_available():
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW8bit(params, lr=a.teacher_lr, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(params, lr=a.teacher_lr, weight_decay=0.0)
    lengths = np.array([len(e["t_prompt"]) + len(e["ans"]) for e in ex])
    per_epoch = len(token_batches(lengths, a.teacher_train_tokens, a.teacher_max_bs, solo_len=a.solo_len))
    total = max(1, math.ceil(per_epoch * a.teacher_epochs / a.accum))
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 0.5 * (1 + math.cos(math.pi * s / total))))
    log(f"teacher fine-tune: {len(ex):,} examples, {per_epoch} micro-batches/epoch, {total} optimizer steps")
    step, micro, t0, run = 0, 0, time.time(), 0.0
    for ep in range(a.teacher_epochs):
        for bi in token_batches(lengths, a.teacher_train_tokens, a.teacher_max_bs, True, SEED + ep, solo_len=a.solo_len):
            logits, gold = teacher_answer_logits(model, [ex[i] for i in bi], tok.pad_token_id)
            loss = F.cross_entropy(logits, gold)
            (loss / a.accum).backward()
            run += loss.item(); micro += 1
            if micro % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                if step % 10 == 0 or step == total:
                    log(f"ep {ep} step {step}/{total} loss {run / a.accum:.4f} "
                        f"{(time.time() - t0) / step:.1f}s/step")
                run = 0.0
    if micro % a.accum:
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    model.save_pretrained(path)
    tok.save_pretrained(path)
    log("saved teacher adapter:", path)


# ---------------------------------------------------------------------------- vLLM inference path
VLLM_PAD_ID = 1 << 30          # top-k slot padding; >= vocab, so kd_loss masks it out


def vllm_engine(a):
    """Teacher inference engine: bf16 (or fp8) base weights + the QLoRA adapter served as LoRA."""
    from vllm import LLM
    from vllm.lora.request import LoRARequest
    adapter = os.path.join(a.out, "teacher_lora")
    has = os.path.isdir(adapter)
    if not has:
        log("WARNING: no fine-tuned adapter found, using the zero-shot teacher")
    rank = next(r for r in (8, 16, 32, 64, 128, 256, 320, 512) if r >= a.lora_r)
    llm = LLM(model=a.teacher_id, dtype="bfloat16", quantization=a.vllm_quant or None,
              tensor_parallel_size=a.vllm_tp, gpu_memory_utilization=a.vllm_mem,
              max_model_len=min(32768, max(a.teacher_max_len, a.teacher_eval_max_len) + a.max_answer_tokens + 16),
              max_num_batched_tokens=a.vllm_batched_tokens, enable_chunked_prefill=True,
              enable_prefix_caching=False, max_logprobs=a.topk, seed=SEED,
              enable_lora=has, max_lora_rank=rank, max_loras=1)
    return llm, (LoRARequest("teacher", 1, adapter) if has else None)


def vllm_score(llm, lora, exs, topk, chunk=512):
    """Teacher-forced pass over prompt + gold answer. vLLM's prompt_logprobs[i] is the
    distribution of prompt token i given tokens < i, so answer token j sits at len(prompt) + j.
    Yields, per example: top-k ids [n, k], top-k logprobs [n, k], gold-token logprobs [n],
    and the first answer position's {token: logprob} dict (for choice accuracy)."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=topk, detokenize=False)
    for s in range(0, len(exs), chunk):
        batch = exs[s:s + chunk]
        outs = llm.generate([TokensPrompt(prompt_token_ids=e["t_prompt"] + e["ans"]) for e in batch],
                            sp, lora_request=lora, use_tqdm=False)
        for e, o in zip(batch, outs):
            p, n = len(e["t_prompt"]), len(e["ans"])
            ids = np.full((n, topk), VLLM_PAD_ID, np.int32)
            lps = np.full((n, topk), -1e4, np.float32)
            gold = np.zeros(n, np.float32)
            first = None
            for j, t in enumerate(e["ans"]):
                d = {k: v.logprob for k, v in o.prompt_logprobs[p + j].items()}
                gold[j] = d[t]                              # vLLM always includes the actual token
                top = sorted(d.items(), key=lambda kv: -kv[1])[:topk]
                ids[j, :len(top)] = [k for k, _ in top]
                lps[j, :len(top)] = [v for _, v in top]
                if j == 0:
                    first = d
            yield ids, lps, gold, first
        log(f"vLLM scored {min(s + chunk, len(exs)):,}/{len(exs):,}")


def vllm_choice(first, cand):
    """Argmax over candidate first tokens. A candidate outside the teacher's top-k has a lower
    logprob than everything inside it, so the argmax is exact whenever any candidate is in the
    top-k; if none is, the teacher answered something else entirely and it is scored wrong (-1)."""
    lp = [first.get(c, -np.inf) for c in cand]
    return int(np.argmax(lp)) if np.isfinite(max(lp)) else -1


def vllm_generate(llm, lora, tok, exs, max_new):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    sp = SamplingParams(max_tokens=max_new, temperature=0.0, skip_special_tokens=True,
                        stop_token_ids=[tok.convert_tokens_to_ids("<|im_end|>")])
    outs = llm.generate([TokensPrompt(prompt_token_ids=e["t_prompt"]) for e in exs], sp,
                        lora_request=lora, use_tqdm=True)
    return [o.outputs[0].text.strip() for o in outs]


@torch.no_grad()
def cmd_teacher_label(a):
    path = os.path.join(a.work, "teacher_train_topk.npz")
    if os.path.exists(path):
        log("teacher labels exist:", path); return
    ex = load_pickle(os.path.join(a.work, "examples_train.pkl"))
    offs = np.concatenate([[0], np.cumsum([len(e["ans"]) for e in ex])])
    ids = np.zeros((offs[-1], a.topk), np.int32)
    lps = np.zeros((offs[-1], a.topk), np.float16)
    if a.engine == "vllm":
        llm, lora = vllm_engine(a)
        for i, (ix, lp, _, _) in enumerate(vllm_score(llm, lora, ex, a.topk)):
            ids[offs[i]:offs[i + 1]], lps[offs[i]:offs[i + 1]] = ix, lp
        np.savez(path, offs=offs, ids=ids, lps=lps)
        log("saved", path)
        return
    tok = load_tokenizer(a)
    model = load_teacher(a, adapter=os.path.join(a.out, "teacher_lora"))
    lengths = np.array([len(e["t_prompt"]) + len(e["ans"]) for e in ex])
    batches = token_batches(lengths, a.teacher_eval_tokens, a.teacher_max_bs * 4, solo_len=a.solo_len)
    t0, done = time.time(), 0
    for k, bi in enumerate(batches):
        logits, _ = teacher_answer_logits(model, [ex[i] for i in bi], tok.pad_token_id)
        lp, ix = torch.log_softmax(logits, -1).topk(a.topk, -1)
        lp, ix = lp.cpu().numpy(), ix.cpu().numpy()
        r = 0
        for i in bi:
            n = len(ex[i]["ans"])
            ids[offs[i]:offs[i] + n], lps[offs[i]:offs[i] + n] = ix[r:r + n], lp[r:r + n]
            r += n
        done += len(bi)
        if k % 100 == 0:
            log(f"label {done:,}/{len(ex):,}  {done / (time.time() - t0):.1f} ex/s")
    np.savez(path, offs=offs, ids=ids, lps=lps)
    log("saved", path)


@torch.no_grad()
def teacher_generate(model, tok, batch, max_new):
    end = tok.convert_tokens_to_ids("<|im_end|>")
    ids, mask = pad([e["t_prompt"] for e in batch], tok.pad_token_id, side="left")
    dev = next(model.parameters()).device
    out = model.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev), max_new_tokens=max_new,
                         do_sample=False, temperature=None, top_p=None, top_k=None,
                         eos_token_id=end, pad_token_id=tok.pad_token_id)
    return [tok.decode(o[ids.shape[1]:], skip_special_tokens=True).strip() for o in out]


def cmd_teacher_eval(a):
    path = os.path.join(a.work, "teacher_test_outputs.pkl")
    if os.path.exists(path):
        log("teacher test outputs exist:", path); return
    ex = load_pickle(os.path.join(a.work, "examples_test.pkl"))
    tok = load_tokenizer(a)
    outs = [dict() for _ in ex]
    if a.engine == "vllm":
        llm, lora = vllm_engine(a)
        missed = 0
        for i, (_, _, gold, first) in enumerate(vllm_score(llm, lora, ex, a.topk)):
            outs[i]["nll"] = -gold
            if ex[i]["cand"]:
                outs[i]["choice"] = vllm_choice(first, ex[i]["cand"])
                missed += outs[i]["choice"] < 0
        if missed:
            log(f"note: {missed} choice questions had no candidate in the teacher's top-{a.topk} (scored wrong)")
        sq = [i for i, e in enumerate(ex) if e["task"] == "squad"]
        for i, g in zip(sq, vllm_generate(llm, lora, tok, [ex[i] for i in sq], a.max_answer_tokens)):
            outs[i]["gen"] = g
        save_pickle(outs, path)
        log("saved", path)
        return
    model = load_teacher(a, adapter=os.path.join(a.out, "teacher_lora"))
    lengths = np.array([len(e["t_prompt"]) + len(e["ans"]) for e in ex])
    with torch.no_grad():
        for bi in token_batches(lengths, a.teacher_eval_tokens, a.teacher_max_bs * 4, solo_len=a.solo_len):
            logits, gold = teacher_answer_logits(model, [ex[i] for i in bi], tok.pad_token_id)
            lp = torch.log_softmax(logits, -1)
            nll = (-lp.gather(1, gold[:, None])[:, 0]).cpu().numpy()
            r = 0
            for i in bi:
                e, n = ex[i], len(ex[i]["ans"])
                outs[i]["nll"] = nll[r:r + n]
                if e["cand"]:
                    outs[i]["choice"] = int(lp[r, e["cand"]].argmax())
                r += n
    sq = [i for i, e in enumerate(ex) if e["task"] == "squad"]
    sq_len = np.array([len(ex[i]["t_prompt"]) for i in sq])
    for k, bj in enumerate(token_batches(sq_len, a.teacher_eval_tokens // 2, a.teacher_max_bs * 4)):
        for i, g in zip([sq[j] for j in bj], teacher_generate(model, tok, [ex[sq[j]] for j in bj],
                                                             a.max_answer_tokens)):
            outs[i]["gen"] = g
        if k % 20 == 0:
            log(f"teacher squad generation batch {k}")
    save_pickle(outs, path)
    log("saved", path)


# ============================================================================ connectome
SIGN = {"ACH": 1.0, "GABA": -1.0, "GLUT": -1.0, "DA": 1.0, "SER": 1.0, "OCT": 1.0}


def load_connectome(a):
    import pandas as pd
    meta = pd.read_csv(os.path.join(a.data_dir, "neurons.csv.gz")).merge(
        pd.read_csv(os.path.join(a.data_dir, "classification.csv.gz")), on="root_id", how="left")
    meta["super_class"] = meta["super_class"].astype(str).str.lower()
    if a.brain == "central":
        meta = meta[~meta.super_class.isin(["optic", "visual_projection", "visual_centrifugal"])]
    meta = meta.drop_duplicates("root_id").reset_index(drop=True)
    rid2i = pd.Series(np.arange(len(meta)), index=meta.root_id.values)
    E = pd.read_feather(os.path.join(a.data_dir, a.connections_file),
                        columns=["pre_pt_root_id", "post_pt_root_id", "syn_count"])
    # rows are per (pre, post, neuropil): sum per neuron pair BEFORE thresholding
    E = E.groupby(["pre_pt_root_id", "post_pt_root_id"], as_index=False, sort=False)["syn_count"].sum()
    E = E[(E.syn_count >= a.min_syn) & (E.pre_pt_root_id != E.post_pt_root_id)
          & E.pre_pt_root_id.isin(rid2i.index) & E.post_pt_root_id.isin(rid2i.index)]
    pre = rid2i.loc[E.pre_pt_root_id.values].values
    post = rid2i.loc[E.post_pt_root_id.values].values
    syn = E.syn_count.values.astype(np.float32)
    sign = meta.nt_type.map(SIGN).fillna(1.0).values.astype(np.float32)
    if a.wiring == "shuffled":      # control: same out-degrees, in-degrees and weights, random targets
        post = np.random.default_rng(SEED).permutation(post)
        S = pd.DataFrame({"pre": pre, "post": post, "syn": syn})
        S = S[S.pre != S.post].groupby(["pre", "post"], as_index=False, sort=False)["syn"].sum()
        pre, post, syn = S.pre.values, S.post.values, S.syn.values.astype(np.float32)
    inp = np.where(meta.super_class.isin(a.input_sc.split(",")))[0]
    # input neurons whose targets are outside this network (e.g. photoreceptors once the optic lobe
    # is removed: 12.4k of 19.3k) would absorb text into dead ends - keep only ones that project
    outdeg = np.bincount(pre, minlength=len(meta))
    n_dead = int((outdeg[inp] == 0).sum())
    inp = inp[outdeg[inp] > 0]
    if n_dead:
        log(f"dropped {n_dead:,} input neurons with no outgoing connection in this network")
    outp = np.where(meta.super_class.isin(a.output_sc.split(",")))[0]
    assert len(inp) and len(outp), f"no input ({len(inp)}) or output ({len(outp)}) neurons"
    log(f"connectome: {len(meta):,} neurons, {len(pre):,} edges (>= {a.min_syn} syn), "
        f"{len(inp):,} input [{a.input_sc}], {len(outp):,} output [{a.output_sc}], wiring={a.wiring}")
    return dict(n=len(meta), pre=pre, post=post, syn=syn, edge_sign=sign[pre], inp=inp, outp=outp)


# ============================================================================ student models
class EdgeSpMM(torch.autograd.Function):
    """out = W r for W given by per-edge values v on fixed (post, pre) indices.

    torch.sparse.mm's own backward materialises a dense N x N gradient for W (11 GB per
    micro-step for the 53k-neuron central brain). Here dL/dv_e = sum_b g[post_e, b] r[pre_e, b]
    is computed only on the existing edges, in chunks, and dL/dr = W^T g uses a CSR transpose.
    """

    @staticmethod
    def forward(ctx, v, r, W, Wt, idx):
        ctx.save_for_backward(r, idx)
        ctx.Wt = Wt
        return torch.sparse.mm(W, r)

    @staticmethod
    def backward(ctx, g):
        r, idx = ctx.saved_tensors
        gv = gr = None
        if ctx.needs_input_grad[0]:
            gv = torch.empty(idx.shape[1], device=g.device, dtype=g.dtype)
            step = max(1, (1 << 25) // max(1, g.shape[1]))
            for s in range(0, idx.shape[1], step):
                post, pre = idx[0, s:s + step], idx[1, s:s + step]
                gv[s:s + step] = (g[post] * r[pre]).sum(1)
        if ctx.needs_input_grad[1]:
            gr = torch.sparse.mm(ctx.Wt, g)
        return gv, gr, None, None, None


class TiedLMHead(nn.Module):
    """features -> d_emb -> logits against the (shared) input embedding table."""

    def __init__(self, n_feat, emb):
        super().__init__()
        self.emb = emb
        self.norm = nn.LayerNorm(n_feat)
        self.proj = nn.Linear(n_feat, emb.embedding_dim)
        self.bias = nn.Parameter(torch.zeros(emb.num_embeddings))

    def forward(self, f):
        return self.proj(self.norm(f)) @ self.emb.weight.t() / math.sqrt(self.emb.embedding_dim) + self.bias


class FlyBrainLM(nn.Module):
    """
    Leaky rate network on the fixed FlyWire wiring, used as a language model.

      r_t        = tanh(relu(h_t))                                  bounded, non-negative rates
      d_t        = g_i (W r_t)_i + b_i + [P e(x_tok)]_i             tokens enter sensory/ascending only
      gamma_i^t  = floor + (1 - floor) sigmoid(a_i + s_i d_t)        selective retention, >= floor
      h_{t+1}    = gamma_i^t h_t + sqrt(1 - gamma_i^t^2) d_t         variance-preserving (LRU-style)
      next token = TiedHead(r_t[descending])                         read out from descending only

    a_i is initialised so the base memory 1/(1 - gamma) is log-uniform in [tau_min, tau_max]
    micro-steps. W keeps the connectome's wiring and Dale's law: |w_ij| learnable, sign fixed by
    the presynaptic transmitter (ACh +, GABA/Glu -, as in Shiu et al. 2024).
    """

    def __init__(self, cfg, C):
        super().__init__()
        self.cfg = cfg
        n = cfg["n"]
        self.K, self.floor, self.ckpt_tokens = cfg["micro_steps"], cfg["gamma_floor"], cfg["ckpt_tokens"]
        order = np.lexsort((C["pre"], C["post"]))            # row-major (post, pre), as coalesce sorts
        C = dict(C, pre=C["pre"][order], post=C["post"][order], edge_sign=C["edge_sign"][order],
                 syn=None if C.get("syn") is None else C["syn"][order])
        self.register_buffer("idx", torch.tensor(np.stack([C["post"], C["pre"]]), dtype=torch.long))
        self.register_buffer("edge_sign", torch.as_tensor(C["edge_sign"], dtype=torch.float32))
        self.register_buffer("inp", torch.as_tensor(C["inp"], dtype=torch.long))
        self.register_buffer("outp", torch.as_tensor(C["outp"], dtype=torch.long))
        if C.get("syn") is not None:    # |w| ~ log(1+syn), normalised by each target's total input
            mag = np.log1p(C["syn"])
            mag = mag / np.sqrt(np.bincount(C["post"], weights=mag, minlength=n)[C["post"]] + 1e-6)
        else:                           # rebuilt from a checkpoint; real values are loaded next
            mag = np.full(len(C["pre"]), 0.1)
        self.w_raw = nn.Parameter(torch.tensor(np.log(np.expm1(np.maximum(mag, 1e-4))), dtype=torch.float32))
        self.gain = nn.Parameter(torch.ones(n))
        self.bias = nn.Parameter(torch.zeros(n))
        tau = np.exp(np.random.default_rng(SEED).uniform(np.log(cfg["tau_min"]), np.log(cfg["tau_max"]), n))
        u = (np.clip(1 - 1 / tau, self.floor + 1e-4, 1 - 1e-5) - self.floor) / (1 - self.floor)
        self.a = nn.Parameter(torch.tensor(np.log(u / (1 - u)), dtype=torch.float32))
        self.s = nn.Parameter(torch.zeros(n))
        self.emb = nn.Embedding(cfg["vocab"], cfg["d_emb"])
        nn.init.normal_(self.emb.weight, std=1.0)
        self.inp_proj = nn.Linear(cfg["d_emb"], len(C["inp"]), bias=False)
        nn.init.normal_(self.inp_proj.weight, std=1 / math.sqrt(cfg["d_emb"]))
        self.head = TiedLMHead(len(C["outp"]), self.emb)

    @classmethod
    def from_checkpoint(cls, ck):
        st = ck["state"]
        C = dict(post=st["idx"][0].numpy(), pre=st["idx"][1].numpy(), edge_sign=st["edge_sign"].numpy(),
                 inp=st["inp"].numpy(), outp=st["outp"].numpy(), syn=None)
        m = cls(ck["cfg"], C)
        m.load_state_dict(st)
        return m

    def context(self):
        """Per-batch edge values plus CSR copies of W and W^T (rebuilt because w_raw changes)."""
        v = self.edge_sign * F.softplus(self.w_raw)
        n = (self.cfg["n"],) * 2
        vd = v.detach()
        W = torch.sparse_coo_tensor(self.idx, vd, n, check_invariants=False).coalesce().to_sparse_csr()
        Wt = torch.sparse_coo_tensor(self.idx.flip(0), vd, n, check_invariants=False).coalesce().to_sparse_csr()
        return v, W, Wt

    def _chunk(self, h, x, m, W):
        # h [N, B] (neurons first: sparse mm needs no transposes), x [T, n_inp, B], m [T, B]
        outs = []
        for t in range(x.shape[0]):
            ext = torch.zeros_like(h).index_add_(0, self.inp, x[t])
            hn = h
            for _ in range(self.K):
                r = torch.tanh(F.relu(hn))
                d = self.gain[:, None] * EdgeSpMM.apply(W[0], r, W[1], W[2], self.idx) + self.bias[:, None] + ext
                g = self.floor + (1 - self.floor) * torch.sigmoid(self.a[:, None] + self.s[:, None] * d)
                hn = g * hn + torch.sqrt((1 - g * g).clamp_min(1e-12)) * d
            h = torch.where(m[t][None, :] > 0, hn, h)          # padding leaves the state untouched
            outs.append(torch.tanh(F.relu(h[self.outp])))
        return h, torch.stack(outs)

    def features(self, ids, mask, W):
        """ids/mask [B, L] right-padded -> per-position readout [B, L, n_out], final state."""
        x = self.inp_proj(self.emb(ids)).permute(1, 2, 0).contiguous()
        m = mask.t().float().contiguous()
        h = torch.zeros(self.cfg["n"], ids.shape[0], device=ids.device)
        outs = []
        from torch.utils.checkpoint import checkpoint
        for s in range(0, ids.shape[1], self.ckpt_tokens):
            sl = slice(s, s + self.ckpt_tokens)
            if torch.is_grad_enabled():
                h, o = checkpoint(self._chunk, h, x[sl], m[sl], W, use_reentrant=False)
            else:
                h, o = self._chunk(h, x[sl], m[sl], W)
            outs.append(o)
        return torch.cat(outs).permute(2, 0, 1), h

    def step(self, h, tok, W):
        x = self.inp_proj(self.emb(tok)).t()[None]
        h, o = self._chunk(h, x, torch.ones(1, tok.shape[0], device=tok.device), W)
        return h, o[0].t()

    def logits(self, f):
        return self.head(f)


class GRULM(nn.Module):
    """Unconstrained control. Pick --gru-hidden to roughly match the fly student's parameters."""

    def __init__(self, cfg, C=None):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg["vocab"], cfg["d_emb"])
        nn.init.normal_(self.emb.weight, std=1.0)
        self.rnn = nn.GRU(cfg["d_emb"], cfg["gru_hidden"], batch_first=True)
        self.head = TiedLMHead(cfg["gru_hidden"], self.emb)

    @classmethod
    def from_checkpoint(cls, ck):
        m = cls(ck["cfg"])
        m.load_state_dict(ck["state"])
        return m

    def context(self):
        return None

    def features(self, ids, mask, W=None):
        lens = mask.sum(1).clamp_min(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(ids), lens, batch_first=True, enforce_sorted=False)
        out, h = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=ids.shape[1])
        return out, h

    def step(self, h, tok, W=None):
        out, h = self.rnn(self.emb(tok)[:, None], h)
        return h, out[:, 0]

    def logits(self, f):
        return self.head(f)


ARCH = {"fly": FlyBrainLM, "gru": GRULM}


def prompt_key(cfg):
    """Which cached student prompt a model was trained with (v1 checkpoints: passage-first)."""
    return "s_prompt_qf" if cfg.get("prompt") == "qf" else "s_prompt"


def init_embedding_from_qwen(emb, a):
    """Start the student's (tied) word vectors from the teacher's own input embeddings, reduced
    to d_emb dimensions by PCA and scaled to unit variance: words begin with Qwen's notion of
    similarity instead of random noise. Cached in --work, shared by every student."""
    V, d = emb.num_embeddings, emb.embedding_dim
    path = os.path.join(a.work, f"qwen_emb_pca{d}.npy")
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        try:
            idx = json.load(open(hf_hub_download(a.teacher_id, "model.safetensors.index.json")))
            shard = idx["weight_map"]["model.embed_tokens.weight"]
        except Exception:
            shard = "model.safetensors"
        log(f"loading Qwen input embeddings from {a.teacher_id}/{shard}")
        with safe_open(hf_hub_download(a.teacher_id, shard), framework="pt") as f:
            E = f.get_tensor("model.embed_tokens.weight")[:V].float().to(device())
        E = E - E.mean(0, keepdim=True)
        _, _, Vt = torch.pca_lowrank(E, q=d, center=False, niter=6)
        Z = E @ Vt[:, :d]
        # whiten: PCA puts most variance in the first components, which would make the tied
        # output head start with extreme logits (worse than uniform); unit variance per dim
        # keeps Qwen's neighbourhood structure with the same scale as the random init
        Z = (Z / Z.std(0, keepdim=True)).cpu().numpy().astype(np.float32)
        np.save(path, Z)
        del E
    Z = np.load(path)
    assert Z.shape == (V, d), f"cached {path} has shape {Z.shape}, expected {(V, d)}"
    with torch.no_grad():
        emb.weight.copy_(torch.from_numpy(Z))
    log(f"word embeddings initialised from Qwen (PCA to {d} dims, whitened)")


def student_batch(model, batch, W, dev, key="s_prompt"):
    """Teacher-forced pass: logits at every answer position, in example order."""
    ids, mask = pad([e[key] + e["ans"][:-1] for e in batch], 0)
    feats, _ = model.features(ids.to(dev), mask.to(dev), W)
    rows, cols = [], []
    for b, e in enumerate(batch):
        p = len(e[key])
        rows += [b] * len(e["ans"])
        cols += range(p - 1, p - 1 + len(e["ans"]))
    f = feats[torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)]
    gold = torch.tensor([t for e in batch for t in e["ans"]], device=dev)
    return model.logits(f), gold


def kd_loss(logits, gold, t_ids, t_lps, T, alpha):
    """alpha * T^2 * CE(teacher top-k at temperature T, student) + (1 - alpha) * CE(gold)."""
    valid = t_ids < logits.shape[1]
    tp = torch.softmax((t_lps / T).masked_fill(~valid, -1e4), -1)
    s_lp = torch.log_softmax(logits / T, -1).gather(1, t_ids.clamp_max(logits.shape[1] - 1))
    kd = -(tp * s_lp).sum(1).mean() * T * T
    return alpha * kd + (1 - alpha) * F.cross_entropy(logits, gold)


def cmd_student_train(a):
    torch.manual_seed(a.seed)
    dev = device()
    tok = load_tokenizer(a)
    ex = load_pickle(os.path.join(a.work, "examples_train.pkl"))
    lab = np.load(os.path.join(a.work, "teacher_train_topk.npz"))
    offs, t_ids, t_lps = lab["offs"], lab["ids"], lab["lps"]
    cfg = dict(arch=a.arch, tag=a.tag, vocab=len(tok), d_emb=a.d_emb, micro_steps=a.micro_steps,
               gamma_floor=a.gamma_floor, tau_min=a.tau_min, tau_max=a.tau_max, ckpt_tokens=a.ckpt_tokens,
               gru_hidden=a.gru_hidden, wiring=a.wiring, min_syn=a.min_syn, input_sc=a.input_sc,
               output_sc=a.output_sc, brain=a.brain, T=a.T, alpha=a.alpha, prompt=a.prompt,
               emb_init=a.emb_init, balance_tasks=not a.no_balance, seed=a.seed,
               student_max_len=a.student_max_len, teacher_id=a.teacher_id)
    key = prompt_key(cfg)
    if key not in ex[0]:
        raise SystemExit("question-first prompts missing: run the 'student-prompts' stage first (or --prompt orig)")
    C = None
    if a.arch == "fly":
        C = load_connectome(a)
        cfg["n"] = C["n"]
    model = ARCH[a.arch](cfg, C)
    if a.emb_init == "qwen":
        init_embedding_from_qwen(model.emb, a)
    model.to(dev)
    n_all = sum(p.numel() for p in model.parameters())
    n_core = n_all - sum(p.numel() for n_, p in model.named_parameters()
                         if n_.startswith(("emb.", "inp_proj.", "head.")))
    log(f"student {a.tag} ({a.arch}): {n_all:,} parameters, of which {n_core:,} in the network itself "
        f"(the rest is the {cfg['vocab']:,}-token word interface)")

    perm = np.random.default_rng(SEED).permutation(len(ex))
    n_val = min(a.val_n, len(ex) // 10)
    val, tr = perm[:n_val], perm[n_val:]
    tr_len = np.array([len(ex[i][key]) + len(ex[i]["ans"]) for i in tr])
    per_epoch = len(token_batches(tr_len, a.student_tokens, a.student_bs))
    total = per_epoch * a.student_epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.student_lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.student_lr, total_steps=total, pct_start=0.05)
    out_path = os.path.join(a.out, f"student_{a.tag}.pt")
    best, step, t0 = float("inf"), 0, time.time()
    ema = {}          # running loss per task: each task's loss is divided by it (task balancing)
    log(f"distilling on {len(tr):,} examples ({n_val} validation), {total} steps")
    for ep in range(a.student_epochs):
        model.train()
        for bj in token_batches(tr_len, a.student_tokens, a.student_bs, True, a.seed + ep):
            bi = tr[bj]
            W = model.context()
            logits, gold = student_batch(model, [ex[i] for i in bi], W, dev, key)
            pos = np.concatenate([np.arange(offs[i], offs[i + 1]) for i in bi])
            loss = kd_loss(logits, gold, torch.tensor(t_ids[pos], dtype=torch.long, device=dev),
                           torch.tensor(t_lps[pos], dtype=torch.float32, device=dev), a.T, a.alpha)
            # batches are length-bucketed, so nearly every batch is one task; without balancing,
            # SQuAD's ~20x larger loss dominates Adam's step sizes and SST-2 barely gets trained
            tasks = [ex[i]["task"] for i in bi]
            task = max(set(tasks), key=tasks.count)
            raw = loss.item()
            ema[task] = raw if task not in ema else 0.98 * ema[task] + 0.02 * raw
            opt.zero_grad(set_to_none=True)
            (loss / ema[task] if cfg["balance_tasks"] else loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 50 == 0:
                log(f"ep {ep} step {step}/{total} loss {raw:.4f} [{task}] running "
                    + " ".join(f"{t}={v:.2f}" for t, v in sorted(ema.items()))
                    + f" {(time.time() - t0) / step:.2f}s/step")
            if step % a.eval_every == 0 or step == total:
                per = student_val_nll(model, [ex[i] for i in val], dev, a, key)
                v = float(np.mean(list(per.values())))      # macro over tasks, not dominated by SQuAD tokens
                log("  validation NLL per task: " + " ".join(f"{t} {x:.3f} (ppl {math.exp(x):.1f})"
                                                           for t, x in per.items()) + f" | macro {v:.3f}")
                if v < best:
                    best = v
                    torch.save({"cfg": cfg, "state": model.state_dict(), "val_nll": v, "val": per, "step": step},
                               out_path)
                    log(f"  saved {out_path}")
                model.train()
    log(f"best validation macro NLL {best:.3f}; model stored at {out_path}")


@torch.no_grad()
def student_val_nll(model, exs, dev, a, key="s_prompt"):
    """Mean answer-token NLL per task on the validation slice."""
    model.eval()
    W, tot, n = model.context(), collections.Counter(), collections.Counter()
    lens = np.array([len(e[key]) + len(e["ans"]) for e in exs])
    for bi in token_batches(lens, a.student_tokens, a.student_bs):
        batch = [exs[i] for i in bi]
        logits, gold = student_batch(model, batch, W, dev, key)
        nll = F.cross_entropy(logits, gold, reduction="none").cpu().numpy()
        r = 0
        for e in batch:
            k = len(e["ans"])
            tot[e["task"]] += float(nll[r:r + k].sum()); n[e["task"]] += k
            r += k
    return {t: tot[t] / n[t] for t in TASKS if n[t]}


@torch.no_grad()
def student_outputs(model, ex, dev, a, tok, key="s_prompt"):
    model.eval()
    W = model.context()
    outs = [dict() for _ in ex]
    lens = np.array([len(e[key]) + len(e["ans"]) for e in ex])
    for bi in token_batches(lens, a.student_tokens, a.student_bs):
        logits, gold = student_batch(model, [ex[i] for i in bi], W, dev, key)
        lp = torch.log_softmax(logits, -1)
        nll = (-lp.gather(1, gold[:, None])[:, 0]).cpu().numpy()
        r = 0
        for i in bi:
            n = len(ex[i]["ans"])
            outs[i]["nll"] = nll[r:r + n]
            if ex[i]["cand"]:
                outs[i]["choice"] = int(lp[r, ex[i]["cand"]].argmax())
            r += n
    end = tok.convert_tokens_to_ids("<|im_end|>")
    sq = [i for i, e in enumerate(ex) if e["task"] == "squad"]
    sq_len = np.array([len(ex[i][key]) for i in sq])
    for bj in token_batches(sq_len, a.student_tokens, a.student_bs):
        bi = [sq[j] for j in bj]
        ids, mask = pad([ex[i][key] for i in bi], 0)
        feats, h = model.features(ids.to(dev), mask.to(dev), W)
        f = feats[torch.arange(len(bi), device=dev), mask.sum(1).to(dev) - 1]
        gen, done = [[] for _ in bi], torch.zeros(len(bi), dtype=torch.bool, device=dev)
        for _ in range(a.max_answer_tokens):
            nxt = model.logits(f).argmax(-1)
            for k in range(len(bi)):
                if not done[k] and nxt[k].item() != end:
                    gen[k].append(nxt[k].item())
            done |= nxt == end
            if done.all():
                break
            h, f = model.step(h, nxt, W)
        for i, g in zip(bi, gen):
            outs[i]["gen"] = tok.decode(g, skip_special_tokens=True).strip()
    return outs


# ============================================================================ metrics + report
def squad_norm(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def squad_f1(pred, gold):
    p, g = squad_norm(pred).split(), squad_norm(gold).split()
    common = sum((collections.Counter(p) & collections.Counter(g)).values())
    if not p or not g:
        return float(p == g)
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def task_metrics(ex, outs, ref=None):
    res = {}
    for task in TASKS:
        idx = [i for i, e in enumerate(ex) if e["task"] == task]
        if not idx:
            continue
        nll = np.concatenate([outs[i]["nll"] for i in idx])
        m = {"n": len(idx), "ppl": float(np.exp(nll.mean()))}
        if task == "squad":
            m["em"] = float(np.mean([max(squad_norm(outs[i]["gen"]) == squad_norm(g) for g in ex[i]["golds"])
                                     for i in idx]))
            m["f1"] = float(np.mean([max(squad_f1(outs[i]["gen"], g) for g in ex[i]["golds"]) for i in idx]))
            m["acc"] = m["em"]
            if ref:
                m["agree"] = float(np.mean([squad_norm(outs[i]["gen"]) == squad_norm(ref[i]["gen"]) for i in idx]))
        else:
            m["acc"] = float(np.mean([outs[i]["choice"] == ex[i]["gold_idx"] for i in idx]))
            if ref:
                m["agree"] = float(np.mean([outs[i]["choice"] == ref[i]["choice"] for i in idx]))
        res[task] = m
    res["macro_acc"] = float(np.mean([res[t]["acc"] for t in TASKS if t in res]))
    return res


def cmd_evaluate(a):
    dev = device()
    tok = load_tokenizer(a)
    ex = load_pickle(os.path.join(a.work, "examples_test.pkl"))
    t_out = load_pickle(os.path.join(a.work, "teacher_test_outputs.pkl"))
    rows = {f"Teacher {a.teacher_id.split('/')[-1]} + LoRA": task_metrics(ex, t_out)}
    for f in sorted(os.listdir(a.out)):
        if not (f.startswith("student_") and f.endswith(".pt")):
            continue
        ck = torch.load(os.path.join(a.out, f), map_location="cpu", weights_only=False)
        model = ARCH[ck["cfg"]["arch"]].from_checkpoint(ck).to(dev)
        npar = sum(p.numel() for p in model.parameters())
        key = prompt_key(ck["cfg"])
        if key not in ex[0]:
            raise SystemExit(f"{f} was trained with question-first prompts: run 'student-prompts' first")
        log(f"evaluating {f} ({npar / 1e6:.1f}M params, prompt {key})")
        rows[f"Student {ck['cfg']['tag']} ({npar / 1e6:.0f}M)"] = task_metrics(
            ex, student_outputs(model, ex, dev, a, tok, key), t_out)
    cols = [("squad", "em", "SQuAD EM"), ("squad", "f1", "SQuAD F1"), ("squad", "ppl", "SQuAD PPL"),
            ("sst2", "acc", "SST-2 Acc"), ("sst2", "ppl", "SST-2 PPL"),
            ("longbench", "acc", "LongBench Acc"), ("longbench", "ppl", "LongBench PPL")]
    n = {t: rows[next(iter(rows))].get(t, {}).get("n", 0) for t in TASKS}
    lines = [f"Held-out test sets: SQuAD val n={n['squad']:,} | SST-2 val n={n['sst2']:,} | "
             f"LongBench-v2 held-out n={n['longbench']:,} (chance 25%)",
             "Accuracy and EM/F1 in %, perplexity over gold answer tokens (same Qwen tokenizer for all models).", "",
             "| Model | " + " | ".join(c[2] for c in cols) + " | Macro Acc | Agreement w/ teacher |",
             "|---" * (len(cols) + 3) + "|"]
    for name, r in rows.items():
        cells = []
        for t, k, _ in cols:
            v = r.get(t, {}).get(k)
            cells.append("-" if v is None else (f"{v:.2f}" if k == "ppl" else f"{100 * v:.1f}"))
        ag = [r[t]["agree"] for t in TASKS if t in r and "agree" in r[t]]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {100 * r['macro_acc']:.1f} | "
                     + (f"{100 * np.mean(ag):.1f}" if ag else "-") + " |")
    report = "\n".join(lines)
    print("\n" + report + "\n")
    with open(os.path.join(a.out, "results.md"), "w") as f:
        f.write(report + "\n")
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(rows, f, indent=2)
    log("wrote", os.path.join(a.out, "results.md"), "and results.json")


# ============================================================================ cli
STAGES = {"prepare": cmd_prepare, "teacher-train": cmd_teacher_train, "teacher-label": cmd_teacher_label,
          "teacher-eval": cmd_teacher_eval, "student-prompts": cmd_student_prompts,
          "student-train": cmd_student_train, "evaluate": cmd_evaluate}
# the 'students' command: v2 prompts, then three students (overrides appended last, so they win), then evaluate
STUDENT_RUNS = [("student-prompts", []),
                ("student-train", ["--arch", "fly", "--wiring", "real", "--tag", "flybrain_full"]),
                ("student-train", ["--arch", "fly", "--wiring", "shuffled", "--tag", "shuffled_full"]),
                ("student-train", ["--arch", "gru", "--tag", "gru_v2"]),
                ("evaluate", [])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=list(STAGES) + ["all", "students"])
    g = ap.add_argument_group("paths")
    g.add_argument("--work", default="runs/mix", help="cache for examples, teacher labels, teacher outputs")
    g.add_argument("--out", default="output", help="final models and results")
    g.add_argument("--data-dir", default="data/flywire_783")
    g.add_argument("--connections-file", default="proofread_connections_783.feather")
    g = ap.add_argument_group("data")
    g.add_argument("--limit", type=int, default=0, help="examples per dataset split (0 = all; for smoke tests)")
    g.add_argument("--longbench-test-frac", type=float, default=0.5)
    g.add_argument("--teacher-max-len", type=int, default=8192, help="teacher training sequence budget")
    g.add_argument("--teacher-eval-max-len", type=int, default=32000, help="teacher test budget (Qwen2.5 native 32k)")
    g.add_argument("--student-max-len", type=int, default=512)
    g.add_argument("--max-answer-tokens", type=int, default=48)
    g = ap.add_argument_group("teacher")
    g.add_argument("--teacher-id", default="Qwen/Qwen2.5-32B-Instruct")
    g.add_argument("--no-4bit", action="store_true", help="bf16 instead of 4-bit QLoRA (small teachers / CPU)")
    g.add_argument("--lora-r", type=int, default=16)
    g.add_argument("--teacher-lr", type=float, default=1e-4)
    g.add_argument("--teacher-epochs", type=int, default=1)
    g.add_argument("--teacher-train-tokens", type=int, default=8192, help="padded tokens per micro-batch")
    g.add_argument("--teacher-eval-tokens", type=int, default=32768)
    g.add_argument("--teacher-max-bs", type=int, default=8)
    g.add_argument("--solo-len", type=int, default=2048, help="teacher sequences longer than this run unpadded, alone")
    g.add_argument("--accum", type=int, default=8)
    g.add_argument("--engine", choices=["vllm", "hf"], default="vllm",
                   help="teacher-label / teacher-eval backend (training always uses HF + PEFT)")
    g.add_argument("--vllm-quant", default="", help="'' = bf16 weights (65 GB); 'fp8' halves memory, ~1.5x faster")
    g.add_argument("--vllm-tp", type=int, default=1, help="tensor parallel GPUs (2 for an NVL pair)")
    g.add_argument("--vllm-mem", type=float, default=0.90, help="gpu_memory_utilization")
    g.add_argument("--vllm-batched-tokens", type=int, default=4096,
                   help="prefill chunk; prompt logprobs need a [chunk, 152k] fp32 buffer")
    g.add_argument("--topk", type=int, default=20, help="teacher next-token probabilities kept per answer token")
    g = ap.add_argument_group("student")
    g.add_argument("--arch", choices=list(ARCH), default="fly")
    g.add_argument("--tag", default="flybrain")
    g.add_argument("--wiring", choices=["real", "shuffled"], default="real")
    g.add_argument("--min-syn", type=int, default=5)
    g.add_argument("--brain", choices=["full", "central"], default="full",
                   help="full = all 139,248 FlyWire neurons; central = drop optic lobe / visual projection (v1)")
    g.add_argument("--input-sc", default="sensory,ascending,sensory_ascending")
    g.add_argument("--output-sc", default="descending")
    g.add_argument("--micro-steps", type=int, default=2)
    g.add_argument("--gamma-floor", type=float, default=0.8)
    g.add_argument("--tau-min", type=float, default=4.0)
    g.add_argument("--tau-max", type=float, default=2000.0)
    g.add_argument("--ckpt-tokens", type=int, default=8, help="tokens per gradient-checkpoint chunk")
    g.add_argument("--d-emb", type=int, default=256)
    g.add_argument("--gru-hidden", type=int, default=1024)
    g.add_argument("--T", type=float, default=2.0)
    g.add_argument("--alpha", type=float, default=0.7)
    g.add_argument("--student-lr", type=float, default=2e-3)
    g.add_argument("--student-epochs", type=int, default=2)
    g.add_argument("--student-bs", type=int, default=128)
    g.add_argument("--student-tokens", type=int, default=65536, help="padded tokens per student batch")
    g.add_argument("--val-n", type=int, default=2000)
    g.add_argument("--eval-every", type=int, default=250)
    g.add_argument("--prompt", choices=["qf", "orig"], default="qf",
                   help="qf = question before passage (needs the student-prompts stage); orig = v1 prompts")
    g.add_argument("--emb-init", choices=["qwen", "random"], default="qwen",
                   help="start word embeddings from the teacher's (PCA to --d-emb dims)")
    g.add_argument("--no-balance", action="store_true", help="disable per-task loss balancing")
    g.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    if a.cmd in ("teacher-train", "student-train", "evaluate") or (a.cmd.startswith("teacher") and a.engine == "hf"):
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # before first CUDA use
    os.makedirs(a.work, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    if a.cmd not in ("all", "students"):
        log(f"===== {a.cmd} =====")
        STAGES[a.cmd](a)
        return
    import subprocess
    import sys
    pos = sys.argv.index(a.cmd)
    rest = sys.argv[1:pos] + sys.argv[pos + 1:]
    runs = [(s, []) for s in STAGES] if a.cmd == "all" else STUDENT_RUNS
    for s, extra in runs:   # one process per stage: GPU memory is fully released in between
        log(f"===== {s} {' '.join(extra)} =====")
        subprocess.run([sys.executable, os.path.abspath(__file__), s] + rest + extra, check=True)


if __name__ == "__main__":
    main()
