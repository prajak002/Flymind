#!/usr/bin/env python3
"""Multi-agent conversations for the FlyBrain students (docs/DISTILL_SPEC.md, corpus M0).

teacher_generate.py has one teacher call write both sides of a chat, so the "assistant" lines are written by a model
that already knows the topic, the mood and what the person will say next. Here three agents take turns, all played
by the same teacher model under different instructions:
  person    has a persona (who they are, how they type), a situation, a mood and a topic; writes one message at a time
  FlyBrain  sees only the messages so far, exactly what the student will see on the watch; writes one reply
  judge     reads each (message, reply) pair afterwards; a chat is kept only if every reply is judged on-topic
            (P(yes) of at least --judge-min, 0.75)
Seed i of a language fixes the persona, topic, situation, mood and number of turns (2 to 8, ending on FlyBrain).
Kept chats also pass the filters of teacher_generate.check (length, script, language, repeats, identity, duplicates),
and a message cut off by the token limit drops its chat. The judge is a model, not a person, and it is the same
model that wrote the chat.

    python scripts/teacher_agents.py generate --model sarvamai/sarvam-m --lang hing --bytes 4e7 --out B/M0 [--engine vllm]
    python scripts/teacher_generate.py assemble --dir B/M0 --mix hing=.6,hi=.4 --target-bytes 6e7
    python scripts/teacher_agents.py selftest
Appends to <out>/<lang>.jsonl in the format of teacher_generate.py (plus "persona"), resumes from the last seed,
counts per filter in <out>/<lang>.json.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from distill_common import read_jsonl, turn_script_ok
from teacher_generate import JUDGE, LANG_RULE, MAX_BYTES, NAME, TOPICS, check, encode, seed_of

WHO = ["a college student living in a hostel", "a school student in class 10", "a school teacher", "a shopkeeper",
       "an office worker in an IT company", "a homemaker", "a retired grandfather", "a grandmother", "a delivery rider",
       "a nurse who works night shifts", "a farmer", "a cab driver", "a young mother", "a young father", "a bank clerk",
       "a tailor", "a cricket-mad teenager", "someone preparing for government exams", "a small-town doctor",
       "a newly married person", "an engineer who just moved to a new city", "a street-food seller", "a gym trainer",
       "a call-centre worker", "a college lecturer", "a bus conductor", "an electrician", "a beautician",
       "someone looking for a job", "a person who lives alone"]
STYLE = ["types very short messages", "uses casual slang", "is polite and a little formal", "asks a lot of questions",
         "complains a bit but good-naturedly", "jokes around", "types without punctuation", "is shy and says little",
         "is chatty and shares details", "gets to the point quickly", "is a bit dramatic", "is thoughtful and calm"]
MORE_TOPICS = ["a power cut or the internet being down", "shopping and prices going up", "a neighbour", "a pet or a stray animal",
               "the phone battery or the phone acting up", "an exam result or a deadline", "a boss, a teacher or a colleague",
               "money being tight this month", "a wedding in the family", "a childhood memory", "a hobby", "the gym, yoga or a walk",
               "a small daily win", "a small daily annoyance", "missing home or someone", "a TV serial or a web series",
               "a song stuck in the head", "the traffic or the crowd today", "what to cook tonight", "street food cravings",
               "the heat, the rain or the cold", "a cricket match", "a plan that got cancelled", "a new thing bought recently",
               "cleaning or chores at home", "children and their mischief", "parents and their advice", "a dream from last night",
               "feeling lazy", "feeling proud of something", "feeling nervous before something", "feeling lonely",
               "a compliment or a scolding received", "a village or home town", "a journey by train or bus", "a doctor's visit",
               "gossip from the neighbourhood or office", "asking for a joke or a fun fact", "asking what the assistant can do",
               "asking the time, the day or a small reminder", "teasing the assistant", "a birthday", "a fast or a puja at home",
               "tomorrow's to-do list", "a phone call with a relative", "a small kindness someone did"]
PERSON = ("You are playing a person who is chatting with {name}, a small offline assistant on their watch. You are "
          "{who}; you {style}. Right now: {situation}; you feel {mood}. You want to chat about: {topic}. {rule} "
          "Write only your next message to {name}: one or two short sentences, at most 25 words, with no name label, "
          "no quotation marks and no emoji. Stay the person: react to what {name} said, say things about your own day, and never "
          "offer help or speak as the assistant. Do not start your messages with the name {name}.")
BRAIN = ("You are {name}, a small offline assistant that lives on a watch: warm, brief, a little playful. You never "
         "say you are human and never name any other AI or company. If asked, your name is {name}. {rule} Reply to the person's last message in one "
         "or two short sentences, at most 25 words. Write only the reply, with no name label, no quotation marks and no emoji.")
START = "(The chat starts now. Write your first message.)"
# the benchmark's judge question (teacher_generate.JUDGE) with the answer pinned to English: asked about a Hindi chat,
# the teacher otherwise often starts its answer "Ji haan" / "Haan", which the yes / no read cannot count
JUDGE_M0 = JUDGE + " Answer in English with exactly one word: yes or no."
LABEL = re.compile(r"^\s*(p|a|person|user|assistant|flybrain|" + NAME.lower() + r")\s*[:：-]\s*", re.I)
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")
TURNS = {"hi": (2, 4, 4, 6), None: (2, 4, 4, 6, 6, 8)}       # Devanagari is 3 bytes a character: shorter chats fit the window


def agent_seed(lang, i):
    s = seed_of(lang, i)
    r = random.Random(f"agents|{lang}|{i}")
    s.update(who=r.choice(WHO), style=r.choice(STYLE), turns=r.choice(TURNS.get(lang, TURNS[None])),
             topic=r.choice(TOPICS + MORE_TOPICS))
    return s


def messages(seed, turns):
    """The chat as the agent whose turn it is sees it. turns = [(bot, text)]; the person speaks on even turns."""
    rule = LANG_RULE[seed["lang"]]
    if len(turns) % 2 == 0:                                              # person's turn: FlyBrain's lines are its "user"
        msgs = [dict(role="system", content=PERSON.format(name=NAME, rule=rule, **{k: seed[k] for k in ("who", "style", "situation", "mood", "topic")})),
                dict(role="user", content=START)]
        return msgs + [dict(role="user" if bot else "assistant", content=t) for bot, t in turns]
    return [dict(role="system", content=BRAIN.format(name=NAME, rule=rule))] + \
           [dict(role="assistant" if bot else "user", content=t) for bot, t in turns]


def clean(text):
    """One message from what the agent wrote: the first non-empty line, without a name label or wrapping quotes."""
    for line in text.split("\n"):
        line = " ".join(line.split())
        if line:
            line = " ".join(EMOJI.sub("", LABEL.sub("", line)).split())
            if len(line) >= 2 and line[0] in "\"'“‘" and line[-1] in "\"'”’":
                line = line[1:-1].strip()
            if sum(line.count(q) for q in '"“”') == 1:                    # a quote opened or closed and never matched
                line = re.sub('["“”]', "", line).strip()
            return line
    return ""


def turn_ok(text, lang):
    return 2 <= len(text.encode("utf-8")) <= MAX_BYTES.get(lang, 160) and turn_script_ok(text, lang)


class HFEngine:
    """transformers generate, padded batches. Simple and slow: every round pays for the whole chat again."""

    def __init__(self, a):
        import torch
        from teacher_prune import load_teacher
        self.torch, self.a = torch, a
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        if a.smoke_4bit:             # pipeline check beside other jobs: 4-bit weights, not the teacher that writes M0
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            self.tok = AutoTokenizer.from_pretrained(a.model)
            self.model = AutoModelForCausalLM.from_pretrained(a.model, device_map={"": 0}, quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
        else:
            self.tok, self.model = load_teacher(a.model, self.dev)
        if a.gpu_share and self.dev == "cuda":                          # fail here, not in the job sharing the GPU
            torch.cuda.set_per_process_memory_fraction(a.gpu_share)
        tok = self.tok
        tok.padding_side = "left"
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.eot = tok.convert_tokens_to_ids("<|eot_id|>")
        if self.eot in (None, tok.unk_token_id):
            self.eot = tok.eos_token_id

    def _batches(self, prompts):
        torch = self.torch
        for i in range(0, len(prompts), self.a.hf_batch):
            enc = prompts[i:i + self.a.hf_batch]
            T = max(map(len, enc))
            yield (torch.tensor([[self.pad] * (T - len(e)) + e for e in enc], device=self.dev),
                   torch.tensor([[0] * (T - len(e)) + [1] * len(e) for e in enc], device=self.dev), T)

    def write(self, prompts, max_new, seed):
        """prompts: token id lists -> [(text, ended before the token limit, new tokens)]."""
        a, out = self.a, []
        self.torch.manual_seed(seed)
        for ids, att, T in self._batches(prompts):
            with self.torch.no_grad():
                gen = self.model.generate(input_ids=ids, attention_mask=att, do_sample=True, temperature=a.temperature, top_p=a.top_p,
                                          max_new_tokens=max_new, eos_token_id=self.eot, pad_token_id=self.pad, use_cache=True)
            new = gen[:, T:]
            stop = (new == self.eot) | (new == self.pad)
            out += list(zip(self.tok.batch_decode(new, skip_special_tokens=True), stop.any(1).tolist(), (~stop).sum(1).tolist()))
        return out

    def yes_no(self, prompts, yes, no):
        """P(yes) / (P(yes) + P(no)) for the next token of every prompt."""
        out = []
        for ids, att, T in self._batches(prompts):
            with self.torch.no_grad():
                p = self.model(input_ids=ids, attention_mask=att).logits[:, -1].float().softmax(-1)
            out += [y / max(1e-9, y + n) for y, n in zip(p[:, yes].sum(1).tolist(), p[:, no].sum(1).tolist())]
        return out


class VLLMEngine:
    """vLLM: continuous batching and a prefix cache, so a round mostly pays for its new tokens."""

    def __init__(self, a):
        from vllm import LLM
        self.a = a
        self.llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=a.gpu_share or 0.9, max_model_len=2048,
                       enable_prefix_caching=True, seed=0, max_num_seqs=a.vllm_seqs)
        from transformers import AutoTokenizer                          # not llm.get_tokenizer(): the prompts must be the
        self.tok = AutoTokenizer.from_pretrained(a.model)               # same token ids as under the transformers engine

    def write(self, prompts, max_new, seed):
        from vllm import SamplingParams
        a = self.a
        sp = SamplingParams(temperature=a.temperature, top_p=a.top_p, max_tokens=max_new)   # no per-request seeds: they
                                                                         # make vLLM sample one request at a time
        res = self.llm.generate([dict(prompt_token_ids=p) for p in prompts], sp, use_tqdm=False)
        return [(r.outputs[0].text, r.outputs[0].finish_reason != "length", len(r.outputs[0].token_ids)) for r in res]

    def yes_no(self, prompts, yes, no):
        import math
        from vllm import SamplingParams
        res = self.llm.generate([dict(prompt_token_ids=p) for p in prompts],
                                SamplingParams(temperature=0.0, max_tokens=1, logprobs=20), use_tqdm=False)
        out = []
        for r in res:
            lp = r.outputs[0].logprobs[0] if r.outputs[0].logprobs else {}
            y = sum(math.exp(lp[t].logprob) for t in yes if t in lp)
            n = sum(math.exp(lp[t].logprob) for t in no if t in lp)
            out.append(y / (y + n) if y + n > 0.05 else 0.0)             # the judge sometimes starts "Ji haan": compare
                                                                         # yes with no, as the transformers engine does
            if os.environ.get("M0_DEBUG") and len(out) <= 6:
                print("JUDGE", repr(r.outputs[0].text), r.outputs[0].finish_reason, len(r.prompt_token_ids or ()), y, n,
                      [(k, round(math.exp(v.logprob), 3), v.decoded_token) for k, v in list(lp.items())[:6]], flush=True)
        return out


def cmd_generate(a):
    eng = VLLMEngine(a) if a.engine == "vllm" else HFEngine(a)
    tok = eng.tok
    os.makedirs(a.out, exist_ok=True)
    out_f, stat_f = os.path.join(a.out, f"{a.lang}.jsonl"), os.path.join(a.out, f"{a.lang}.json")
    st = dict(model=a.model, lang=a.lang, agents="person, FlyBrain, judge (one model, three instructions)", engine=a.engine,
              judge_min=a.judge_min, seeds=0, kept=0, bytes=0, seconds=0.0, new_tokens=0,
              dropped=dict(format=0, cut_off=0, length=0, script=0, language=0, repeat=0, identity=0, judge=0, duplicate=0))
    seen = set()
    if os.path.exists(stat_f):
        st = json.load(open(stat_f))
        for r in read_jsonl(out_f):
            seen.add(hashlib.sha1(encode([tuple(t) for t in r["turns"]])).digest())
    words = {}                                                       # every token that reads "yes" / "no": with or without
    for i in range(len(tok)):                                        # a leading space, any capitals (engines differ here)
        w = tok.decode([i]).strip().lower()
        if w in ("yes", "no"):
            words.setdefault(w, []).append(i)
    yes, no = words["yes"], words["no"]
    chat = lambda msgs: tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False),
                            add_special_tokens=False)["input_ids"]
    max_new = a.max_new or (96 if a.lang == "hi" else 64)
    f = open(out_f, "a", encoding="utf-8")
    rej = open(os.path.join(a.out, f"{a.lang}_judge_rejects.jsonl"), "a", encoding="utf-8")
    n_batch = 0
    while st["bytes"] < a.bytes and st["seeds"] < a.max_seeds:
        t0 = time.time()
        seeds = [agent_seed(a.lang, st["seeds"] + j) for j in range(a.batch)]
        convs = [dict(seed=s, turns=[], why="") for s in seeds]
        for r in range(max(s["turns"] for s in seeds)):                 # round r: even = person, odd = FlyBrain
            live = [c for c in convs if not c["why"] and c["seed"]["turns"] > r]
            if not live:
                break
            wrote = eng.write([chat(messages(c["seed"], c["turns"])) for c in live], max_new, st["seeds"] * 16 + r)
            for c, (text, end, n_new) in zip(live, wrote):
                st["new_tokens"] += n_new
                t = clean(text)
                if not t:
                    c["why"] = "format"
                elif not end and "\n" not in text.strip():              # ran into the token limit inside the message
                    c["why"] = "cut_off"
                elif not turn_ok(t, a.lang):
                    c["why"] = "length" if not 2 <= len(t.encode("utf-8")) <= MAX_BYTES.get(a.lang, 160) else "script"
                else:
                    c["turns"].append((r % 2 == 1, t))
        good = []
        for c in convs:
            c["why"] = c["why"] or check(c["turns"], a.lang)
            if not c["why"]:
                good.append(c)
        pairs = [(c, c["turns"][j][1], c["turns"][j + 1][1]) for c in good for j in range(0, len(c["turns"]), 2)]
        scores = eng.yes_no([chat([dict(role="user", content=JUDGE_M0.format(m=m, r=rep))]) for _, m, rep in pairs], yes, no)
        for (c, _, _), p in zip(pairs, scores):                          # the judge: one next-token read per reply
            c["judge"] = min(c.get("judge", 1.0), p)
            if p < a.judge_min:
                c["why"] = "judge"
        for c in convs:
            s, why = c["seed"], c["why"]
            if not why:
                e = encode(c["turns"])
                h = hashlib.sha1(e).digest()
                if h in seen:
                    why = "duplicate"
                else:
                    seen.add(h); st["kept"] += 1; st["bytes"] += len(e)
                    f.write(json.dumps(dict(i=s["i"], topic=s["topic"], mood=s["mood"], situation=s["situation"],
                                            persona=f"{s['who']}; {s['style']}", judge=round(c["judge"], 3),
                                            turns=[[int(b), t] for b, t in c["turns"]]), ensure_ascii=False) + "\n")
            if why:
                st["dropped"][why] += 1
                if why == "judge" and st["dropped"]["judge"] <= 2000:   # the first judge rejects, to read what it drops
                    rej.write(json.dumps(dict(i=s["i"], topic=s["topic"], judge=round(c["judge"], 3),
                                              turns=[[int(b), t] for b, t in c["turns"]]), ensure_ascii=False) + "\n")
        rej.flush()
        st["seeds"] += a.batch; st["seconds"] += time.time() - t0
        f.flush()
        json.dump(st, open(stat_f + ".tmp", "w"), indent=1); os.replace(stat_f + ".tmp", stat_f)
        n_batch += 1
        if n_batch == 1 or n_batch % a.log_every == 0:
            print(f"{a.lang}: seeds {st['seeds']:,} kept {st['kept']:,} ({100 * st['kept'] / st['seeds']:.1f}%) "
                  f"{st['bytes'] / 1e6:.2f} MB of {a.bytes / 1e6:.0f}; {st['bytes'] / st['seconds'] * 3600 / 1e6:.2f} MB/h; "
                  f"dropped {st['dropped']}", flush=True)
    print(f"done {a.lang}: {json.dumps(st)}", flush=True)


def selftest():
    s = agent_seed("hing", 3)
    assert s == agent_seed("hing", 3) and s["turns"] % 2 == 0 and s["who"] in WHO
    assert clean('  "Arre yaar, aaj bahut thak gaya."  \nA: kya hua?') == "Arre yaar, aaj bahut thak gaya."
    assert clean("अच्छा है! आराम करो। 😴") == "अच्छा है! आराम करो।"
    assert clean('"Thoda rest lo, music sun lo.') == "Thoda rest lo, music sun lo."
    assert clean("FlyBrain: chai pi lo!") == "chai pi lo!" and clean("P: haan") == "haan" and clean("\n\n") == ""
    m = messages(s, [])
    assert [x["role"] for x in m] == ["system", "user"] and s["who"] in m[0]["content"]
    m = messages(s, [(False, "hi"), (True, "hello ji")])
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"] and m[2]["content"] == "hi"
    m = messages(s, [(False, "hi")])
    assert [x["role"] for x in m] == ["system", "user"] and s["who"] not in m[0]["content"], "FlyBrain must not see the persona"
    assert turn_ok("kya haal hai?", "hing") and not turn_ok("क्या हाल है?", "hing") and turn_ok("क्या हाल है?", "hi")
    assert all(agent_seed("hi", i)["turns"] <= 6 for i in range(200))
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("generate", "selftest"))
    ap.add_argument("--model", default="sarvamai/sarvam-m")
    ap.add_argument("--out"); ap.add_argument("--lang", default="hing"); ap.add_argument("--bytes", type=float, default=4e7)
    ap.add_argument("--engine", choices=("hf", "vllm"), default="hf"); ap.add_argument("--hf-batch", type=int, default=256)
    ap.add_argument("--log-every", type=int, default=10); ap.add_argument("--vllm-seqs", type=int, default=768)
    ap.add_argument("--batch", type=int, default=256); ap.add_argument("--max-new", type=int, default=0)
    ap.add_argument("--max-seeds", type=int, default=10 ** 8); ap.add_argument("--smoke-4bit", type=int, default=0)
    ap.add_argument("--judge-min", type=float, default=0.75, help="a chat is kept if the judge's P(yes) is at least this for every reply")
    ap.add_argument("--gpu-share", type=float, default=0.0, help="cap on this process's share of the GPU memory")
    ap.add_argument("--temperature", type=float, default=0.8); ap.add_argument("--top-p", type=float, default=0.95)
    a = ap.parse_args()
    cmd_generate(a) if a.cmd == "generate" else selftest()


if __name__ == "__main__":
    main()
