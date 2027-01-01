#!/usr/bin/env python3
"""Stage B of docs/DISTILL_SPEC.md: the teacher writes the small-talk conversations the FlyBrain students train on.

    python scripts/teacher_generate.py generate --model <T0 or Tc> --sets S --lang hing --bytes 9e7 --out B/D0
    python scripts/teacher_generate.py assemble --dir B/D0 --target-bytes 2e8
    python scripts/teacher_generate.py judge    --model <T0> --replies run/replies.jsonl
    python scripts/teacher_generate.py selftest       # parser and filters, no model

generate  Seed i of a language fixes (topic, mood, number of turns, a real opening line from openings_<lang>.txt) and
          the sampling noise of its batch, so two teachers given the same seeds differ only in what they write.
          The teacher continues "P: <opening>\\nA:" under a system prompt that fixes the language and the format.
          Kept if: 2 to 6 turns alternating P / A and ending on A, every turn 2..160 bytes and in the right script, the
          conversation's language is the asked one, no turn repeated, no word 4-gram used 3 times, the assistant does
          not name another AI, and it is not an exact duplicate. Appends to <out>/<lang>.jsonl (resumes from the last
          seed) until --bytes of kept conversation bytes; counts per filter go to <out>/<lang>.json.
assemble  train.bin in the dialogue byte format (0x01 person, 0x02 brain, 0x03 end) at the byte mix of --mix,
          valid_<lang>.bin (1% of conversations, by hash) and read_200.txt (200 conversations set aside for the user
          to read before any training; they are not in train.bin).
judge     T0 as judge (a model judge, not a person): for each {message, reply} it answers whether the reply is on-topic;
          the score is the share with P(yes) > P(no).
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
from distill_common import header, lang_of, read_jsonl, turn_script_ok

TOPICS = ["greeting and saying hello", "the assistant's name and what it is", "asking how the other is doing",
          "feeling happy about something small", "feeling tired or low", "feeling bored", "feeling stressed about work or studies",
          "food and what to eat", "tea, coffee and snacks", "family at home", "friends", "the weather today",
          "plans for today or the weekend", "sleep and waking up", "a small favour or simple help", "saying thanks",
          "saying goodbye or good night", "music, films or cricket", "travel and commuting", "health and taking rest",
          "a festival or a celebration", "something funny that happened"]
SITUATIONS = ["early in the morning", "late at night", "during a lunch break", "on the way home", "on a rainy day",
              "on a very hot afternoon", "on a cold morning", "on a Sunday", "on a Monday morning", "just after waking up",
              "just before going to sleep", "while waiting for a bus or a train", "stuck in traffic", "after a long day at work",
              "the evening before an exam", "while cooking", "just after eating", "while the power is out", "at a relative's house",
              "after a workout or a walk", "while feeling a little unwell", "on a holiday", "after an argument with someone",
              "after some good news", "while procrastinating", "with nothing to do", "while getting ready to go out",
              "at the office or in class", "at home alone", "with guests coming over"]
MOODS = ["cheerful", "tired", "bored", "excited", "a little sad", "relaxed", "stressed", "curious", "playful", "neutral"]
LANG_RULE = {
    "hing": "Write in Hinglish: Hindi written in Latin letters the way people type on WhatsApp, with everyday English "
            "words mixed in. Do not use Devanagari.",
    "hi": "Write in Hindi in Devanagari script. Everyday English words may appear the way people naturally use them.",
    "en": "Write in simple, casual English as it is spoken in India.",
}
MAX_BYTES = {"hi": 400}      # per turn; Devanagari is 3 bytes a character, so 160 bytes cut Hindi at about 50 characters
NAME = "FlyBrain"
SYSTEM = ("You write short, natural everyday chats between a person (P) and a friendly assistant called {name} (A). "
          "{name} is a small offline assistant that lives on a watch: warm, brief, a little playful. It never says it is "
          "human and never names any other AI or company. {rule} Format: every line starts with 'P: ' or 'A: ', lines "
          "alternate, the chat starts with P and ends with A. Each line is one or two short sentences, at most 25 words. "
          "A answers what P just said. Write only the chat, nothing before or after it.")
U, B, END = b"\x01", b"\x02", b"\x03"
OTHER_AI = re.compile(r"\b(llama|meta ai|openai|chatgpt|gpt|gemini|language model|ai model|artificial intelligence model)\b", re.I)
LINE = re.compile(r"^\s*(P|A)\s*[:：]\s*(.+?)\s*$")


def seed_of(lang, i, openings=None):
    """openings=None: the teacher writes the person's first line itself, on the topic (the default since 2026-12-31)."""
    r = random.Random(f"{lang}|{i}")
    s = dict(i=i, lang=lang, topic=r.choice(TOPICS), mood=r.choice(MOODS), turns=r.choice((2, 2, 4, 4, 4, 6)))
    if openings:
        s["opening"] = openings[r.randrange(len(openings))]
    else:
        s["situation"] = r.choice(SITUATIONS)
    return s


def prompt(seed, tok=None):
    """tok=None or a Llama-3 tokenizer: the Llama-3 chat format; any other tokenizer: its own chat template."""
    if seed.get("opening"):
        user = (f"Topic: {seed['topic']}. Mood of the person: {seed['mood']}. Number of lines: {seed['turns']}. "
                f"The chat starts with the line below; continue it.")
        start = f"P: {seed['opening']}\nA:"
    else:
        user = (f"Topic: {seed['topic']}. Situation: {seed['situation']}. Mood of the person: {seed['mood']}. "
                f"Number of lines: {seed['turns']}. P's first line is about the topic, the way a real person would type it.")
        start = "P:"
    system = SYSTEM.format(name=NAME, rule=LANG_RULE[seed["lang"]])
    if tok is None or tok.convert_tokens_to_ids("<|eot_id|>") not in (None, tok.unk_token_id):
        return ("<|begin_of_text|>" + header("system") + system + "<|eot_id|>" + header("user") + user + "<|eot_id|>"
                + header("assistant") + start)
    return tok.apply_chat_template([dict(role="system", content=system), dict(role="user", content=user)],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False) + start


def parse(seed, generated):
    """Turns [(bot, text)] from the opening (if the seed has one) and the generated text, or (None, reason)."""
    turns = [(False, seed["opening"])] if seed.get("opening") else []
    for k, raw in enumerate((("A:" if turns else "P:") + generated).split("\n")):
        if not raw.strip():
            continue
        m = LINE.match(raw)
        if not m:
            break
        bot = m.group(1) == "A"
        if bot == (turns[-1][0] if turns else True):
            break
        turns.append((bot, " ".join(m.group(2).split())))
        if len(turns) == seed["turns"]:
            break
    if turns and not turns[-1][0]:
        turns.pop()
    return (turns, "") if len(turns) >= 2 else (None, "format")


def check(turns, lang):
    """'' if the conversation passes the filters, else the name of the filter that dropped it."""
    texts = [t for _, t in turns]
    if any(not (2 <= len(t.encode("utf-8")) <= MAX_BYTES.get(lang, 160)) for t in texts):
        return "length"
    if any(not turn_script_ok(t, lang) for t in texts):
        return "script"
    if lang_of(" ".join(texts)) != lang:
        return "language"
    low = [t.lower() for t in texts]
    if len(set(low)) < len(low):
        return "repeat"
    words = " ".join(low).split()
    grams = {}
    for j in range(len(words) - 3):
        g = tuple(words[j:j + 4]); grams[g] = grams.get(g, 0) + 1
    if grams and max(grams.values()) >= 3:
        return "repeat"
    if any(OTHER_AI.search(t) for b, t in turns if b):
        return "identity"
    return ""


def encode(turns):
    return b"".join((B if bot else U) + t.encode("utf-8") for bot, t in turns) + END


def cmd_generate(a):
    import torch
    from teacher_prune import load_teacher
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = load_teacher(a.model, dev)                            # a hub id or a folder written by teacher_prune.py
    generate(a, tok, model, dev)


def generate(a, tok, model, dev, st=None, seen=None):
    """The generation loop on a loaded model (also called by teacher_prune.py with a pruned model still in memory)."""
    import torch
    os.makedirs(a.out, exist_ok=True)
    out_f, stat_f = os.path.join(a.out, f"{a.lang}.jsonl"), os.path.join(a.out, f"{a.lang}.json")
    openings = None
    if a.opening == "real":
        openings = [l.strip() for l in open(os.path.join(a.sets, f"openings_{a.lang}.txt"), encoding="utf-8") if l.strip()]
    if st is None:
        st = dict(model=a.model, lang=a.lang, openings=len(openings or ()), seeds=0, kept=0, bytes=0, seconds=0.0, new_tokens=0,
                  dropped=dict(format=0, length=0, script=0, language=0, repeat=0, identity=0, duplicate=0))
        seen = set()
        if os.path.exists(stat_f):
            st = json.load(open(stat_f))
            for r in read_jsonl(out_f):
                seen.add(hashlib.sha1(encode([tuple(t) for t in r["turns"]])).digest())
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|eot_id|>")
    if pad in (None, tok.unk_token_id):
        pad = tok.eos_token_id
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    if eot in (None, tok.unk_token_id):
        eot = tok.eos_token_id
    f = open(out_f, "a", encoding="utf-8")
    while st["bytes"] < a.bytes and st["seeds"] < a.max_seeds:
        t0 = time.time()
        seeds = [seed_of(a.lang, st["seeds"] + j, openings) for j in range(a.batch)]
        torch.manual_seed(st["seeds"])                                 # same noise for every teacher on this batch
        done = []
        for turns in sorted({s["turns"] for s in seeds}):              # one generate call per length: short chats stop early
            grp = [s for s in seeds if s["turns"] == turns]
            enc = [tok(prompt(s, tok), add_special_tokens=False)["input_ids"] for s in grp]
            T = max(map(len, enc))
            ids = torch.tensor([[pad] * (T - len(e)) + e for e in enc], device=dev)
            att = torch.tensor([[0] * (T - len(e)) + [1] * len(e) for e in enc], device=dev)
            with torch.no_grad():
                gen = model.generate(input_ids=ids, attention_mask=att, do_sample=True, temperature=a.temperature, top_p=a.top_p,
                                     max_new_tokens=min(a.max_new, 20 + 36 * turns), eos_token_id=eot, pad_token_id=pad,
                                     use_cache=True)                   # some configs ship use_cache=False
            new = gen[:, T:]
            st["new_tokens"] += int((new != pad).sum())
            done += list(zip(grp, tok.batch_decode(new, skip_special_tokens=True)))
        for s, text in done:
            turns, why = parse(s, text)
            why = why or check(turns, a.lang)
            if not why:
                e = encode(turns)
                h = hashlib.sha1(e).digest()
                if h in seen:
                    why = "duplicate"
                else:
                    seen.add(h); st["kept"] += 1; st["bytes"] += len(e)
                    f.write(json.dumps(dict(i=s["i"], topic=s["topic"], mood=s["mood"], situation=s.get("situation", ""), turns=[[int(b), t] for b, t in turns]),
                                       ensure_ascii=False) + "\n")
            if why:
                st["dropped"][why] += 1
        st["seeds"] += a.batch; st["seconds"] += time.time() - t0
        f.flush()
        json.dump(st, open(stat_f + ".tmp", "w"), indent=1); os.replace(stat_f + ".tmp", stat_f)
        if (st["seeds"] // a.batch) % 20 == 0:
            print(f"{a.lang}: seeds {st['seeds']:,} kept {st['kept']:,} ({100 * st['kept'] / st['seeds']:.1f}%) "
                  f"{st['bytes'] / 1e6:.1f} MB of {a.bytes / 1e6:.0f}; {st['new_tokens'] / st['seconds']:.0f} new tokens/s; "
                  f"dropped {st['dropped']}", flush=True)
    print(f"done {a.lang}: {json.dumps(st)}", flush=True)


def cmd_assemble(a):
    mix = {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
    rnd = random.Random(0)
    train, read, info = [], [], {}
    for lang, share in mix.items():
        rows = read_jsonl(os.path.join(a.dir, f"{lang}.jsonl"))
        rows.sort(key=lambda r: r["i"])
        hold = rows[:: max(1, len(rows) // (round(200 * share) + 1))][: round(200 * share)] if a.read else []
        held = {r["i"] for r in hold}
        read += [(lang, r) for r in hold]
        budget, got, tr, va = share * a.target_bytes, 0, [], []
        for r in rows:
            if r["i"] in held:
                continue
            e = encode([tuple(t) for t in r["turns"]])
            if int.from_bytes(hashlib.sha1(e).digest()[:4], "big") % 100 == 0:
                va.append(e); continue
            if got < budget:
                tr.append(e); got += len(e)
        train += tr
        open(os.path.join(a.dir, f"valid_{lang}.bin"), "wb").write(b"".join(va))
        info[lang] = dict(conversations=len(rows), train_conversations=len(tr), train_bytes=got, wanted_bytes=budget,
                          valid_conversations=len(va), read=len(hold))
    rnd.shuffle(train)
    tb = b"".join(train)
    open(os.path.join(a.dir, "train.bin"), "wb").write(tb)
    open(os.path.join(a.dir, "valid.bin"), "wb").write(b"".join(open(os.path.join(a.dir, f"valid_{l}.bin"), "rb").read() for l in mix))
    for l in info:
        info[l]["train_share"] = info[l]["train_bytes"] / max(1, len(tb))
    with open(os.path.join(a.dir, "read_200.txt"), "w", encoding="utf-8") as f:
        for n, (lang, r) in enumerate(read):
            f.write(f"--- {n + 1} [{lang}] topic: {r['topic']}; mood: {r['mood']}\n")
            f.write("".join(("  FlyBrain: " if b else "  Person:   ") + t + "\n" for b, t in r["turns"]) + "\n")
    json.dump(dict(format="0x01 person, 0x02 brain, 0x03 end of conversation", train_bytes=len(tb), written_by="teacher model",
                   sets=info), open(os.path.join(a.dir, "corpus.json"), "w"), indent=1)
    print(json.dumps(info, indent=1)); print(f"train.bin {len(tb) / 1e6:.1f} MB; read_200.txt {len(read)} conversations")


JUDGE = ("You check a chat assistant's reply. Message from a person:\n{m}\n\nReply from the assistant:\n{r}\n\n"
         "Is the reply a sensible, on-topic answer to the message (in any of Hindi, Hinglish or English)? Answer yes or no.")


def cmd_judge(a):
    import torch
    from teacher_prune import load_teacher
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = load_teacher(a.model, dev)
    yes = [tok(w, add_special_tokens=False)["input_ids"][0] for w in ("yes", "Yes")]
    no = [tok(w, add_special_tokens=False)["input_ids"][0] for w in ("no", "No")]
    ask = JUDGE
    if a.judge == 2:            # version 2: one English word is asked for, and every token that reads yes / no counts
        ask = JUDGE + " Answer in English with exactly one word: yes or no."   # (leading space, capitals); version 1
        words = {"yes": [], "no": []}                                          # left under 0.1% of the probability on
        for t in range(len(tok)):                                              # its two words with this teacher
            w = tok.decode([t]).strip().lower()
            if w in words:
                words[w].append(t)
        yes, no = words["yes"], words["no"]
    rows, res = read_jsonl(a.replies), {}
    llama3 = tok.convert_tokens_to_ids("<|eot_id|>") not in (None, tok.unk_token_id)
    for r in rows:
        q = ask.format(m=r["message"], r=r["reply"])
        text = ("<|begin_of_text|>" + header("user") + q + "<|eot_id|>" + header("assistant") if llama3 else
                tok.apply_chat_template([dict(role="user", content=q)], tokenize=False, add_generation_prompt=True, enable_thinking=False))
        ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"]], device=dev)
        with torch.no_grad():
            p = model(input_ids=ids).logits[0, -1].float().softmax(-1)
        r["judge_yes"] = float(p[yes].sum()); r["judge_no"] = float(p[no].sum())
        r["on_topic"] = bool(r["reply"].strip()) and r["judge_yes"] > r["judge_no"]
        k = (r.get("size", ""), r.get("lang", ""))
        res.setdefault(k, []).append(r["on_topic"])
    out = {f"{s}_{l}": dict(n=len(v), on_topic=sum(v) / len(v)) for (s, l), v in res.items()}
    for s in {k[0] for k in res}:
        v = [x for k, vv in res.items() if k[0] == s for x in vv]
        out[f"{s}_all"] = dict(n=len(v), on_topic=sum(v) / len(v))
    mass = sum(r["judge_yes"] + r["judge_no"] for r in rows) / max(1, len(rows))
    json.dump(dict(judge=a.model, version=a.judge, note="model judge, not a person", question=ask,
                   mean_probability_on_yes_or_no=mass, scores=out, rows=rows),
              open(os.path.splitext(a.replies)[0] + ("_judged.json" if a.judge == 1 else "_judged2.json"), "w"),
              indent=1, ensure_ascii=False)
    print(f"mean probability on yes or no: {mass:.3f}")
    print(json.dumps(out, indent=1))


def selftest():
    s = dict(i=0, lang="hing", topic="food", mood="bored", turns=4, opening="aaj khane mein kya hai?")
    t, why = parse(s, " Aaj toh dal chawal bana hai, tumhe pasand hai na?\nP: haan yaar, bahut bhook lagi hai\n"
                      "A: Toh jaldi aa jao, garam garam khana ready hai!\nP: extra line\nA: ignored")
    assert why == "" and len(t) == 4 and t[-1][0] and check(t, "hing") == "", (t, why, check(t, "hing"))
    assert parse(s, " theek hai\nsome note without a prefix")[0] is not None            # stops at the bad line, keeps P+A
    assert parse(s, "")[1] == "format"
    assert check([(False, "kya haal hai yaar"), (True, "मैं ठीक हूँ, तुम बताओ")], "hing") == "script"
    assert check([(False, "how are you today my friend"), (True, "I am doing well, thanks for asking!")], "hing") == "language"
    assert check([(False, "tum kaun ho"), (True, "Main ek language model hoon, Llama")], "hing") == "identity"
    assert check([(False, "आज मौसम कैसा है?"), (True, "आज तो बहुत अच्छा मौसम है, बाहर घूमने चलो!")], "hi") == ""
    assert check([(False, "What should I eat today?"), (True, "How about some hot dosa with chutney?")], "en") == ""
    assert check([(False, "kya"), (True, "x" * 200)], "hing") == "length"
    e = encode(t)
    assert e[0] == 1 and e[-1] == 3 and e.count(b"\x02") == 2
    assert "Hinglish" in prompt(s) and prompt(s).endswith("P: aaj khane mein kya hai?\nA:")
    o = seed_of("hing", 5)
    assert "opening" not in o and o["situation"] in SITUATIONS and prompt(o).endswith("P:") and "Situation" in prompt(o)
    t2, why = parse(dict(o, turns=2), " yaar bahut bhook lagi hai\nA: Toh kuch garam bana lo, maggi chalegi?\nP: more")
    assert why == "" and t2 == [(False, "yaar bahut bhook lagi hai"), (True, "Toh kuch garam bana lo, maggi chalegi?")], t2
    assert parse(o, " hello there\nP: again")[1] == "format"
    assert seed_of("hing", 5, ["x"])["opening"] == "x"
    assert check([(False, "आज मौसम कैसा है?"), (True, "आज तो बहुत अच्छा मौसम है " * 4)], "hi") in ("", "repeat")
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("generate", "assemble", "judge", "selftest"))
    ap.add_argument("--judge", type=int, default=1, choices=(1, 2), help="judge question: 1 as first run, 2 one-word answer")
    ap.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
    ap.add_argument("--sets"); ap.add_argument("--out"); ap.add_argument("--dir"); ap.add_argument("--replies")
    ap.add_argument("--lang", default="hing"); ap.add_argument("--bytes", type=float, default=9e7)
    ap.add_argument("--batch", type=int, default=384); ap.add_argument("--max-new", type=int, default=220)
    ap.add_argument("--max-seeds", type=int, default=10 ** 8)
    ap.add_argument("--temperature", type=float, default=0.8); ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--mix", default="hing=.45,hi=.25,en=.30"); ap.add_argument("--target-bytes", type=float, default=2e8)
    ap.add_argument("--read", type=int, default=1)
    ap.add_argument("--opening", choices=("own", "real"), default="own",
                    help="own: the teacher writes the person's first line on the topic; real: a line from openings_<lang>.txt")
    a = ap.parse_args()
    {"generate": cmd_generate, "assemble": cmd_assemble, "judge": cmd_judge, "selftest": selftest}[a.cmd](a) if a.cmd != "selftest" else selftest()


if __name__ == "__main__":
    main()
