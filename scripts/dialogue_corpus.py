#!/usr/bin/env python3
"""Dialogue bytes for FlyBrain chitchat fine-tuning: English, Hindi, Bangla and their code-mixed / romanised forms.

Sources (licences read from the Hugging Face cards on 2026-12-28, all ungated):
  samvaad   sarvamai/samvaad-hi-v1          Apache-2.0   en / hi / Hinglish assistant conversations
  oasst     OpenAssistant/oasst1            Apache-2.0   human-written; English threads only (best-ranked reply path)
  it_hi/bn  LingoIITGN/IndicTalk hindi, bengali   CC BY 4.0   SYNTHETIC persona conversations generated from news
            articles, native script (heavily code-mixed with English) and romanised; reported separately
  en_daily  3nesdeniz/english-daily-dialogues-10k   CC BY 4.0    SYNTHETIC everyday English conversations
  gf_hiR    Tensoic/gooftagoo               Apache-2.0   GENERATED Hinglish daily-life conversations
  bn_chat   rejauldu/ai-conversation        Apache-2.0   Bengali user / assistant pairs; provenance not documented
  skt_hiR   sKT-Ai-Labs/HIN (gated; Apache-2.0)   only hinglish_conversations_4000.json: short Hinglish question / reply
            pairs, 2,168 unique. The rest of that repo is not used: the 500k and 160k "natural Q&A" files pair template
            questions with about 1,000 answers at random, the SKTP files hold wrong arithmetic, and the two *_hf files
            are machine-romanised instructions with long English / Devanagari answers.
Samvaad is labelled per conversation by its share of Devanagari letters: sv_hi > 50%, sv_mix 10-50%, sv_lat < 10%.
Research-only branch (--research <dir>, non-commercial licences; a model trained with it must not be released or used
commercially until the licences are reviewed; write it to its own --out):
  ed_en     facebook/empathetic_dialogues   CC BY-NC 4.0      human-written everyday English conversations
  dd_bn     csebuetnlp/dailydialogue_bn     CC BY-NC-SA 4.0   TRANSLATED from English DailyDialog, Bengali script
Not used: Jontro (tool calls, not chat), BengaliChat.
Priority since 2026-12-28 (the user's corpus-v3 instruction): romanised, code-mixed Hinglish and Banglish first, native
script a small share, English not repeated to inflate its share.
Format, one conversation:  0x01 turn 0x02 turn 0x01 turn ... 0x03     (0x01: the person speaks, 0x02: the brain replies)
Turns are kept whole. A turn longer than --max-turn bytes ends the conversation before it (with --shorten 1 it is cut to
its first whole sentences that fit instead, and counted in corpus.json). A conversation is kept if at least 2 turns
remain. A set smaller than its byte share is repeated up to --repeat times in train.bin (never in valid).
Held out by conversation: a conversation goes to valid when sha1(first turn) % 50 == 0, so no valid conversation is
in train. Exact duplicates (first 200 bytes) are dropped.
    python scripts/dialogue_corpus.py --raw /workspace/chat/raw --out /workspace/chat/data
-> train.bin (sets interleaved conversation by conversation at the byte shares in --mix), valid_<set>.bin, valid.bin,
   corpus.json (counts, bytes, shares, samples)
"""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import unicodedata

U, B, END = b"\x01", b"\x02", b"\x03"


def clean(t):
    t = unicodedata.normalize("NFC", t or "").replace("\u200c", "").replace("\u200d", "")
    t = re.sub(r"[\x00-\x08\x0b-\x1f]", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\s*\n\s*", "\n", t).strip()


def frac(t, lo, hi):
    letters = [c for c in t if c.isalpha()]
    return sum(lo <= ord(c) <= hi for c in letters) / max(1, len(letters))


def samvaad(raw):
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(os.path.join(raw, "samvaad-hi-v1", "data", "*.parquet"))):
        for row in pq.read_table(f).column("messages").to_pylist():
            turns = [(m["role"] == "assistant", clean(m["content"])) for m in row if m["role"] in ("user", "assistant")]
            text = " ".join(t for _, t in turns)
            d = frac(text, 0x900, 0x97F)
            yield ("sv_hi" if d > 0.5 else "sv_mix" if d >= 0.1 else "sv_lat"), turns


def daily(raw):
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(os.path.join(raw, "english-daily-dialogues-10k", "data", "*.parquet"))):
        for turns in pq.read_table(f, columns=["turns"]).column("turns").to_pylist():
            yield "en_daily", [(i % 2 == 1, clean(t["text"])) for i, t in enumerate(turns)]


def gooftagoo(raw):
    import ast
    import csv
    csv.field_size_limit(10 ** 9)
    rows = csv.reader(open(os.path.join(raw, "gooftagoo", "data.csv"), encoding="utf-8"))
    next(rows)
    for r in rows:
        try:
            conv = ast.literal_eval(r[0])
        except (ValueError, SyntaxError):
            continue
        turns = []
        for c in conv:
            if isinstance(c, dict) and "user" in c and "assistant" in c:
                turns += [(False, clean(str(c["user"]))), (True, clean(str(c["assistant"]).strip("'\"")))]
        yield "gf_hiR", turns


def skt(raw):
    f = os.path.join(raw, "skt_hin", "hinglish_conversations_4000.json")
    if not os.path.exists(f):
        return
    for r in json.load(open(f, encoding="utf-8"))["conversations"]:
        q, a = clean(r["question"]), clean(r["answer"])
        if q and a and q != a:
            yield "skt_hiR", [(False, q), (True, a)]


def bn_chat(raw):
    import pyarrow.parquet as pq
    cur, turns = None, []
    for f in sorted(glob.glob(os.path.join(raw, "ai-conversation", "data", "*.parquet"))):
        for r in pq.read_table(f).to_pylist():
            if r["conversation_id"] != cur and turns:
                yield "bn_chat", turns
                turns = []
            cur = r["conversation_id"]
            turns += [(False, clean(r["user"])), (True, clean(r["assistant"]))]
    if turns:
        yield "bn_chat", turns


def oasst(raw):
    import pyarrow.parquet as pq
    rows = []
    for f in sorted(glob.glob(os.path.join(raw, "oasst1", "data", "*.parquet"))):
        rows += pq.read_table(f, columns=["message_id", "parent_id", "text", "role", "lang", "rank", "deleted"]).to_pylist()
    kids = {}
    for r in rows:
        if not r["deleted"] and r["lang"] == "en":
            kids.setdefault(r["parent_id"], []).append(r)
    for root in kids.get(None, []):
        turns, node = [], root
        while node is not None:
            turns.append((node["role"] == "assistant", clean(node["text"])))
            nxt = kids.get(node["message_id"], [])
            node = min(nxt, key=lambda r: (r["rank"] is None, r["rank"] or 0)) if nxt else None
        yield "oa_en", turns


def indictalk(raw, lang, tag):
    with open(os.path.join(raw, "IndicTalk", lang, lang + ".jsonl"), encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            conv = j.get("Conversation") or []
            if not isinstance(conv, list):
                continue
            turns = [(i % 2 == 1, clean(c.get("text", ""))) for i, c in enumerate(conv) if isinstance(c, dict)]
            yield f"it_{tag}{'R' if str(j.get('Script', '')).lower().startswith('rom') else 'N'}", turns


SENT_END = re.compile(r"[.!?\u0964\n](?=\s|$)|[\U0001F300-\U0001FAFF](?=\s|$)")
CUTS, SHORTEN = [0], [False]


def shorten(t, max_turn):
    """The first whole sentences of t that fit in max_turn bytes, or None."""
    if len(t.encode("utf-8")) <= max_turn:
        return t
    best = None
    for m in SENT_END.finditer(t):
        if len(t[:m.end()].encode("utf-8")) > max_turn:
            break
        best = m.end()
    if best is None or best < 12:
        return None
    CUTS[0] += 1
    return t[:best].strip()


def empathetic(nc):
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(nc, "empathetic", "default", "train", "0000.parquet"),
                      columns=["conv_id", "utterance_idx", "utterance"]).to_pylist()
    conv = {}
    for r in t:
        conv.setdefault(r["conv_id"], []).append((r["utterance_idx"], r["utterance"]))
    for c in conv.values():
        yield "ed_en", [(i % 2 == 1, clean(u.replace("_comma_", ","))) for i, (_, u) in enumerate(sorted(c))]


def dailydialogue_bn(nc):
    with open(os.path.join(nc, "dailydialogue_bn", "x", "dailydialogue_bn", "train.jsonl"), encoding="utf-8") as f:
        for line in f:
            yield "dd_bn", [(i % 2 == 1, clean(u)) for i, u in enumerate(json.loads(line)["source"])]


def encode(turns, max_turn):
    out, n = [], 0
    for bot, t in turns:
        t = shorten(t, max_turn) if SHORTEN[0] else t
        b = (t or "").encode("utf-8")
        if not b or len(b) > max_turn or (n == 0 and bot):
            break
        if out and out[-1][0] == bot:                      # two turns in a row by one side: stop there
            break
        out.append((bot, b)); n += 1
    if out and not out[-1][0]:                             # end on a reply
        out.pop()
    if len(out) < 2:
        return None
    return b"".join((B if bot else U) + b for bot, b in out) + END


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max-turn", type=int, default=600)
    ap.add_argument("--shorten", type=int, default=0); ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--research", default="", help="folder with the non-commercial sets; adds ed_en and dd_bn")
    ap.add_argument("--mix", default="it_hiR=.25,gf_hiR=.15,sv_lat=.08,it_bnR=.35,en_daily=.03,oa_en=.01,ed_en=.10,"
                                     "it_hiN=.03,it_bnN=.03,sv_hi=.03,sv_mix=.03,dd_bn=.03,bn_chat=.01,skt_hiR=.01",
                    help="byte share of each set in train.bin; a set with too little data gives what it has")
    ap.add_argument("--train-bytes", type=float, default=1.2e8)
    a = ap.parse_args()
    SHORTEN[0] = bool(a.shorten)
    os.makedirs(a.out, exist_ok=True)
    mix = {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
    sets, stats, seen = {}, {}, set()
    def feed(gen):
        for name, turns in gen:
            st = stats.setdefault(name, dict(seen=0, kept=0, dup=0, short=0))
            st["seen"] += 1
            e = encode(turns, a.max_turn)
            if e is None:
                st["short"] += 1; continue
            h = hashlib.sha1(e[:200]).digest()
            if h in seen:
                st["dup"] += 1; continue
            seen.add(h); st["kept"] += 1
            split = "valid" if int.from_bytes(hashlib.sha1(e.split(B)[0]).digest()[:4], "big") % 50 == 0 else "train"
            sets.setdefault(name, dict(train=[], valid=[]))[split].append(e)
    feed(samvaad(a.raw)); feed(oasst(a.raw)); feed(daily(a.raw)); feed(gooftagoo(a.raw)); feed(bn_chat(a.raw)); feed(skt(a.raw))
    feed(indictalk(a.raw, "hindi", "hi")); feed(indictalk(a.raw, "bengali", "bn"))
    if a.research:
        feed(empathetic(a.research)); feed(dailydialogue_bn(a.research))
    rnd = random.Random(0)
    info, train, allv = {}, [], []
    for name in sorted(sets):
        s = sets[name]
        rnd.shuffle(s["train"])
        budget, got, take = mix.get(name, 0) * a.train_bytes, 0, []
        for rnd_i in range(max(1, a.repeat)):
            for e in s["train"]:
                if got >= budget:
                    break
                take.append(e); got += len(e)
            if got >= budget:
                break
        reps = got / max(1, min(got, sum(map(len, s["train"]))))
        train += take
        v = b"".join(s["valid"])
        open(os.path.join(a.out, f"valid_{name}.bin"), "wb").write(v)
        allv.append(v)
        info[name] = dict(stats[name], train_conversations=len(take), train_bytes=got, repeated_x=round(reps, 2), train_available_bytes=sum(map(len, s["train"])),
                          valid_conversations=len(s["valid"]), valid_bytes=len(v),
                          sample=s["valid"][0][:400].decode("utf-8", "replace") if s["valid"] else "")
    rnd.shuffle(train)
    tb = b"".join(train)
    open(os.path.join(a.out, "train.bin"), "wb").write(tb)
    open(os.path.join(a.out, "valid.bin"), "wb").write(b"".join(allv))
    for k in info:
        info[k]["train_share"] = info[k]["train_bytes"] / max(1, len(tb))
    json.dump(dict(format="0x01 person, 0x02 brain, 0x03 end of conversation", max_turn=a.max_turn, train_bytes=len(tb),
                   turns_shortened=CUTS[0],
                   synthetic=["it_hiN", "it_hiR", "it_bnN", "it_bnR", "en_daily", "gf_hiR", "skt_hiR"], human=["oa_en", "ed_en"],
                   undocumented=["bn_chat"], assistant_style=["sv_hi", "sv_mix", "sv_lat"], translated=["dd_bn"],
                   research_only_non_commercial=["ed_en", "dd_bn"] if a.research else [], sets=info), open(os.path.join(a.out, "corpus.json"), "w"),
              indent=1, ensure_ascii=False)
    for k, v in info.items():
        print(f"{k}: seen {v['seen']:,} kept {v['kept']:,} (too short or long {v['short']:,}, dup {v['dup']:,}); train "
              f"{v['train_conversations']:,} conv {v['train_bytes'] / 1e6:.1f} MB of {v['train_available_bytes'] / 1e6:.1f} MB "
              f"({100 * v['train_share']:.1f}%, x{v['repeated_x']}); valid {v['valid_conversations']:,} conv {v['valid_bytes'] / 1e6:.2f} MB")
    print(f"train.bin {len(tb) / 1e6:.1f} MB; turns shortened to their first sentences: {CUTS[0]:,}")


if __name__ == "__main__":
    main()
