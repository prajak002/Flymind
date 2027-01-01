#!/usr/bin/env python3
"""Tool-calling chats for the FlyBrain students (corpus T0): "Zomato kholo, biryani order kar do" -> a command the
app runs -> a spoken reply that depends on what happened.

Byte format, an extension of the dialogue format (0x01 person, 0x02 brain, 0x03 end):
    0x01 <person's request> 0x04 <call> 0x05 <result> 0x02 <reply> 0x03
The brain writes the call and the 0x05 that ends it; the app writes the result and the 0x02; the brain writes the reply.
Calls (lower case ASCII):
    open <app>            open <app> : <what to search or order>
    alarm HH:MM           timer <n> min          torch on | off          time          battery
Results: ok | offline (the app needs the internet and there is none) | missing (no such app installed) | a value
(time: HH:MM, battery: a number). Whether an app needs the internet is decided by the phone, not by the brain.

What is written by whom. The call, the result and the reply are fixed by the seed (reply from a few fixed sentences
per language and result, so "offline" always says to check the network connectivity). The teacher writes only the
person's request, in the seed's language and persona, and as judge checks that the request really asks for the
seed's action. One chat in five is a negative: the person mentions an app without asking for anything, and the
chat is an ordinary reply with no call. HOLDOUT apps never appear in training: they test whether the brain copies
an app name it has never seen.

    python scripts/tool_chats.py generate --model sarvamai/sarvam-m --chats 200000 --out B/T0 [--engine vllm]
    python scripts/tool_chats.py assemble --dir B/T0                 # train.bin, valid_tools.bin, eval_tools.jsonl
    python scripts/tool_chats.py mix --out B/X --parts B/M0/train.bin=.8,B/T0/train.bin=.2
    python scripts/tool_chats.py selftest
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
from distill_common import HING, WORD, read_jsonl, script_shares
from teacher_generate import LANG_RULE, NAME

U, B, END, CALL, RES = b"\x01", b"\x02", b"\x03", b"\x04", b"\x05"
LANGS = (("hing", 0.5), ("hi", 0.25), ("en", 0.25))
# category: (needs the internet, what a query is, how the person would put it); query lists below
CATS = {
    "food": (True, "order {q}"), "grocery": (True, "order {q}"), "video": (True, "watch {q}"),
    "music": (True, "play the song {q}"), "maps": (True, "show the way to {q}"), "shop": (True, "look for {q} to buy"),
    "ride": (True, "book a ride to {q}"), "net": (True, None), "offline": (False, None),
}
APPS = {
    "food": ["Zomato", "Swiggy", "EatSure", "Box8"],
    "grocery": ["Blinkit", "Zepto", "BigBasket", "Instamart"],
    "video": ["YouTube", "Netflix", "Hotstar", "Prime Video", "SonyLIV", "JioCinema"],
    "music": ["Spotify", "JioSaavn", "Gaana", "Wynk Music", "YouTube Music"],
    "maps": ["Google Maps", "Maps"],
    "shop": ["Amazon", "Flipkart", "Myntra", "Meesho", "Ajio", "Nykaa", "Snapdeal"],
    "ride": ["Ola", "Uber", "Rapido"],
    "net": ["WhatsApp", "Instagram", "Facebook", "Telegram", "Snapchat", "Twitter", "LinkedIn", "Gmail", "Chrome",
            "Paytm", "PhonePe", "Google Pay", "IRCTC", "MakeMyTrip", "RedBus", "BookMyShow", "Cricbuzz", "Truecaller",
            "Play Store", "Google", "Practo", "Groww", "Zerodha", "Airtel Thanks", "MyJio", "Reddit", "Quora"],
    "offline": ["Calculator", "Camera", "Clock", "Calendar", "Gallery", "Photos", "Settings", "Contacts", "Phone",
                "Notes", "Files", "Recorder", "Messages", "Compass", "File Manager"],
}
HOLDOUT = {"food": ["Dominos"], "grocery": ["JioMart"], "video": ["Zee5"], "music": ["Hungama"], "shop": ["Tata Cliq"],
           "ride": ["BluSmart"], "net": ["Pinterest", "ShareChat", "Cred", "Duolingo", "PharmEasy"],
           "offline": ["Stopwatch", "Voice Recorder", "FM Radio"]}
QUERY = {
    "food": ["biryani", "paneer tikka", "masala dosa", "pizza", "chole bhature", "momos", "butter chicken", "veg thali",
             "pav bhaji", "burger", "idli sambar", "rajma chawal", "chicken roll", "noodles", "samosa", "dal makhani",
             "aloo paratha", "fried rice", "gulab jamun", "cold coffee", "vada pav", "shawarma", "kadhi chawal", "ice cream"],
    "grocery": ["milk", "bread", "eggs", "atta", "onions", "tomatoes", "rice", "sugar", "tea", "curd", "bananas", "potatoes",
                "cooking oil", "maggi", "biscuits", "soap", "detergent", "paneer", "dal", "salt"],
    "video": ["cricket highlights", "comedy videos", "old hindi songs", "cooking recipes", "news", "yoga for beginners",
              "bhajan", "movie trailers", "standup comedy", "cartoon", "kapil sharma show", "ipl highlights", "travel vlogs",
              "motivational speech", "dance videos", "lofi music", "workout videos", "english speaking course"],
    "music": ["kesariya", "tum hi ho", "chaiyya chaiyya", "kal ho naa ho", "lag ja gale", "apna bana le", "channa mereya",
              "tujhe dekha to", "raataan lambiyan", "kabira", "ae dil hai mushkil", "pehla nasha", "jai ho", "zinda",
              "ilahi", "agar tum saath ho", "tera ban jaunga", "dil diyan gallan"],
    "maps": ["railway station", "airport", "nearest petrol pump", "city hospital", "bus stand", "nearest atm", "office",
             "home", "metro station", "connaught place", "india gate", "nearest medical store", "school", "market",
             "lal qila", "marine drive", "nearest police station", "cinema hall"],
    "shop": ["running shoes", "phone cover", "earphones", "kurta", "saree", "school bag", "water bottle", "power bank",
             "jeans", "wrist watch", "pressure cooker", "bedsheet", "t shirt", "sandals", "face wash", "notebook",
             "charger", "sunglasses", "jacket", "lunch box"],
    "ride": ["railway station", "airport", "office", "home", "bus stand", "city hospital", "metro station", "market",
             "college", "mall"],
}
WHO = ["a college student", "a school teacher", "a shopkeeper", "an office worker", "a homemaker", "a retired grandfather",
       "a grandmother", "a delivery rider", "a nurse", "a farmer", "a cab driver", "a young mother", "a teenager",
       "a bank clerk", "a gym trainer", "someone in a hurry", "someone cooking", "someone driving", "a tired person at night"]
STYLE = ["very short, like a voice command", "casual and friendly", "polite", "a bit impatient", "with a reason added",
         "lazy and informal", "as a question (can you ...?)", "direct"]
REPLY = {   # (tool, result) -> sentences per language; {a} app, {q} query, {v} value. The offline sentence is the user's.
    ("open", "ok"): {"hing": ["{a} khol diya.", "Lo, {a} khul gaya.", "{a} open kar diya hai.", "Ho gaya, {a} khol diya."],
                     "hi": ["{a} खोल दिया।", "लो, {a} खुल गया।", "हो गया, {a} खोल दिया है।"],
                     "en": ["Opened {a}.", "Done, {a} is open.", "{a} is open now."]},
    ("openq", "ok"): {"hing": ["{a} khol diya, {q} search kar diya hai.", "{a} pe {q} dhoondh diya, aage aap dekh lo.",
                               "Lo, {a} mein {q} khul gaya."],
                      "hi": ["{a} खोल दिया, {q} सर्च कर दिया है।", "{a} पर {q} ढूँढ दिया, आगे आप देख लो।"],
                      "en": ["Opened {a} and searched for {q}.", "{a} is open with {q} ready for you."]},
    ("open", "offline"): {"hing": ["Please network connectivity check kar lo.",
                                   "{a} ke liye internet chahiye. Please network connectivity check kar lo.",
                                   "Internet nahi chal raha. Please network connectivity check kar lo."],
                          "hi": ["कृपया नेटवर्क कनेक्टिविटी चेक कर लो।", "{a} के लिए इंटरनेट चाहिए। कृपया नेटवर्क कनेक्टिविटी चेक कर लो।"],
                          "en": ["Please check your network connectivity.", "{a} needs the internet. Please check your network connectivity."]},
    ("open", "missing"): {"hing": ["{a} phone mein install nahi hai.", "Mujhe {a} is phone mein nahi mila."],
                          "hi": ["{a} फ़ोन में इंस्टॉल नहीं है।", "मुझे {a} इस फ़ोन में नहीं मिला।"],
                          "en": ["{a} is not installed on this phone.", "I could not find {a} on this phone."]},
    ("alarm", "ok"): {"hing": ["{v} ka alarm laga diya.", "Done, {v} pe alarm set hai."], "hi": ["{v} का अलार्म लगा दिया।"],
                      "en": ["Alarm set for {v}.", "Done, I will wake you at {v}."]},
    ("timer", "ok"): {"hing": ["{v} minute ka timer shuru.", "Timer laga diya, {v} minute."], "hi": ["{v} मिनट का टाइमर शुरू।"],
                      "en": ["Timer started for {v} minutes.", "{v} minute timer is running."]},
    ("torch on", "ok"): {"hing": ["Torch on kar di.", "Lo, torch jal gayi."], "hi": ["टॉर्च चालू कर दी।"], "en": ["Torch is on."]},
    ("torch off", "ok"): {"hing": ["Torch band kar di."], "hi": ["टॉर्च बंद कर दी।"], "en": ["Torch is off."]},
    ("time", "v"): {"hing": ["Abhi {v} ho rahe hain.", "Time {v} hai."], "hi": ["अभी {v} हो रहे हैं।"], "en": ["It is {v} now."]},
    ("battery", "v"): {"hing": ["Battery {v}% hai.", "Abhi {v}% battery bachi hai."], "hi": ["बैटरी {v}% है।"],
                       "en": ["Battery is at {v}%."]},
}
ASK = ("You write the one message a person says to {name}, the small assistant on their watch, to get something done. "
       "The person is {who} and speaks {style}. {rule} What they want: {want}. {must} One sentence, at most 18 words, "
       "no quotation marks, no emoji, no name label. Most people do not say the assistant's name. Write only the message.")
MENTION = ("You write one message a person says to {name}, the small assistant on their watch, while just chatting. "
           "The person is {who}. {rule} They mention the app {app} in passing (something that happened, an opinion), and "
           "they do NOT ask the assistant to open it or to do anything. Write the app name exactly as \"{app}\". One or "
           "two short sentences, no quotation marks, no emoji. Write only the message.")
CHAT = ("You are {name}, a small offline assistant that lives on a watch: warm, brief, a little playful. {rule} Reply to "
        "the person's message in one short sentence, at most 18 words. Do not offer to open any app. Write only the reply, "
        "with no name label, no quotation marks and no emoji.")
JUDGE_DO = ("A person says to their phone assistant:\n{m}\n\nIs the person asking the assistant to do this right now: {want}? "
            "Answer in English with exactly one word: yes or no.")
JUDGE_ANY = ("A person says to their phone assistant:\n{m}\n\nIs the person asking the assistant to open an app or to carry "
             "out an action right now? Answer in English with exactly one word: yes or no.")
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")


def pick(r, weighted):
    x, acc = r.random(), 0.0
    for v, w in weighted:
        acc += w
        if x < acc:
            return v
    return weighted[-1][0]


def seed_of(i, holdout=False):
    """Everything about chat i except the person's words. holdout: an app that training never shows."""
    r = random.Random(f"tools|{int(holdout)}|{i}")
    s = dict(i=i, lang=pick(r, LANGS), who=r.choice(WHO), style=r.choice(STYLE), holdout=holdout, query="", value="")
    kind = "open" if holdout else pick(r, (("open", 0.62), ("mention", 0.2), ("alarm", 0.06), ("timer", 0.04), ("torch", 0.03),
                                            ("time", 0.03), ("battery", 0.02)))
    s["kind"] = kind
    if kind in ("open", "mention"):
        pool = HOLDOUT if holdout else APPS
        cat = r.choice([c for c in pool for _ in pool[c]])
        s["cat"], s["app"] = cat, r.choice(pool[cat])
        net, how = CATS[cat]
        if kind == "mention":
            return s
        if how and r.random() < 0.6:
            s["query"] = r.choice(QUERY[cat])
        s["want"] = f"open the app {s['app']}" + (f" and {how.format(q=s['query'])}" if s["query"] else "")
        s["must"] = (f"Write the app name exactly as \"{s['app']}\" in Latin letters" +
                     (f" and keep the words \"{s['query']}\" in Latin letters." if s["query"] else "."))
        s["call"] = f"open {s['app'].lower()}" + (f" : {s['query']}" if s["query"] else "")
        s["result"] = pick(r, (("ok", 0.6), ("offline", 0.3), ("missing", 0.1)) if net else (("ok", 0.9), ("missing", 0.1)))
        s["rkey"] = ("openq" if s["query"] and s["result"] == "ok" else "open", s["result"])
    elif kind == "alarm":
        h, m = r.randrange(24), r.choice((0, 0, 0, 15, 30, 30, 45, 10, 20, 50))
        part = ("at night" if h < 4 or h >= 21 else "in the morning" if h < 12 else "in the afternoon" if h < 17 else "in the evening")
        shown = f"{(h - 1) % 12 + 1}:{m:02d}"
        s.update(value=f"{h:02d}:{m:02d}", shown=shown, want=f"set an alarm for {shown} {part}",
                 must=f"Write the time with digits as \"{shown}\" and say which part of the day it is.",
                 call=f"alarm {h:02d}:{m:02d}", result="ok", rkey=("alarm", "ok"))
    elif kind == "timer":
        n = r.choice((1, 2, 3, 5, 5, 10, 10, 15, 20, 25, 30, 45, 60))
        s.update(value=str(n), shown=str(n), want=f"start a timer for {n} minutes", must=f"Write the number with digits as \"{n}\".",
                 call=f"timer {n} min", result="ok", rkey=("timer", "ok"))
    elif kind == "torch":
        on = r.random() < 0.6
        s.update(want=f"switch the torch (flashlight) {'on' if on else 'off'}", must="", call=f"torch {'on' if on else 'off'}",
                 result="ok", rkey=(f"torch {'on' if on else 'off'}", "ok"))
    elif kind == "time":
        s.update(value=f"{r.randrange(24):02d}:{r.randrange(60):02d}", want="tell them what time it is now", must="", call="time",
                 rkey=("time", "v"))
        s["result"] = s["value"]
    else:
        s.update(value=str(r.randrange(3, 100)), want="tell them how much battery is left", must="", call="battery",
                 rkey=("battery", "v"))
        s["result"] = s["value"]
    s["reply"] = r.choice(REPLY[s["rkey"]][s["lang"]]).format(a=s.get("app", ""), q=s["query"], v=s["value"])
    s["typo"] = r.random() < 0.08                                       # a misheard / mistyped app name, copied as it is
    return s


def clean(text):
    for line in text.split("\n"):
        line = " ".join(EMOJI.sub("", line).split()).strip("\"'“”‘’ ")
        if line:
            return line
    return ""


def misspell(r, name):
    """One letter changed, dropped or doubled (not the first of a short name): what speech recognition or a thumb does."""
    j = r.randrange(0 if len(name) > 5 else 1, len(name))
    if not name[j].isalpha():
        return name
    how = r.randrange(3)
    c = r.choice("abcdefghijklmnopqrstuvwxyz")
    c = c.upper() if name[j].isupper() else c
    return name[:j] + (c + name[j + 1:] if how == 0 else name[j + 1:] if how == 1 else name[j] + name[j:])


def request_ok(s, msg):
    """'' or why the teacher's request cannot stand for the seed's call."""
    if not 4 <= len(msg.encode("utf-8")) <= 200:
        return "length"
    low = msg.lower()
    if s["kind"] in ("open", "mention") and s["app"].lower() not in low:
        return "app_name"
    if s["query"] and s["query"] not in low:
        return "query"
    if s["kind"] in ("alarm", "timer") and s["shown"] not in msg:
        return "number"
    rest = low
    for w in (s.get("app", "").lower(), s["query"], NAME.lower()):
        rest = rest.replace(w, " ") if w else rest
    dev, other = script_shares(rest)                                    # the language's script, apart from the copied names
    if other > 0.1 or (dev < 0.5 if s["lang"] == "hi" else dev > 0.0):
        return "script"
    hindi = sum(w in HING for w in WORD.findall(rest))                  # romanised Hindi words outside the copied names
    if (s["lang"] == "hing" and not hindi) or (s["lang"] == "en" and hindi):
        return "language"
    return ""


def encode(row):
    if row["kind"] == "mention":
        return U + row["msg"].encode() + B + row["reply"].encode() + END
    return U + row["msg"].encode() + CALL + row["call"].encode() + RES + row["result"].encode() + B + row["reply"].encode() + END


def cmd_generate(a):
    import teacher_agents as ta
    eng = ta.VLLMEngine(a) if a.engine == "vllm" else ta.HFEngine(a)
    tok = eng.tok
    words = {}
    for i in range(len(tok)):
        w = tok.decode([i]).strip().lower()
        if w in ("yes", "no"):
            words.setdefault(w, []).append(i)
    chat = lambda msgs: tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False),
                            add_special_tokens=False)["input_ids"]
    sysuser = lambda system: chat([dict(role="system", content=system), dict(role="user", content="(Write the message now.)")])
    os.makedirs(a.out, exist_ok=True)
    name = "holdout" if a.holdout else "train"
    out_f, stat_f = os.path.join(a.out, f"{name}.jsonl"), os.path.join(a.out, f"{name}.json")
    st = dict(model=a.model, engine=a.engine, seeds=0, kept=0, bytes=0, seconds=0.0,
              dropped=dict(empty=0, cut_off=0, length=0, app_name=0, query=0, number=0, script=0, language=0, judge=0, duplicate=0))
    seen = set()
    if os.path.exists(stat_f):
        st = json.load(open(stat_f))
        seen = {r["msg"].lower() for r in read_jsonl(out_f)}
    f = open(out_f, "a", encoding="utf-8")
    while st["kept"] < a.chats and st["seeds"] < a.max_seeds:
        t0 = time.time()
        S = [seed_of(st["seeds"] + j, a.holdout) for j in range(a.batch)]
        prompts = [sysuser((MENTION if s["kind"] == "mention" else ASK).format(
            name=NAME, who=s["who"], style=s["style"], rule=LANG_RULE[s["lang"]], want=s.get("want", ""), must=s.get("must", ""),
            app=s.get("app", ""))) for s in S]
        rows = []
        for s, (text, end, _) in zip(S, eng.write(prompts, 64, st["seeds"])):
            msg = clean(text)
            why = "empty" if not msg else "cut_off" if not end and "\n" not in text.strip() else request_ok(s, msg)
            if why:
                st["dropped"][why] += 1
            else:
                rows.append(dict(s, msg=msg))
        want = lambda r: JUDGE_ANY.format(m=r["msg"]) if r["kind"] == "mention" else JUDGE_DO.format(m=r["msg"], want=r["want"])
        score = eng.yes_no([chat([dict(role="user", content=want(r))]) for r in rows], words["yes"], words["no"])
        good = []
        for r, p in zip(rows, score):                                  # a request must ask for it; a mention must not
            if (p <= 0.25) if r["kind"] == "mention" else (p >= 0.75):
                good.append(r)
            else:
                st["dropped"]["judge"] += 1
        chit = [r for r in good if r["kind"] == "mention"]              # negatives get an ordinary reply from the teacher
        for r, (text, end, _) in zip(chit, eng.write([chat([dict(role="system", content=CHAT.format(name=NAME, rule=LANG_RULE[r["lang"]])),
                                                            dict(role="user", content=r["msg"])]) for r in chit], 64, st["seeds"] + 1)):
            r["reply"] = clean(text) if end else ""
        for r in good:
            if not r.get("reply"):
                st["dropped"]["empty"] += 1
                continue
            if r["kind"] == "open" and r["typo"]:
                rr = random.Random(f"typo|{r['i']}")
                bad = misspell(rr, r["app"])
                at = r["msg"].lower().find(r["app"].lower())
                r["msg"] = r["msg"][:at] + bad + r["msg"][at + len(r["app"]):]
                r["call"] = r["call"].replace(r["app"].lower(), bad.lower(), 1)
                r["heard_as"] = bad
            if r["msg"].lower() in seen:
                st["dropped"]["duplicate"] += 1
                continue
            seen.add(r["msg"].lower())
            keep = {k: r[k] for k in ("i", "lang", "kind", "msg", "reply", "who", "style") if k in r}
            keep.update({k: r[k] for k in ("app", "cat", "query", "call", "result", "heard_as") if r.get(k)})
            st["kept"] += 1; st["bytes"] += len(encode(r))
            f.write(json.dumps(keep, ensure_ascii=False) + "\n")
        st["seeds"] += a.batch; st["seconds"] += time.time() - t0
        f.flush()
        json.dump(st, open(stat_f + ".tmp", "w"), indent=1); os.replace(stat_f + ".tmp", stat_f)
        print(f"{name}: seeds {st['seeds']:,} kept {st['kept']:,} ({100 * st['kept'] / st['seeds']:.1f}%) {st['bytes'] / 1e6:.2f} MB; "
              f"{st['kept'] / st['seconds'] * 3600:,.0f} chats/h; dropped {st['dropped']}", flush=True)
    print(f"done {name}: {json.dumps(st)}", flush=True)


def cmd_assemble(a):
    rows = read_jsonl(os.path.join(a.dir, "train.jsonl"))
    rnd = random.Random(0)
    rnd.shuffle(rows)
    n_eval = min(2000, len(rows) // 20)
    ev, tr = rows[:n_eval], rows[n_eval:]
    hold = read_jsonl(os.path.join(a.dir, "holdout.jsonl")) if os.path.exists(os.path.join(a.dir, "holdout.jsonl")) else []
    open(os.path.join(a.dir, "train.bin"), "wb").write(b"".join(encode(r) for r in tr))
    open(os.path.join(a.dir, "valid_tools.bin"), "wb").write(b"".join(encode(r) for r in ev))
    with open(os.path.join(a.dir, "eval_tools.jsonl"), "w", encoding="utf-8") as f:
        for r in ev + hold:
            f.write(json.dumps(dict(r, seen_app=r not in hold), ensure_ascii=False) + "\n")
    info = dict(format="0x01 person, 0x04 call, 0x05 result, 0x02 reply, 0x03 end", train_chats=len(tr), eval_chats=len(ev),
                holdout_chats=len(hold), train_bytes=os.path.getsize(os.path.join(a.dir, "train.bin")),
                kinds={k: sum(r["kind"] == k for r in tr) for k in sorted({r["kind"] for r in tr})},
                results={k: sum(r.get("result") == k for r in tr) for k in ("ok", "offline", "missing")})
    json.dump(info, open(os.path.join(a.dir, "corpus.json"), "w"), indent=1)
    print(json.dumps(info))


def cmd_mix(a):
    """One train.bin from several, by share of bytes, shuffled by conversation (conversations end with 0x03)."""
    parts = [(p, float(w)) for p, w in (x.rsplit("=", 1) for x in a.parts.split(","))]
    convs = {p: [c + END for c in open(p, "rb").read().split(END) if c] for p, _ in parts}
    size = {p: sum(map(len, c)) for p, c in convs.items()}
    total = min(size[p] / w for p, w in parts)                          # the largest mix that keeps the shares
    rnd, out, info = random.Random(0), [], {}
    for p, w in parts:
        rnd.shuffle(convs[p])
        got, take = 0, []
        for c in convs[p]:
            if got >= w * total:
                break
            take.append(c); got += len(c)
        out += take; info[p] = dict(share=w, conversations=len(take), bytes=got)
    rnd.shuffle(out)
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "train.bin"), "wb").write(b"".join(out))
    json.dump(info, open(os.path.join(a.out, "mix.json"), "w"), indent=1)
    print(json.dumps(info))


def selftest():
    kinds = {}
    for i in range(4000):
        s = seed_of(i)
        assert s == seed_of(i)
        kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
        if s["kind"] == "open":
            assert s["call"].startswith("open " + s["app"].lower()) and (" : " in s["call"]) == bool(s["query"])
            assert s["result"] != "offline" or CATS[s["cat"]][0], "an offline app can never be 'offline'"
            if s["result"] == "offline":
                assert "onnectivity" in s["reply"] or "कनेक्टिविटी" in s["reply"]
            assert s["app"] not in [x for v in HOLDOUT.values() for x in v]
        if s["kind"] != "mention":
            assert s["call"] == s["call"].lower() and all(32 <= ord(c) < 127 for c in s["call"]) and s["reply"]
    assert set(kinds) == {"open", "mention", "alarm", "timer", "torch", "time", "battery"}, kinds
    h = seed_of(5, holdout=True)
    assert h["kind"] == "open" and h["app"] in [x for v in HOLDOUT.values() for x in v]
    s = dict(kind="open", app="Zomato", query="biryani", lang="hing")
    assert request_ok(s, "Zomato kholo aur biryani order kar do") == ""
    assert request_ok(s, "khana order kar do biryani") == "app_name" and request_ok(s, "Zomato kholo") == "query"
    assert request_ok(dict(s, lang="hi"), "Zomato खोलो और biryani ऑर्डर कर दो") == ""
    assert request_ok(dict(s, lang="hi"), "Zomato kholo aur biryani order kar do") == "script"
    assert request_ok(dict(kind="alarm", shown="6:30", query="", lang="en"), "wake me at 6:30 in the morning") == ""
    assert request_ok(s, "please open Zomato and order biryani") == "language"
    assert request_ok(dict(s, lang="en"), "Zomato kholo aur biryani order kar do") == "language"
    for i in range(4000):
        t = seed_of(i)
        if t["kind"] == "alarm":
            h = int(t["value"][:2])
            assert ("morning" in t["want"]) == (4 <= h < 12) and ("afternoon" in t["want"]) == (12 <= h < 17)
    row = dict(kind="open", msg="Zomato kholo", call="open zomato", result="offline", reply="Please network connectivity check kar lo.")
    assert encode(row) == b"\x01Zomato kholo\x04open zomato\x05offline\x02Please network connectivity check kar lo.\x03"
    assert clean('"Zomato khol do 😊"\nextra') == "Zomato khol do"
    r = random.Random(1)
    assert all(misspell(r, "Zomato") != "" for _ in range(50))
    print("selftest ok", kinds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("generate", "assemble", "mix", "selftest"))
    ap.add_argument("--model", default="sarvamai/sarvam-m"); ap.add_argument("--engine", choices=("hf", "vllm"), default="hf")
    ap.add_argument("--out"); ap.add_argument("--dir"); ap.add_argument("--parts")
    ap.add_argument("--chats", type=int, default=200000); ap.add_argument("--holdout", type=int, default=0)
    ap.add_argument("--batch", type=int, default=2048); ap.add_argument("--hf-batch", type=int, default=256)
    ap.add_argument("--max-seeds", type=int, default=10 ** 8); ap.add_argument("--vllm-seqs", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.9); ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--gpu-share", type=float, default=0.0); ap.add_argument("--smoke-4bit", type=int, default=0)
    a = ap.parse_args()
    {"generate": cmd_generate, "assemble": cmd_assemble, "mix": cmd_mix, "selftest": selftest}[a.cmd](a) if a.cmd != "selftest" else selftest()


if __name__ == "__main__":
    main()
