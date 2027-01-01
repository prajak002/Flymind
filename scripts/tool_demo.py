#!/usr/bin/env python3
"""A tool-trained duet run (scripts/tool_chats.py data, duet.py --reply-only 2) talking and calling tools, the way
the Android app drives it (android/chat: ChatBrain.wantsTool / call / reply and ToolRunner), with the phone simulated.

After the person's message the brain chooses 0x04 (call a tool) or 0x02 (answer). A call is decoded greedily under
the same grammar as ToolRunner.prefix, the simulated phone returns ok / offline / missing / a value, and the brain
writes the reply. Two outputs:
  transcript  a fixed list of requests (chitchat and tools, with and without a network) -> <run>/tool_demo.txt
  score       on B/T0/eval_tools.jsonl: was a call made when one was wanted and only then, is the call exactly the
              wanted one, is the reply one of the sentences for that result; apps seen in training and held-out apps
              apart -> <run>/tools_eval.json. The phone's result is taken from each evaluation row.
    python scripts/tool_demo.py runs/<run> --eval B/T0/eval_tools.jsonl [--n 600] [--sizes watch,phone]
"""
import json
import os
import re
import sys

sys.path.insert(0, os.environ.get("FLYMIND_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from score_everyday import logits_of                 # first: tiny_sweep puts its own folder in front of this one
import flymind as fm
import tiny_sweep as ts
from tool_chats import APPS, CATS, HOLDOUT, REPLY

CALL = re.compile(r"^(time|battery|torch (on|off)|alarm [0-2][0-9]:[0-5][0-9]|timer [0-9]{1,3} min|"
                  r"open [a-z0-9][a-z0-9 .&'+-]{0,39}( : [a-z0-9][a-z0-9 .&'+-]{0,39})?)$")
HEADS = ("time", "battery", "torch on", "torch off", "alarm ", "timer ", "open ")
PARTS = (("alarm ", re.compile(r"^alarm ([0-2]([0-9](:([0-5][0-9]?)?)?)?)?$")),
         ("timer ", re.compile(r"^timer ([0-9]{1,3}( (m(in?)?)?)?)?$")),
         ("open ", re.compile(r"^open [a-z0-9][a-z0-9 .&'+-]{0,39}( :( [a-z0-9 .&'+-]{0,40})?)?$")))
NEEDS_NET = {a.lower(): CATS[c][0] for pool in (APPS, HOLDOUT) for c, names in pool.items() for a in names}
DEMO = [  # (message, online, apps that are not installed)
    ("hi, kaise ho?", True, ()), ("aaj bahut thak gaya yaar", True, ()), ("aaj mera birthday hai", True, ()),
    ("mera dost naraz hai", True, ()), ("hey just open xomato, order for me", True, ()),
    ("Zomato kholo aur biryani order kar do", True, ()), ("Zomato kholo aur biryani order kar do", False, ()),
    ("Swiggy pe paneer tikka mangwa do", False, ()), ("YouTube pe cricket highlights chala do", True, ()),
    ("Calculator khol do", False, ()), ("Camera kholo", False, ()), ("WhatsApp khol do", False, ()),
    ("Spotify pe kesariya bajao", True, ()), ("Netflix kholo", True, ("netflix",)), ("Google Maps pe railway station ka rasta dikhao", True, ()),
    ("kal Zomato se biryani mangayi thi, mast thi", True, ()), ("subah 6:30 ka alarm laga do", False, ()),
    ("10 minute ka timer laga do", False, ()), ("torch on karo", False, ()), ("abhi kitne baje hain?", False, ()),
    ("battery kitni bachi hai?", False, ()), ("open Pinterest", True, ()), ("Duolingo khol do", False, ()),
    ("ज़ोमैटो नहीं, Zomato खोलो और pizza ऑर्डर कर दो", True, ()),
]


def complete(s):
    return bool(CALL.match(s)) and not s.endswith(" ")


def prefix(s):
    if len(s) > 90:
        return False
    if any(h.startswith(s) for h in HEADS):
        return True
    return any(s.startswith(h) and rx.match(s) and "  " not in s for h, rx in PARTS)


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


def phone(call, online=True, missing=()):
    """The simulated phone: every app of tool_chats.py is installed except `missing`; android/chat ToolRunner.run."""
    if call == "time":
        return "07:42"
    if call == "battery":
        return "64"
    if not call.startswith("open "):
        return "ok"
    name = call[5:].split(" : ")[0].strip()
    labels = [a for a in NEEDS_NET if a not in missing]
    app = name if name in labels else None
    if app is None:
        near = [a for a in labels if name in a or (len(a) >= 4 and a in name)]
        app = min(near, key=len) if near else None
    if app is None:
        best = min(labels, key=lambda a: edits(a, name))
        app = best if edits(best, name) <= max(1, len(name) // 4) else None
    if app is None:
        return "missing"
    return "offline" if NEEDS_NET[app] and not online else "ok"


@torch.no_grad()
def write(m, ctx, dev, max_bytes, allow=None, ends=(1, 2, 3, 4, 5), temperature=0.0, top_k=40, seed=0):
    ids, out = list(ctx), []
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(max_bytes):
        lg = logits_of(m, torch.tensor([(ids + out)[-512:]], device=dev))[-1].cpu()
        lg[0] = -1e9
        if allow is not None:
            ok = [b for b in range(1, 256) if allow(bytes(out).decode("ascii", "ignore"), b)]
            if not ok:
                break
            mask = torch.full_like(lg, -1e9); mask[ok] = 0; lg = lg + mask
        if temperature > 0:
            v, i = torch.topk(lg / temperature, top_k)
            b = int(i[torch.multinomial(torch.softmax(v, -1), 1, generator=g)])
        else:
            b = int(lg.argmax())
        if b in ends:
            break
        out.append(b)
    return bytes(out)


@torch.no_grad()
def turn(m, msg, dev, result_of, seed=0):
    """One message through the brain and the phone -> (call or None, result or None, reply)."""
    ctx = b"\x01" + msg.encode()
    row = logits_of(m, torch.tensor([list(ctx)], device=dev))[-1]
    call = result = None
    if row[4] > row[2]:
        c = write(m, ctx + b"\x04", dev, 90, ends=(5,),
                  allow=lambda s, b: complete(s) if b == 5 else 32 <= b < 127 and prefix(s + chr(b))).decode("ascii", "ignore")
        if complete(c):
            call, result = c, result_of(c)
    if call is None:
        return None, None, write(m, ctx + b"\x02", dev, 160, temperature=0.7, seed=seed).decode("utf-8", "ignore").strip()
    ctx = ctx + b"\x04" + call.encode() + b"\x05" + result.encode() + b"\x02"
    return call, result, write(m, ctx, dev, 160).decode("utf-8", "ignore").strip()


def run(a):
    E = json.loads(os.environ["TD_ARGS"])
    res = json.load(open(os.path.join(E["run"], "result.json")))
    ts.set_extra({"set_watch": ";".join(f"{k}={v}" for k, v in (res.get("extra_watch") or {}).items()),
                  "set_phone": ";".join(f"{k}={v}" for k, v in (res.get("extra_phone") or {}).items())})
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    if E["eval"]:
        allr = [json.loads(x) for x in open(E["eval"], encoding="utf-8")]
        seen, held = [r for r in allr if r.get("seen_app", True)], [r for r in allr if not r.get("seen_app", True)]
        rows = seen[: int(E["n"])] + held[: int(E["n"]) // 2]
    out, lines = {}, []
    for size in E["sizes"].split(","):
        m, _ = ts.build(a, "tf" if res.get("brain") == "tf" else res.get("wiring", "real"), size, int(res.get("wiring_seed", res.get("seed", 1))))
        m.load_state_dict(torch.load(os.path.join(E["run"], size + ".pt"), map_location="cpu"))
        m.ckpt = False
        m.to(dev).eval()
        lines.append(f"==== {size} brain ({sum(p.numel() for p in m.parameters()):,} parameters), run {os.path.basename(os.path.normpath(E['run']))}")
        for k, (msg, online, missing) in enumerate(DEMO):
            call, result, reply = turn(m, msg, dev, lambda c: phone(c, online, missing), seed=k)
            lines.append(f"[network {'on' if online else 'OFF'}{', not installed: ' + ', '.join(missing) if missing else ''}]")
            lines.append(f"  Person:   {msg}")
            if call:
                lines.append(f"  (call)    {call}  ->  {result}")
            lines.append(f"  FlyBrain: {reply}")
        sc = {}
        for r in rows:
            want = r.get("call")
            call, result, reply = turn(m, r["msg"], dev, lambda c: r.get("result", "ok") if c == want else phone(c))
            g = sc.setdefault(("seen" if r.get("seen_app", True) else "heldout") + ("_tool" if want else "_chat"),
                              dict(n=0, decided=0, call_exact=0, reply_ok=0))
            g["n"] += 1
            g["decided"] += (call is not None) == (want is not None)
            if want:
                g["call_exact"] += call == want
                key = ("openq" if r.get("query") and r["result"] == "ok" else "open", r["result"]) if r["kind"] == "open" else None
                val = r["result"] if r["kind"] in ("time", "battery") else want.split(" ", 1)[-1].replace(" min", "")
                ok = call == want and (reply == r["reply"] or (key is not None and reply in [
                    t.format(a=r["app"], q=r.get("query", ""), v=val) for t in REPLY[key][r["lang"]]]))
                g["reply_ok"] += bool(ok)
        out[size] = {k: dict(n=v["n"], right_decision=v["decided"] / v["n"], call_exact=v["call_exact"] / v["n"] if "tool" in k else None,
                             reply_as_written=v["reply_ok"] / v["n"] if "tool" in k else None) for k, v in sc.items()}
        for k, v in out[size].items():
            lines.append(f"score {size} {k}: n {v['n']}, right decision {100 * v['right_decision']:.1f}%" +
                         (f", call exact {100 * v['call_exact']:.1f}%, reply as written {100 * v['reply_as_written']:.1f}%" if "tool" in k else ""))
    text = "\n".join(lines)
    print(text, flush=True)
    open(os.path.join(E["run"], "tool_demo.txt"), "w", encoding="utf-8").write(text + "\n")
    json.dump(out, open(os.path.join(E["run"], "tools_eval.json"), "w"), indent=1)


def selftest():
    assert complete("open zomato : biryani") and complete("alarm 06:30") and complete("timer 10 min") and complete("time")
    assert not complete("open ") and not complete("alarm 6:30") and not complete("open zomato :")
    for c in ("open zomato : paneer tikka", "alarm 23:05", "timer 5 min", "torch off", "battery", "open google maps"):
        assert all(prefix(c[:k]) for k in range(1, len(c) + 1)), c
    assert not prefix("order") and not prefix("alarm 3x") and not prefix("open  z")
    assert phone("open xomato : biryani") == "ok" and phone("open zomato", online=False) == "offline"
    assert phone("open calculator", online=False) == "ok" and phone("open netflix", missing=("netflix",)) == "missing"
    assert phone("open blorptastic") == "missing" and phone("open pinterest", online=False) == "offline"
    print("selftest ok")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["selftest"]:
        selftest(); sys.exit(0)
    E = {"run": argv[0], "eval": "", "n": "600", "sizes": "watch,phone"}
    rest, i = [], 1
    while i < len(argv):
        if argv[i].startswith("--") and argv[i][2:] in E:
            E[argv[i][2:]] = argv[i + 1]; i += 2
        else:
            rest.append(argv[i]); i += 1
    os.environ["TD_ARGS"] = json.dumps(E)
    fm.cmd_params = run
    sys.argv = [sys.argv[0], "params", "--preset", "s-flyformer-1", "--tokenizer", "smol49k"] + rest
    fm.main()
