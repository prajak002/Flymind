#!/usr/bin/env python3
"""Task sets for stage A of docs/DISTILL_SPEC.md, and the opening lines for stage B.

From the permissive dialogue sets of corpus v3 (Samvaad, Gooftagoo, OASST English, IndicTalk Hindi), each conversation
is labelled hi / hing / en by its text (scripts/distill_common.py); mixed and other-language conversations are left out.
Per task, by sha1 of the first turn (so the split does not depend on file order):
  <task>_eval.jsonl    500 conversations, used only to measure
  <task>_calib.jsonl   2,000 other conversations: importance scores and the recovery fine-tune
  openings_<task>.txt  person turns of 2..80 bytes from every conversation that is not in the eval set
Conversations are cut to their first --max-turns turns and must end on a reply; turns over --max-turn bytes end them.
    python scripts/distill_sets.py --raw /workspace/chat/raw --out /workspace/distill/sets
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dialogue_corpus as dc
from distill_common import TASKS, lang_of, turn_script_ok, write_jsonl


def trim(turns, max_turns, max_turn):
    out = []
    for bot, t in turns:
        if not t or len(t.encode("utf-8")) > max_turn or (not out and bot) or (out and out[-1][0] == bot):
            break
        out.append((bool(bot), t))
        if len(out) == max_turns:
            break
    if out and not out[-1][0]:
        out.pop()
    return out if len(out) >= 2 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n-eval", type=int, default=500); ap.add_argument("--n-calib", type=int, default=2000)
    ap.add_argument("--max-turns", type=int, default=6); ap.add_argument("--max-turn", type=int, default=600)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gens = [dc.samvaad(a.raw), dc.gooftagoo(a.raw), dc.oasst(a.raw), dc.indictalk(a.raw, "hindi", "hi")]
    convs, seen, stats = {t: [] for t in TASKS}, set(), {}
    for gen in gens:
        for src, turns in gen:
            st = stats.setdefault(src, dict(seen=0, short=0, dup=0, mixed=0, hi=0, hing=0, en=0))
            st["seen"] += 1
            turns = trim(turns, a.max_turns, a.max_turn)
            if turns is None:
                st["short"] += 1; continue
            lang = lang_of(" ".join(t for _, t in turns))
            if lang not in TASKS:
                st["mixed"] += 1; continue
            h = hashlib.sha1(("distill|" + turns[0][1]).encode("utf-8")).hexdigest()
            if h in seen:
                st["dup"] += 1; continue
            seen.add(h); st[lang] += 1
            convs[lang].append(dict(h=h, src=src, turns=[[int(b), t] for b, t in turns]))
    info = {"sources": stats, "tasks": {}}
    for task in TASKS:
        rows = sorted(convs[task], key=lambda r: r["h"])
        ev, cal, rest = rows[:a.n_eval], rows[a.n_eval:a.n_eval + a.n_calib], rows[a.n_eval:]
        write_jsonl(os.path.join(a.out, f"{task}_eval.jsonl"), ev)
        write_jsonl(os.path.join(a.out, f"{task}_calib.jsonl"), cal)
        opens, got = [], set()
        for r in rest:
            for bot, t in r["turns"]:
                t = " ".join(t.split())
                if not bot and 2 <= len(t.encode("utf-8")) <= 80 and turn_script_ok(t, task) and t.lower() not in got:
                    got.add(t.lower()); opens.append(t)
        with open(os.path.join(a.out, f"openings_{task}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(opens) + "\n")
        by_src = {}
        for r in ev + cal:
            by_src[r["src"]] = by_src.get(r["src"], 0) + 1
        info["tasks"][task] = dict(conversations=len(rows), eval=len(ev), calib=len(cal), openings=len(opens),
                                   eval_calib_by_source=by_src)
        print(f"{task}: {len(rows):,} conversations -> eval {len(ev)}, calib {len(cal)}, openings {len(opens):,}; "
              f"eval+calib by source {by_src}", flush=True)
        if len(ev) < a.n_eval or len(cal) < a.n_calib:
            print(f"  NOTE {task}: fewer conversations than the spec asks for", flush=True)
    json.dump(info, open(os.path.join(a.out, "sets.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
