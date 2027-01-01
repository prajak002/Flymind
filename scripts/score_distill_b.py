#!/usr/bin/env python3
"""Stage B table of docs/DISTILL_SPEC.md from the run folders (runs_b/<arm>-s<seed>, possibly copied from two boxes).

Per arm: everyday margin over a wrong message (all 150 messages and per language), held-out human dialogue reply
bits/byte, and the share of replies the model judge called on-topic, each as mean and lowest to highest seed.
Then the reading rule of the spec for pairs of arms: a gap under the spread of the seeds is a tie.
    python scripts/score_distill_b.py <dir> [<dir> ...] [--md]
Reads <run>/everyday.json, result.json and, when present, replies_judged2.json (judge version 2) or
replies_judged.json. Nothing is computed from the models.
"""
import glob
import json
import os
import re
import sys

HUMAN = ("it_hiR", "gf_hiR", "sv_lat", "en_daily", "oa_en", "it_hiN", "sv_hi")
PAIRS = (("E5", "E5-shuf"), ("E5", "E5-tf"), ("E5", "E5c"), ("E4", "E5"))


def judged(path):
    """Share of the 150 replies per brain the model judge called on-topic (teacher_generate.py judge)."""
    if not os.path.exists(path):
        return None
    j = json.load(open(path, encoding="utf-8"))
    out = {size: (j.get("scores", j).get(f"{size}_all") or {}).get("on_topic") for size in ("watch", "phone")}
    return out if all(isinstance(x, (int, float)) for x in out.values()) else None


def load(dirs):
    arms = {}
    for d in dirs:
        for ev in sorted(glob.glob(os.path.join(d, "*", "everyday.json"))):
            run = os.path.dirname(ev)
            m = re.match(r"(.+)-s(\d+)$", os.path.basename(run))
            if not m or not os.path.exists(os.path.join(run, "result.json")):
                continue
            e, r = json.load(open(ev)), json.load(open(os.path.join(run, "result.json")))
            row = {"seed": int(m.group(2))}
            for size in ("watch", "phone"):
                row[f"{size}_all"] = 100 * e[f"{size}_all"]["margin"]
                for lang in ("hing", "hi", "en"):
                    row[f"{size}_{lang}"] = 100 * e[f"{size}_{lang}"]["margin"]
                hs = [r["sets"][h][f"{size}_reply_bpb"] for h in HUMAN if h in r["sets"] and f"{size}_reply_bpb" in r["sets"][h]]
                if hs:
                    row[f"{size}_human"] = sum(hs) / len(hs)
            jd = judged(os.path.join(run, "replies_judged2.json")) or judged(os.path.join(run, "replies_judged.json"))
            if jd:
                row["watch_judge"], row["phone_judge"] = 100 * jd["watch"], 100 * jd["phone"]
            arms.setdefault(m.group(1), []).append(row)
    return arms


def stat(rows, key):
    v = [r[key] for r in rows if key in r]
    return (sum(v) / len(v), min(v), max(v), len(v)) if v else None


def cell(s, nd=1):
    return "" if s is None else f"{s[0]:.{nd}f} ({s[1]:.{nd}f} to {s[2]:.{nd}f})"


def main():
    dirs = [x for x in sys.argv[1:] if not x.startswith("--")]
    arms = load(dirs)
    cols = [("watch_all", "margin watch %", 1), ("phone_all", "margin phone %", 1), ("phone_hing", "phone Hinglish %", 1),
            ("phone_hi", "phone Hindi %", 1), ("phone_en", "phone English %", 1),
            ("watch_human", "human reply bits/byte watch", 3), ("phone_human", "human reply bits/byte phone", 3),
            ("watch_judge", "judged on-topic watch %", 1), ("phone_judge", "judged on-topic phone %", 1)]
    print("| arm | seeds | " + " | ".join(c[1] for c in cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for arm in sorted(arms):
        rows = arms[arm]
        print(f"| {arm} | {len(rows)} | " + " | ".join(cell(stat(rows, k), nd) for k, _, nd in cols) + " |")
    print("\nmean (lowest to highest seed). Reading rule: a gap under the spread of the seeds is a tie.")
    for a, b in PAIRS:
        if a not in arms or b not in arms:
            continue
        for key, name, nd in cols:
            sa, sb = stat(arms[a], key), stat(arms[b], key)
            if not sa or not sb or key not in ("watch_all", "phone_all", "watch_human", "phone_human", "phone_judge"):
                continue
            gap, spread = sa[0] - sb[0], max(sa[2] - sa[1], sb[2] - sb[1])
            verdict = "tie" if abs(gap) <= spread else f"{a if (gap > 0) != ('bits' in name) else b} better"
            print(f"{a} vs {b}, {name}: gap {gap:+.{nd}f}, seed spread {spread:.{nd}f} ({sa[3]} and {sb[3]} seeds): {verdict}")


if __name__ == "__main__":
    main()
