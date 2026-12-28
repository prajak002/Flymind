#!/usr/bin/env python3
"""Code-mixed byte corpus for FlyBrain Duet (docs/DUET_SPEC.md): English, Hindi, Bangla, Hinglish, Banglish.

Sources (all ODC-By 1.0, approved for FlyBrain Watch on 2026-12-24):
  en    FineWeb-Edu bytes from scripts/device_corpus.py (train.bin / valid.bin of --english)
  hi    FineWeb-2 hin_Deva          bn    FineWeb-2 ben_Beng
  hiL   FineWeb-2 hin_Latn (real romanised Hindi / Hinglish)
  bnL   FineWeb-2 ben_Latn (real romanised Bangla / Banglish), topped up with
  bnR / hiR  rule-romanised copies of *other* native documents (synthetic; reported separately, never in a real-text claim)
Every non-English document passes an adult-content blocklist (romanised and native script), a spam filter (URL density,
script purity for Latin-script sets, minimum length) and exact de-duplication on its first 300 bytes.
    python scripts/chat_corpus.py --english /workspace/tiny/runs_tiny/data --out runs_duet/data
-> train.bin (blocks concatenated; windows are sampled uniformly, so the mix is the byte share),
   valid_<set>.bin for en hi bn hiL bnL bnR, valid.bin (all valid sets concatenated), corpus.json
"""
import argparse
import hashlib
import json
import os
import re
import unicodedata

REPO = "HuggingFaceFW/fineweb-2"

# ----------------------------------------------------------------------------- filters
BAD_LATN = r"""sex|sexy|sexi|porn|porno|xxx|nude|chudai|chudi|chodo|choda|chod|chodne|chodna|chut|choot|lund|lauda|loda|
gaand|gand\s?mar|nangi|nanga|randi|bhosda|bhosdi|bhosdike|antarvasna|kamukta|chudakkad|hawas|desi\s?kahani|
choti\s?golpo|chodar|chodachudi|chudachudi|magi|voda|guder|boudi\s?choda|escort|call\s?girls?|viagra|casino|betting"""
BAD_NATIVE = ["चुदाई", "चूत", "लंड", "सेक्स", "अन्तर्वासना", "अंतर्वासना", "कामुकता", "नंगी", "चोद", "रंडी", "भोसड",
              "চোদা", "চুদ", "গুদ", "ধোন", "সেক্স", "চটি", "বাঁড়া", "মাগী", "পর্ন"]
BAD_RE = re.compile(r"\b(?:" + "".join(BAD_LATN.split()) + r")\b", re.I)
URL_RE = re.compile(r"https?://|www\.|\.com\b|\.in\b|\.html?\b", re.I)


def clean(t):
    t = unicodedata.normalize("NFC", t).replace("\u200c", "").replace("\u200d", "").strip()
    return re.sub(r"\n{3,}", "\n\n", t)


def ok(t, latin):
    if len(t) < 200 or BAD_RE.search(t) or any(w in t for w in BAD_NATIVE):
        return False
    if len(URL_RE.findall(t)) * 500 > len(t) * 2:                       # more than 2 URL-ish marks per 500 chars
        return False
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return False
    asc = sum(c.isascii() for c in letters) / len(letters)
    return asc > 0.85 if latin else asc < 0.3


# ----------------------------------------------------------------------------- casual romaniser
# Devanagari and Bengali share one Unicode layout (Bengali = Devanagari + 0x80), so one table serves both; the
# per-language differences are the inherent vowel (a / o), v -> b and ya -> j in Bangla.
CONS = {0x15: "k", 0x16: "kh", 0x17: "g", 0x18: "gh", 0x19: "n", 0x1A: "ch", 0x1B: "chh", 0x1C: "j", 0x1D: "jh",
        0x1E: "n", 0x1F: "t", 0x20: "th", 0x21: "d", 0x22: "dh", 0x23: "n", 0x24: "t", 0x25: "th", 0x26: "d",
        0x27: "dh", 0x28: "n", 0x2A: "p", 0x2B: "ph", 0x2C: "b", 0x2D: "bh", 0x2E: "m", 0x2F: "y", 0x30: "r",
        0x32: "l", 0x33: "l", 0x35: "v", 0x36: "sh", 0x37: "sh", 0x38: "s", 0x39: "h",
        0x58: "q", 0x59: "kh", 0x5A: "g", 0x5B: "z", 0x5C: "r", 0x5D: "rh", 0x5E: "f", 0x5F: "y"}
VOW = {0x05: "a", 0x06: "aa", 0x07: "i", 0x08: "ee", 0x09: "u", 0x0A: "oo", 0x0B: "ri", 0x0F: "e", 0x10: "ai",
       0x13: "o", 0x14: "au"}
MATRA = {0x3E: "a", 0x3F: "i", 0x40: "i", 0x41: "u", 0x42: "u", 0x43: "ri", 0x47: "e", 0x48: "ai", 0x4B: "o",
         0x4C: "au"}
SIGN = {0x01: "n", 0x02: "n", 0x03: "h", 0x64: ".", 0x65: "."}


def romanise(text, lang):
    base = 0x0980 if lang == "bn" else 0x0900
    schwa = "o" if lang == "bn" else "a"
    out, i, n = [], 0, len(text)
    while i < n:
        cp = ord(text[i]) - base
        if text[i] in "\u0964\u0965":                                  # danda (Bangla text uses the Devanagari one)
            out.append("."); i += 1
            continue
        if not (0 <= cp < 0x80):
            out.append(text[i]); i += 1
            continue
        if cp in CONS:
            c = CONS[cp]
            if lang == "bn":
                c = {"v": "b", "y": "j"}.get(c, c) if cp in (0x2F, 0x35) else c
                if cp == 0x5F:
                    c = "y"
            j = i + 1
            if j < n and ord(text[j]) - base == 0x3C:                  # nukta
                if lang == "bn" and cp == 0x2F:                        # য + nukta = য় (ya), not za
                    c = "y"
                else:
                    c = {"k": "q", "kh": "kh", "g": "g", "j": "z", "d": "r", "dh": "rh", "ph": "f"}.get(c, c)
                j += 1
            nxt = ord(text[j]) - base if j < n else -1
            if nxt in MATRA:
                out.append(c + MATRA[nxt]); j += 1
            elif nxt == 0x4D:                                          # virama: no vowel
                out.append(c); j += 1
            else:                                                      # inherent vowel, dropped at word end
                end = j >= n or not (0 <= ord(text[j]) - base < 0x80) or ord(text[j]) - base in SIGN
                out.append(c if end else c + schwa)
            i = j
        elif cp in VOW:
            out.append(VOW[cp]); i += 1
        elif cp in SIGN:
            out.append(SIGN[cp]); i += 1
        elif 0x66 <= cp <= 0x6F:
            out.append(str(cp - 0x66)); i += 1
        elif cp == 0x4E and lang == "bn":                              # khanda ta
            out.append("t"); i += 1
        else:
            i += 1
    return "".join(out)


# ----------------------------------------------------------------------------- reading
def docs(fs, path):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(fs.open(f"datasets/{REPO}/{path}", "rb", block_size=8 << 20), buffer_size=4 << 20, pre_buffer=False)
    for rb in pf.iter_batches(batch_size=500, columns=["text"]):
        yield from rb.column(0).to_pylist()


def collect(it, n_bytes, latin, seen, stats, transform=None):
    out, size = [], 0
    for t in it:
        stats["seen"] += 1
        t = clean(t)
        if not ok(t, latin and transform is None):
            stats["dropped"] += 1
            continue
        h = hashlib.md5(t[:300].encode()).digest()
        if h in seen:
            stats["dup"] += 1
            continue
        seen.add(h)
        if transform is not None:
            t = transform(t)
        b = t.encode("utf-8") + b"\n\n"
        out.append(b); size += len(b)
        if size >= n_bytes:
            break
    return b"".join(out)[:n_bytes]


def char_cut(b):
    return b.decode("utf-8", "ignore").encode("utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--english", default="/workspace/tiny/runs_tiny/data")
    ap.add_argument("--out", default="runs_duet/data")
    ap.add_argument("--mb", default="en=80,hi=64,bn=64,hiL=64,bnL=48", help="training MB per set")
    ap.add_argument("--valid-mb", type=float, default=2)
    a = ap.parse_args()
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    mb = {k: float(v) for k, v in (x.split("=") for x in a.mb.split(","))}
    M, nv = lambda k: int(mb[k] * 2**20), int(a.valid_mb * 2**20)
    os.makedirs(a.out, exist_ok=True)
    train, valid, info = {}, {}, {"license": "ODC-By 1.0 (FineWeb-Edu, FineWeb-2)", "sets": {}}
    train["en"] = char_cut(open(os.path.join(a.english, "train.bin"), "rb").read()[:M("en")])
    valid["en"] = char_cut(open(os.path.join(a.english, "valid.bin"), "rb").read()[:nv])
    for lang, cfg in (("hi", "hin_Deva"), ("bn", "ben_Beng")):
        st, seen = {"seen": 0, "dropped": 0, "dup": 0}, set()
        it = docs(fs, f"data/{cfg}/train/000_00000.parquet")
        train[lang] = char_cut(collect(it, M(lang), False, seen, st))
        if lang == "bn":                                               # different documents, romanised, for Banglish top-up
            # later documents of the same file, romanised; trimmed below to whatever real Banglish lacks
            train["bnR"] = char_cut(collect(it, M("bnL"), False, seen, st, lambda t: romanise(t, "bn")))
        sv = {"seen": 0, "dropped": 0, "dup": 0}
        valid[lang] = char_cut(collect(docs(fs, f"data/{cfg}/test/000_00000.parquet"), nv, False, set(), sv))
        if lang == "bn":
            valid["bnR"] = char_cut(romanise(valid["bn"].decode("utf-8"), "bn").encode("utf-8"))[:nv]
        info["sets"][lang] = {"train_filter": st, "valid_filter": sv}
        print(lang, len(train[lang]), st, flush=True)
    for key, cfg in (("hiL", "hin_Latn"), ("bnL", "ben_Latn")):
        st, sv = {"seen": 0, "dropped": 0, "dup": 0}, {"seen": 0, "dropped": 0, "dup": 0}
        train[key] = char_cut(collect(docs(fs, f"data/{cfg}/train/000_00000.parquet"), M(key), True, set(), st))
        valid[key] = char_cut(collect(docs(fs, f"data/{cfg}/test/000_00000.parquet"), nv, True, set(), sv))
        info["sets"][key] = {"train_filter": st, "valid_filter": sv}
        print(key, len(train[key]), st, len(valid[key]), sv, flush=True)
    short = M("bnL") - len(train["bnL"])                               # real Banglish is scarce: top up with romanised
    train["bnR"] = char_cut(train["bnR"][:max(0, short)])
    order = ["en", "hi", "bn", "hiL", "bnL", "bnR"]
    open(os.path.join(a.out, "train.bin"), "wb").write(b"".join(train[k] for k in order))
    vorder = ["en", "hi", "bn", "hiL", "bnL", "bnR"]
    for k in vorder:
        open(os.path.join(a.out, f"valid_{k}.bin"), "wb").write(valid[k])
    open(os.path.join(a.out, "valid.bin"), "wb").write(b"".join(valid[k] for k in vorder if k != "bnR"))
    tot = sum(len(train[k]) for k in order)
    info["train"] = {k: {"bytes": len(train[k]), "share": len(train[k]) / tot} for k in order}
    info["valid"] = {k: len(valid[k]) for k in vorder}
    info["train_bytes"] = tot
    info["samples"] = {k: train[k][:300].decode("utf-8", "ignore") for k in order}
    json.dump(info, open(os.path.join(a.out, "corpus.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in info.items() if k != "samples"}, indent=1))


if __name__ == "__main__":
    main()
