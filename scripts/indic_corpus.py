#!/usr/bin/env python3
"""Trilingual byte corpus (English, Hindi, Bangla) for the multi-brain experiment (docs/MULTIBRAIN_SPEC.md).

English: FineWeb-Edu bytes already built by scripts/device_corpus.py (ODC-By), taken from its train.bin / valid.bin.
Hindi (hin_Deva) and Bangla (ben_Beng): FineWeb-2 (HuggingFaceFW/fineweb-2, ODC-By); training text from the first
train parquet, held-out text from the language's test split. Documents are UTF-8 bytes separated by a blank line;
every cut is moved back to a UTF-8 character boundary.
    python scripts/indic_corpus.py --english runs_tiny/data --out runs_indic/data --train-mb 128,96,96 --valid-mb 4
-> train.bin (en, hi, bn blocks concatenated; windows are sampled uniformly, so the mix is the byte share),
   valid_<lang>.bin, valid.bin (the three valid files concatenated), corpus.json (sizes, bytes per character)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq

REPO = "HuggingFaceFW/fineweb-2"
LANGS = {"hi": "hin_Deva", "bn": "ben_Beng"}


def char_cut(b):
    """Drop a trailing partial UTF-8 character."""
    i = len(b)
    while i > 0 and (b[i - 1] & 0xC0) == 0x80:
        i -= 1
    if i > 0 and b[i - 1] >= 0xC0:
        need = 2 if b[i - 1] < 0xE0 else 3 if b[i - 1] < 0xF0 else 4
        return b if len(b) - (i - 1) == need else b[:i - 1]
    return b


def take(fs, path, n_bytes):
    pf = pq.ParquetFile(fs.open(f"datasets/{REPO}/{path}", "rb", block_size=8 << 20), buffer_size=4 << 20, pre_buffer=False)
    out, docs, size = [], 0, 0
    for rb in pf.iter_batches(batch_size=500, columns=["text"]):
        for t in rb.column(0).to_pylist():
            b = t.strip().encode("utf-8") + b"\n\n"
            out.append(b); docs += 1; size += len(b)
            if size >= n_bytes:
                return char_cut(b"".join(out)[:n_bytes]), docs
    return b"".join(out), docs


def chars_per_byte(b):
    return len(b.decode("utf-8", "ignore")) / max(1, len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--english", default="runs_tiny/data", help="dir with FineWeb-Edu train.bin / valid.bin")
    ap.add_argument("--out", default="runs_indic/data")
    ap.add_argument("--train-mb", default="128,96,96", help="en,hi,bn")
    ap.add_argument("--valid-mb", type=float, default=4)
    a = ap.parse_args()
    mb = dict(zip(("en", "hi", "bn"), (float(x) for x in a.train_mb.split(","))))
    nv = int(a.valid_mb * 2**20)
    os.makedirs(a.out, exist_ok=True)
    fs = HfFileSystem()
    train, valid, info = {}, {}, {"sources": {}, "license": "ODC-By 1.0 (FineWeb-Edu, FineWeb-2)", "langs": {}}
    en_tr = open(os.path.join(a.english, "train.bin"), "rb").read()
    en_va = open(os.path.join(a.english, "valid.bin"), "rb").read()
    train["en"], valid["en"] = char_cut(en_tr[:int(mb["en"] * 2**20)]), char_cut(en_va[:nv])
    info["sources"]["en"] = "HuggingFaceFW/fineweb-edu/sample/10BT via " + a.english
    for lang, cfg in LANGS.items():
        tr_path, va_path = f"data/{cfg}/train/000_00000.parquet", f"data/{cfg}/test/000_00000.parquet"
        train[lang], ntd = take(fs, tr_path, int(mb[lang] * 2**20))
        valid[lang], nvd = take(fs, va_path, nv)
        info["sources"][lang] = {"train": f"{REPO}/{tr_path}", "valid": f"{REPO}/{va_path}", "train_docs": ntd, "valid_docs": nvd}
        print(lang, len(train[lang]), "train bytes", len(valid[lang]), "valid bytes", flush=True)
    order = ("en", "hi", "bn")
    open(os.path.join(a.out, "train.bin"), "wb").write(b"".join(train[l] for l in order))
    for l in order:
        open(os.path.join(a.out, f"valid_{l}.bin"), "wb").write(valid[l])
    open(os.path.join(a.out, "valid.bin"), "wb").write(b"".join(valid[l] for l in order))
    tot = sum(len(train[l]) for l in order)
    for l in order:
        info["langs"][l] = {"train_bytes": len(train[l]), "train_share": len(train[l]) / tot, "valid_bytes": len(valid[l]),
                            "chars_per_byte_valid": chars_per_byte(valid[l])}
    info["train_bytes"], info["valid_bytes"] = tot, sum(len(valid[l]) for l in order)
    json.dump(info, open(os.path.join(a.out, "corpus.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
