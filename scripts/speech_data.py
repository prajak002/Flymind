#!/usr/bin/env python3
"""Speech data for FlyBrain-ASR (docs/DISTILL_SPEC.md, speech line), in the layout scripts/flyasr.py reads:
<out>/<split>.pcm (int16 mono 16 kHz, utterances concatenated) and <out>/<split>.jsonl, one row per utterance
{"off": first sample, "n": samples, "text": ..., "set": ...}.

    python scripts/speech_data.py fleurs --lang hi_in --tag hi --raw R --out D     # fleurs_hi_train / _dev / _test
    python scripts/speech_data.py merge --out D --name train fleurs_hi_train fleurs_en_train
    python scripts/speech_data.py info --out D

fleurs  google/fleurs, the per-language files data/<lang>/<split>.tsv and data/<lang>/audio/<split>.tar.gz. The text
        is the `transcription` column (FLEURS' own normalised text); flyasr.py normalises it again in the same way for
        every set. Rows without audio, and audio without a row, are counted and left out.
merge   concatenates splits into one (offsets shifted); the source splits are kept.
"""
import argparse
import io
import json
import os
import tarfile

import numpy as np

SR = 16000


def to_16k_mono(data, sr):
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SR:
        import torch
        import torchaudio
        data = torchaudio.functional.resample(torch.from_numpy(np.asarray(data, dtype=np.float32)), sr, SR).numpy()
    if data.dtype != np.int16:
        data = (np.clip(np.asarray(data, dtype=np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)
    return data


def cmd_fleurs(a):
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    os.makedirs(a.out, exist_ok=True)
    for split in ("train", "dev", "test"):
        name = f"fleurs_{a.tag}_{split}"
        if os.path.exists(os.path.join(a.out, name + ".jsonl")):
            print("already done:", name); continue
        tsv = hf_hub_download("google/fleurs", f"data/{a.lang}/{split}.tsv", repo_type="dataset", local_dir=a.raw)
        tar = hf_hub_download("google/fleurs", f"data/{a.lang}/audio/{split}.tar.gz", repo_type="dataset", local_dir=a.raw)
        text = {}
        for line in open(tsv, encoding="utf-8"):
            c = line.rstrip("\n").split("\t")
            if len(c) >= 4:
                text[c[1]] = c[3]
        rows, off, no_text, resampled = [], 0, 0, 0
        with open(os.path.join(a.out, name + ".pcm.tmp"), "wb") as pcm, tarfile.open(tar) as tf:
            for m in tf:
                if not m.isfile() or not m.name.endswith(".wav"):
                    continue
                key = os.path.basename(m.name)
                if key not in text:
                    no_text += 1; continue
                data, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="int16" )
                resampled += sr != SR
                if sr != SR or data.ndim > 1:
                    data = to_16k_mono(data.astype(np.float32) / 32768.0, sr)
                pcm.write(data.tobytes())
                rows.append(dict(off=off, n=len(data), text=text.pop(key), set=f"fleurs_{a.tag}", id=key)); off += len(data)
        os.replace(os.path.join(a.out, name + ".pcm.tmp"), os.path.join(a.out, name + ".pcm"))
        with open(os.path.join(a.out, name + ".jsonl"), "w", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
        print(f"{name}: {len(rows):,} utterances, {off / SR / 3600:.2f} hours; {no_text} audio files without a row, "
              f"{len(text)} rows without audio, {resampled} resampled", flush=True)
        if a.keep_raw == 0:
            os.remove(tar)


def read_rows(out, name):
    return [json.loads(l) for l in open(os.path.join(out, name + ".jsonl"), encoding="utf-8") if l.strip()]


def cmd_merge(a):
    rows, off = [], 0
    with open(os.path.join(a.out, a.name + ".pcm.tmp"), "wb") as pcm:
        for part in a.parts:
            src = np.memmap(os.path.join(a.out, part + ".pcm"), dtype=np.int16, mode="r")
            for r in read_rows(a.out, part):
                rows.append(dict(r, off=r["off"] + off))
            for i in range(0, len(src), 1 << 26):
                pcm.write(np.asarray(src[i:i + (1 << 26)]).tobytes())
            off += len(src)
    os.replace(os.path.join(a.out, a.name + ".pcm.tmp"), os.path.join(a.out, a.name + ".pcm"))
    with open(os.path.join(a.out, a.name + ".jsonl"), "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print(f"{a.name}: {len(rows):,} utterances, {off / SR / 3600:.2f} hours from {a.parts}")


def cmd_info(a):
    for f in sorted(os.listdir(a.out)):
        if f.endswith(".jsonl"):
            rows = read_rows(a.out, f[:-6])
            n = sum(r["n"] for r in rows)
            size = os.path.getsize(os.path.join(a.out, f[:-6] + ".pcm")) // 2
            sets = sorted({r["set"] for r in rows})
            print(f"{f[:-6]}: {len(rows):,} utterances, {n / SR / 3600:.2f} hours, sets {sets}, "
                  f"pcm samples {'match' if size == n else 'DO NOT MATCH'}; e.g. {rows[0]['text'][:70]!r}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fleurs"); p.add_argument("--lang", required=True); p.add_argument("--tag", required=True)
    p.add_argument("--raw", required=True); p.add_argument("--out", required=True); p.add_argument("--keep-raw", type=int, default=0)
    p = sub.add_parser("merge"); p.add_argument("--out", required=True); p.add_argument("--name", required=True); p.add_argument("parts", nargs="+")
    p = sub.add_parser("info"); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"fleurs": cmd_fleurs, "merge": cmd_merge, "info": cmd_info}[a.cmd](a)


if __name__ == "__main__":
    main()
