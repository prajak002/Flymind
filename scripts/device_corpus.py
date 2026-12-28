#!/usr/bin/env python3
"""Byte corpus for on-device training: FineWeb-Edu (public, ODC-By), the same source as the box runs.

Validation comes from the first parquet file, which flymind.py also holds out for evaluation; training text
comes from the next file. Documents are UTF-8 bytes separated by a blank line.
    python scripts/device_corpus.py --out runs_phone/device --train-mb 16 --valid-mb 1
-> train.bin, valid.bin (raw bytes), corpus.json (sizes, source files, document counts)
"""
import argparse
import json
import os

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

REPO, PATH = "HuggingFaceFW/fineweb-edu", "sample/10BT"


def take(fs, f, n_bytes):
    pf = pq.ParquetFile(fs.open(f"datasets/{REPO}/{f}", "rb", block_size=8 << 20), buffer_size=4 << 20, pre_buffer=False)
    out, docs, size = [], 0, 0
    for rb in pf.iter_batches(batch_size=500, columns=["text"]):
        for t in rb.column(0).to_pylist():
            b = t.strip().encode("utf-8") + b"\n\n"
            out.append(b)
            docs += 1
            size += len(b)
            if size >= n_bytes:
                return b"".join(out)[:n_bytes], docs
    return b"".join(out), docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_phone/device")
    ap.add_argument("--train-mb", type=float, default=16)
    ap.add_argument("--valid-mb", type=float, default=1)
    a = ap.parse_args()
    files = sorted(x.path for x in HfApi().list_repo_tree(REPO, repo_type="dataset", path_in_repo=PATH, recursive=True)
                   if x.path.endswith(".parquet"))
    fs = HfFileSystem()
    os.makedirs(a.out, exist_ok=True)
    valid, nv = take(fs, files[0], int(a.valid_mb * 2**20))
    train, nt = take(fs, files[1], int(a.train_mb * 2**20))
    open(os.path.join(a.out, "valid.bin"), "wb").write(valid)
    open(os.path.join(a.out, "train.bin"), "wb").write(train)
    info = {"source": f"{REPO}/{PATH}", "license": "ODC-By 1.0", "valid_file": files[0], "train_file": files[1],
            "valid_bytes": len(valid), "valid_docs": nv, "train_bytes": len(train), "train_docs": nt}
    json.dump(info, open(os.path.join(a.out, "corpus.json"), "w"), indent=1)
    print(info)


if __name__ == "__main__":
    main()
