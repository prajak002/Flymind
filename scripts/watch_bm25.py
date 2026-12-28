#!/usr/bin/env python3
"""FlyBrain Watch retrieval, stage 1: BM25 keyword search with Hindi / Bangla normalisation, scored on MIRACL dev.

Our own implementation (no Lucene), small enough to port to the watch: NFC normalisation, punctuation and danda
removal, nukta folding, optional light suffix stripping. Index = sparse BM25 matrix (docs x terms).
    python scripts/watch_bm25.py --data /workspace/watch/data --lang hi --stem 1
Prints nDCG@10 and Recall@100 on MIRACL v1.0 dev; writes runs_watch/bm25_<lang>_stem<k>.json.
Reference (MIRACL paper, Lucene BM25): nDCG@10 hi 0.458, bn 0.508.
"""
import argparse
import collections
import glob
import gzip
import json
import math
import os
import re
import time
import unicodedata

import numpy as np
import scipy.sparse as sp

PUNCT = re.compile(r"[\s\u0964\u0965\u200c\u200d\.,;:!?\"'()\[\]{}<>«»“”‘’\-–—/\\|_*#@&%^~`=+]+")
NUKTA = {"\u0929": "\u0928", "\u0931": "\u0930", "\u0934": "\u0933", "\u0958": "\u0915", "\u0959": "\u0916",
         "\u095a": "\u0917", "\u095b": "\u091c", "\u095c": "\u0921", "\u095d": "\u0922", "\u095e": "\u092b",
         "\u095f": "\u092f", "\u093c": "", "\u09bc": "", "\u09dc": "\u09a1", "\u09dd": "\u09a2", "\u09df": "\u09af"}
NUKTA_RE = re.compile("|".join(NUKTA))
# longest first; only stripped when at least 2 characters remain
SUFFIX = {
    "hi": ["ियों", "ियाँ", "ाओं", "ाएं", "ाएँ", "ुओं", "ुएं", "ों", "ें", "ाँ", "ां", "ीं", "ता", "ती", "ते", "ना",
           "ने", "नी", "ी", "े", "ा", "ो", "ि", "ु"],
    "bn": ["গুলোর", "গুলির", "গুলো", "গুলি", "দের", "েরা", "য়ের", "টির", "টা", "টি", "ের", "রা", "কে", "তে", "য়",
           "ে", "র", "ি", "া"],
}


# Hindi normaliser in the spirit of Lucene's HindiNormalizer: chandrabindu -> anusvara, long -> short vowel signs,
# candra vowels folded; plus a short stopword list (stem >= 2 only).
HI_FOLD = str.maketrans({"\u0901": "\u0902", "\u0940": "\u093f", "\u0942": "\u0941", "\u0945": "\u0947",
                         "\u0949": "\u094b", "\u0908": "\u0907", "\u090a": "\u0909", "\u090d": "\u090f",
                         "\u0911": "\u0913", "\u0960": "\u090b"})
STOP = {"hi": set("का के की को में से है हैं था थे थी और या पर ने भी तो यह वह इस उस एक कि जो कर किया लिए गया गई".split()),
        "bn": set("এবং ও এই সেই একটি হয় ছিল করে থেকে জন্য সঙ্গে না কি যে তার তিনি এর".split())}


def tokens(text, lang, stem):
    t = unicodedata.normalize("NFC", text).lower()
    t = NUKTA_RE.sub(lambda m: NUKTA[m.group(0)], t)
    if stem >= 2 and lang == "hi":
        t = t.translate(HI_FOLD)
    out = [w for w in PUNCT.split(t) if w]
    if stem >= 2:
        stop = STOP.get(lang, set())
        if lang == "hi":
            stop = {w.translate(HI_FOLD) for w in stop}
        out = [w for w in out if w not in stop]
    if stem:
        sfx = SUFFIX.get(lang, [])
        res = []
        for w in out:
            for s in sfx:
                if w.endswith(s) and len(w) - len(s) >= 2:
                    w = w[: -len(s)]
                    break
            res.append(w)
        out = res
    return out


def load_corpus(data, lang):
    ids, docs = [], []
    for f in sorted(glob.glob(os.path.join(data, "miracl-corpus", f"miracl-corpus-v1.0-{lang}", "*.jsonl.gz"))):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                ids.append(d["docid"])
                docs.append(d["title"] + " " + d["text"])
    return ids, docs


def load_dev(data, lang):
    base = os.path.join(data, "miracl", f"miracl-v1.0-{lang}")
    topics = {}
    for line in open(glob.glob(os.path.join(base, "topics", "*dev*.tsv"))[0], encoding="utf-8"):
        q, text = line.rstrip("\n").split("\t", 1)
        topics[q] = text
    qrels = collections.defaultdict(dict)
    for line in open(glob.glob(os.path.join(base, "qrels", "*dev*.tsv"))[0], encoding="utf-8"):
        q, _, d, r = line.split()
        qrels[q][d] = int(r)
    return topics, qrels


def build(docs, lang, stem, k1=0.9, b=0.4):
    vocab, rows, cols, vals = {}, [], [], []
    lens = np.zeros(len(docs), np.float32)
    for i, d in enumerate(docs):
        c = collections.Counter(tokens(d, lang, stem))
        lens[i] = sum(c.values())
        for w, n in c.items():
            j = vocab.setdefault(w, len(vocab))
            rows.append(i); cols.append(j); vals.append(n)
    tf = sp.csr_matrix((np.asarray(vals, np.float32), (rows, cols)), shape=(len(docs), len(vocab)))
    df = np.bincount(tf.indices, minlength=len(vocab)).astype(np.float32)
    idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
    avg = lens.mean()
    norm = k1 * (1 - b + b * lens / avg)
    tf = tf.tocoo()
    w = tf.data * (k1 + 1) / (tf.data + norm[tf.row]) * idf[tf.col]
    return sp.csr_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=tf.shape).tocsc(), vocab


def ndcg10(ranked, rel):
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:10]))
    ideal = sorted(rel.values(), reverse=True)[:10]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/watch/data")
    ap.add_argument("--lang", default="hi")
    ap.add_argument("--stem", type=int, default=0)
    ap.add_argument("--out", default="runs_watch")
    a = ap.parse_args()
    t0 = time.time()
    ids, docs = load_corpus(a.data, a.lang)
    topics, qrels = load_dev(a.data, a.lang)
    M, vocab = build(docs, a.lang, a.stem)
    t_index = time.time() - t0
    nd, rc, n = 0.0, 0.0, 0
    t1 = time.time()
    for q, text in topics.items():
        rel = {d: r for d, r in qrels.get(q, {}).items() if r > 0}
        if not rel:
            continue
        cols = [vocab[w] for w in tokens(text, a.lang, a.stem) if w in vocab]
        scores = np.asarray(M[:, cols].sum(axis=1)).ravel() if cols else np.zeros(len(ids))
        top = np.argpartition(-scores, 100)[:100]
        top = top[np.argsort(-scores[top])]
        ranked = [ids[i] for i in top]
        nd += ndcg10(ranked, rel)
        rc += len(set(ranked) & set(rel)) / len(rel)
        n += 1
    res = dict(lang=a.lang, stem=a.stem, docs=len(ids), terms=len(vocab), queries=n, ndcg10=nd / n, recall100=rc / n,
               index_seconds=t_index, ms_per_query=1000 * (time.time() - t1) / n, nnz=int(M.nnz))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"bm25_{a.lang}_stem{a.stem}.json"), "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
