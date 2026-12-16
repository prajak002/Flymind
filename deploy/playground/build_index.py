"""Precompute the playground's similar-note index: FlyFormer and transformer vectors for MTSamples train notes.

The vectors are the specialty head's attention-pooled backbone features (unit length, float16). The app loads them
into a FAISS inner-product index at start-up, so it never has to embed the corpus itself.

    python deploy/playground/build_index.py          # writes deploy/playground/assets/mts_index.npz
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts"))
import build_brain_trace as bt  # noqa: E402  (load_model, pooled, ft)


def main():
    out = {}
    mts, _, _ = None, None, None
    tok, fly, ck_f = bt.load_model("flyformer")
    labels = ck_f["labels"]["specialty"]
    mts, _, _ = bt.ft.load_mtsamples(len(labels))
    corpus = mts["train"]
    texts = [c["transcription"] for c in corpus]
    out["fly"] = bt.pooled(tok, fly, ck_f, texts).astype(np.float16)
    del fly
    tr, tm_t, ck_t = bt.load_model("transformer")
    out["transformer"] = bt.pooled(tr, tm_t, ck_t, texts).astype(np.float16)
    np.savez_compressed(os.path.join(HERE, "assets", "mts_index.npz"), **out,
                        specialty=np.array([c["medical_specialty"] for c in corpus]),
                        description=np.array([c["description"][:200] for c in corpus]),
                        sample=np.array([c["sample_name"][:120] if isinstance(c.get("sample_name"), str) else "" for c in corpus]),
                        text=np.array([c["transcription"][:600] for c in corpus]))
    print("indexed", len(corpus), "notes")


if __name__ == "__main__":
    main()
