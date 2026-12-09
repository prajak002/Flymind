#!/usr/bin/env python3
"""
prepare_male_flybrain.py - download the MALE fruit-fly connectome (MaleCNS v1.0, HHMI Janelia
FlyEM / Cambridge / MRC LMB / Google, CC-BY 4.0) and convert it into the files flycolony.py reads.

  python prepare_male_flybrain.py                  # -> data/male_cns
  python prepare_male_flybrain.py my/dir

Source (public, no login): https://male-cns.janelia.org/download/
  body-annotations-male-cns-v1.0-minconf-0.5.feather     (~14 MB)  cell classes / types / sides
  body-neurotransmitters-male-cns-v1.0.feather           (~43 MB)  predicted transmitter per neuron
  connectome-weights-male-cns-v1.0-minconf-0.5.feather   (~1.05 GB) body_pre, body_post, weight

Output (data/male_cns/):
  neurons.csv.gz   idx, bodyId, superclass, class, type, side, nt, role (input / output / other)
  edges.npz        pre, post (int32 neuron idx), syn (synapse count) - every pair with >= 1 synapse;
                   flycolony.py applies its own --min-syn threshold
Neurons kept: every body with a superclass (166,700: brain, optic lobes, ventral nerve cord).
Cite: Berg et al. 2026 (Cell), "Sexual dimorphism in the complete Drosophila male CNS connectome".
"""
import argparse
import os
import urllib.request

import numpy as np
import pandas as pd

BASE = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome"
FILES = {"annotations": "body-annotations-male-cns-v1.0-minconf-0.5.feather",
         "nt": "body-neurotransmitters-male-cns-v1.0.feather",
         "weights": "connectome-weights-male-cns-v1.0-minconf-0.5.feather"}
NT_MAP = {"acetylcholine": "ACH", "gaba": "GABA", "glutamate": "GLUT", "histamine": "HIS",
          "dopamine": "DA", "serotonin": "SER", "octopamine": "OCT"}
# where text enters the colony (sensory periphery) and where it is read out (brain -> body commands)
INPUT_SC = {"cb_sensory", "ol_sensory", "vnc_sensory", "sensory_ascending", "sensory_descending",
            "ascending_neuron", "cb_sensory_tbc", "vnc_sensory_tbc"}
OUTPUT_SC = {"descending_neuron"}


def download(name, raw):
    path = os.path.join(raw, FILES[name])
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        print(f"already present: {path}")
        return path
    url = f"{BASE}/{FILES[name]}"
    print(f"downloading {url}")

    last = [-1]

    def hook(n, bs, total):
        if total > 0:
            pct = int(100 * min(n * bs, total) / total)
            if pct // 5 != last[0]:                     # print every 5%, not every block
                last[0] = pct // 5
                print(f"  {min(n * bs, total) / 1e6:8.1f} / {total / 1e6:.1f} MB ({pct}%)", flush=True)
    urllib.request.urlretrieve(url, path + ".part", hook)
    os.replace(path + ".part", path)
    print()
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="data/male_cns")
    a = ap.parse_args()
    raw = os.path.join(a.out, "raw")
    os.makedirs(raw, exist_ok=True)
    paths = {k: download(k, raw) for k in FILES}

    ann = pd.read_feather(paths["annotations"])
    ann = ann[ann.superclass.notna()].drop_duplicates("bodyId").reset_index(drop=True)
    nt = pd.read_feather(paths["nt"], columns=["body", "consensus_nt", "predicted_nt"])
    ann = ann.merge(nt, left_on="bodyId", right_on="body", how="left")
    # cell-type consensus first; fall back to the neuron's own prediction when the consensus is unclear
    best = ann.consensus_nt.where(ann.consensus_nt.notna() & (ann.consensus_nt != "unclear"), ann.predicted_nt)
    ann["nt"] = best.map(NT_MAP).fillna("UNK")
    ann["role"] = np.where(ann.superclass.isin(INPUT_SC), "input",
                           np.where(ann.superclass.isin(OUTPUT_SC), "output", "other"))
    neurons = pd.DataFrame({"idx": np.arange(len(ann)), "bodyId": ann.bodyId.astype(np.int64),
                            "superclass": ann.superclass.astype(str), "class": ann["class"].fillna("").astype(str),
                            "type": ann["type"].fillna("").astype(str), "side": ann.somaSide.fillna("").astype(str),
                            "nt": ann.nt, "role": ann.role})
    neurons.to_csv(os.path.join(a.out, "neurons.csv.gz"), index=False)
    print(f"neurons: {len(neurons):,}")

    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    d = ds.dataset(paths["weights"], format="feather")
    ids = neurons.bodyId.values
    import pyarrow as pa
    tab = d.to_table(filter=pc.is_in(pc.field("body_pre"), pa.array(ids)) & pc.is_in(pc.field("body_post"), pa.array(ids)))
    pre_b, post_b = tab.column("body_pre").to_numpy(), tab.column("body_post").to_numpy()
    syn = tab.column("weight").to_numpy()
    del tab
    keep = pre_b != post_b
    lut = pd.Series(np.arange(len(ids), dtype=np.int32), index=ids)
    pre = lut.loc[pre_b[keep]].values.astype(np.int32)
    post = lut.loc[post_b[keep]].values.astype(np.int32)
    syn = syn[keep].astype(np.int32)
    np.savez(os.path.join(a.out, "edges.npz"), pre=pre, post=post, syn=syn)

    print(f"connections (>=1 synapse, no self-loops): {len(pre):,}; synapses: {int(syn.sum()):,}")
    for k in (1, 3, 5, 10):
        print(f"  pairs with >= {k:2d} synapses: {(syn >= k).sum():,}")
    print("transmitters:", neurons.nt.value_counts().to_dict())
    print("roles:", neurons.role.value_counts().to_dict())
    print(f"Kenyon cells {(neurons['class'] == 'Kenyon_Cell').sum():,}, MBONs {(neurons['class'] == 'MBON').sum()}, "
          f"DANs {(neurons['class'] == 'DAN').sum()}")
    print(f"\nDone -> {a.out}/neurons.csv.gz, {a.out}/edges.npz   (raw downloads in {raw}, can be deleted)")


if __name__ == "__main__":
    main()
