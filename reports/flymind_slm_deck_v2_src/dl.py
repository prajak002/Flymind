"""Download public neuron skeletons of the Janelia male CNS v1.0 (neuroglancer precomputed, one file per body)."""
import csv, gzip, os, random, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
B = "https://storage.googleapis.com/flyem-male-cns/v1.0/segmentation/skeletons-malecns/skeletons-precomputed/"
rows = list(csv.DictReader(gzip.open("/workspace/Flymind/data/male_cns/neurons.csv.gz", "rt")))
random.seed(0)
def pick(f, n):
    r = [x["bodyId"] for x in rows if f(x)]
    random.shuffle(r)
    return r[:n]
sets = dict(
    whole=pick(lambda x: True, 16000),
    kc=pick(lambda x: x["class"] == "Kenyon_Cell", 1500),
    mbon=pick(lambda x: x["class"] == "MBON", 200),
    dan=pick(lambda x: x["class"] == "DAN", 400),
    cx=pick(lambda x: x["class"] == "CX", 2950),
    dn=pick(lambda x: x["superclass"] == "descending_neuron", 500),
    alpn=pick(lambda x: x["class"] == "ALPN", 700),
)
import json
json.dump(sets, open("sets.json", "w"))
ids = sorted({i for v in sets.values() for i in v})
os.makedirs("sk", exist_ok=True)
def get(i):
    p = f"sk/{i}"
    if os.path.exists(p):
        return 1
    for _ in range(3):
        try:
            d = urllib.request.urlopen(B + i, timeout=30).read()
            open(p, "wb").write(d)
            return 1
        except Exception as e:
            err = e
    return 0
with ThreadPoolExecutor(96) as ex:
    ok = sum(ex.map(get, ids))
print("DL_DONE", ok, "of", len(ids))
