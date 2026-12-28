"""Render real neuron skeletons (Janelia male CNS v1.0) as fluorescence-style images: points along every skeleton edge are
accumulated per colour, blurred slightly, given a glow and tone-mapped. No drawing by hand; every line is a traced neuron."""
import csv, gzip, json, os, sys
import numpy as np
try:
    from PIL import Image
except Exception:
    Image = None
from concurrent.futures import ThreadPoolExecutor
try:
    from scipy.ndimage import gaussian_filter
except Exception:
    def gaussian_filter(a, s):
        f = np.fft.rfft2(a); ky = np.fft.fftfreq(a.shape[0])[:, None]; kx = np.fft.rfftfreq(a.shape[1])[None]
        return np.fft.irfft2(f * np.exp(-2 * (np.pi * s) ** 2 * (kx ** 2 + ky ** 2)), a.shape)
ROWS = {r["bodyId"]: r for r in csv.DictReader(gzip.open("/workspace/Flymind/data/male_cns/neurons.csv.gz", "rt"))}
SETS = json.load(open("sets.json"))
STEP = 250.0                                                  # nm between accumulated points along an edge
def load(i):
    p = f"sk/{i}"
    if not os.path.exists(p):
        return None
    d = open(p, "rb").read()
    if len(d) < 8:
        return None
    n, m = np.frombuffer(d[:8], "<u4")
    if n < 2 or len(d) < 8 + 12 * n + 8 * m:
        return None
    v = np.frombuffer(d[8:8 + 12 * n], "<f4").reshape(-1, 3)
    e = np.frombuffer(d[8 + 12 * n:8 + 12 * n + 8 * m], "<u4").reshape(-1, 2)
    a, b = v[e[:, 0]], v[e[:, 1]]
    k = np.maximum(1, np.ceil(np.linalg.norm(b - a, axis=1) / STEP).astype(int))
    if k.max() == 1:
        return a
    t = np.concatenate([np.arange(x) / x for x in np.unique(k)]) if False else None
    rep = np.repeat(np.arange(len(a)), k)
    off = np.arange(len(rep)) - np.repeat(np.cumsum(k) - k, k)
    return a[rep] + (b[rep] - a[rep]) * (off / k[rep])[:, None]
_cache = {}
def pts(i):
    if i not in _cache:
        _cache[i] = load(i)
    return _cache[i]
def image(layers, ax, lim, width, out, zclip=None, gain=1.0, glow=0.45, bg=(4, 9, 18), sig=0.8):
    """layers: list of (ids, rgb 0..1, weight). ax: (horizontal axis, vertical axis). lim: ((h0,h1),(v0,v1)) in nm."""
    (h0, h1), (v0, v1) = lim
    W = width; H = int(round(W * (v1 - v0) / (h1 - h0)))
    acc = np.zeros((H, W, 3), np.float32)
    for ids, rgb, wgt in layers:
        hist = np.zeros((H, W), np.float32)
        for i in ids:
            p = pts(i)
            if p is None:
                continue
            if zclip:
                a, lo, hi = zclip
                p = p[(p[:, a] >= lo) & (p[:, a] <= hi)]
            x = ((p[:, ax[0]] - h0) / (h1 - h0) * W).astype(np.int64); y = ((p[:, ax[1]] - v0) / (v1 - v0) * H).astype(np.int64)
            ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            np.add.at(hist, (y[ok], x[ok]), 1.0)
        hist = np.log1p(hist) * wgt                           # compress dense bundles so single neurites stay visible
        acc += hist[..., None] * np.asarray(rgb, np.float32)
    sharp = np.stack([gaussian_filter(acc[..., c], sig) for c in range(3)], -1)
    halo = np.stack([gaussian_filter(acc[..., c], 9.0 * width / 2400) for c in range(3)], -1)
    img = 1.0 - np.exp(-gain * (sharp + glow * halo))
    img = img ** 0.85
    b = np.asarray(bg, np.float32) / 255.0
    img = b + (1 - b) * img
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    if Image is None:
        out = os.path.splitext(out)[0] + ".npz"; np.savez_compressed(out, a=u8)
    else:
        Image.fromarray(u8).save(out, quality=93)
    print("wrote", out, W, H, flush=True)
def bounds(ids, n=3000):
    P = np.concatenate([pts(i)[::20] for i in ids[:n] if pts(i) is not None])
    return np.percentile(P, [0.2, 99.8], axis=0)
PAL = dict(ol_intrinsic=(0.15, 0.80, 1.0), ol_sensory=(0.15, 0.80, 1.0), visual_projection=(0.40, 0.55, 1.0), visual_centrifugal=(0.40, 0.55, 1.0),
           cb_intrinsic=(1.0, 0.28, 0.66), vnc_intrinsic=(1.0, 0.68, 0.18), cb_sensory=(0.35, 1.0, 0.55), vnc_sensory=(0.35, 1.0, 0.55),
           sensory_ascending=(0.35, 1.0, 0.55), descending_neuron=(1.0, 0.95, 0.80), ascending_neuron=(1.0, 0.95, 0.80),
           vnc_motor=(1.0, 0.35, 0.30), cb_motor=(1.0, 0.35, 0.30))
def by_class(ids, w):
    g = {}
    for i in ids:
        g.setdefault(PAL.get(ROWS[i]["superclass"], (0.7, 0.7, 0.8)), []).append(i)
    return [(v, k, w) for k, v in g.items()]
def lims(ids, ax, zclip=None, pad=0.04):
    P = np.concatenate([pts(i)[::15] for i in ids if pts(i) is not None])
    if zclip:
        P = P[(P[:, zclip[0]] >= zclip[1]) & (P[:, zclip[0]] <= zclip[2])]
    lo, hi = np.percentile(P, [0.3, 99.7], axis=0)
    out = []
    for a in ax:
        d = (hi[a] - lo[a]) * pad
        out.append((lo[a] - d, hi[a] + d))
    return tuple(out)
if __name__ == "__main__":
    mode = sys.argv[1]
    whole = SETS["whole"]
    if mode == "probe":
        pass
    else:
        scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
        want = sys.argv[3].split(",") if len(sys.argv) > 3 else None
        os.makedirs("out", exist_ok=True)
        need = sorted({i for v in SETS.values() for i in v})
        with ThreadPoolExecutor(48) as ex:
            list(ex.map(pts, need))
        BRAIN = (2, 0, 405000)                                 # z clip: the brain, in front of the neck
        GREY = (0.30, 0.40, 0.58)
        back = whole[:5000]
        def go(name, fn):
            if want is None or name in want:
                fn()
        W = lambda w: int(w * scale)
        blim = lims(whole[:3000], (0, 1), BRAIN)
        go("cns", lambda: image(by_class(whole[:9000], 0.16), (0, 2), lims(whole[:3000], (0, 2)), W(2000), "out/cns.jpg", gain=1.0, glow=0.35))
        go("brain", lambda: image(by_class(whole[:12000], 0.16), (0, 1), blim, W(3000), "out/brain.jpg", zclip=BRAIN, gain=1.0, glow=0.35))
        circ = lambda name, layers, **k: go(name, lambda: image([(back, GREY, 0.07)] + layers, (0, 1), blim, W(2400), f"out/{name}.jpg", zclip=BRAIN, glow=0.5, **k))
        circ("mb", [(SETS["kc"][:700], (1.0, 0.70, 0.15), 0.55), (SETS["mbon"], (1.0, 0.35, 0.25), 0.6)])
        circ("dan", [(SETS["dan"], (1.0, 0.25, 0.50), 0.6)])
        circ("cx", [(SETS["cx"][:1200], (0.66, 0.45, 1.0), 0.45)])
        circ("wire", [(SETS["alpn"], (0.15, 0.95, 0.85), 0.5), (SETS["kc"][:500], (1.0, 0.70, 0.15), 0.4)])
        def singles():
            big = lambda f: max((i for i in need if f(ROWS[i]) and pts(i) is not None), key=lambda i: len(pts(i)))
            pick = [("10001", (1.0, 0.95, 0.80)), (big(lambda r: r["class"] == "MBON"), (1.0, 0.45, 0.25)), (big(lambda r: r["class"] == "DAN"), (1.0, 0.25, 0.55)),
                    (big(lambda r: r["superclass"] == "visual_projection"), (0.35, 0.60, 1.0)), (big(lambda r: r["class"] == "CX"), (0.70, 0.50, 1.0)),
                    (big(lambda r: r["class"] == "ALPN"), (0.15, 0.95, 0.85)), (big(lambda r: r["superclass"] == "ascending_neuron"), (0.45, 1.0, 0.55))]
            print("singles", [(i, ROWS[i]["type"], ROWS[i]["superclass"], ROWS[i]["class"]) for i, _ in pick], flush=True)
            image([(whole[:2500], GREY, 0.05)] + [([i], c, 1.6) for i, c in pick], (0, 2), lims(whole[:3000], (0, 2)), W(2000), "out/singles.jpg", gain=1.3, glow=0.6, sig=1.3)
        go("singles", singles)
        print("RENDER_DONE", flush=True)
