import json, os
import numpy as np
from PIL import Image, ImageDraw
BG = (4, 9, 18)
os.makedirs("a", exist_ok=True)
sizes = {}
def save(im, name, q=88):
    p = f"a/{name}"
    im.save(p, quality=q) if name.endswith(".jpg") else im.save(p, optimize=True)
    sizes[name] = im.size
# hero: brain pushed right, left side fades to the background for the title
W, H = 2400, 1350
b = Image.open("img/brain.jpg").convert("RGB")
bw = 1720
b = b.resize((bw, int(b.height * bw / b.width)), Image.LANCZOS)
can = Image.new("RGB", (W, H), BG)
can.paste(b, (W - bw + 110, (H - b.height) // 2 + 20))
x = np.linspace(0, 1, W)[None, :, None]
a = np.clip((0.52 - x) / (0.52 - 0.30), 0, 1) ** 1.2 * 0.9
arr = (np.asarray(can, np.float32) / 255.0) ** 1.35 * 255.0
arr = arr * (1 - a) + np.asarray(BG, np.float32) * a
save(Image.fromarray(arr.astype(np.uint8)), "hero.jpg")
# dim brain for text-heavy slides
b2 = Image.open("img/brain.jpg").convert("RGB")
s = W / b2.width
b2 = b2.resize((W, int(b2.height * s)), Image.LANCZOS)
can = Image.new("RGB", (W, H), BG); can.paste(b2, (0, (H - b2.height) // 2 + 60))
arr = np.asarray(can, np.float32) * 0.13 + np.asarray(BG, np.float32) * 0.87
save(Image.fromarray(arr.astype(np.uint8)), "dim.jpg", 80)
for n in ("cns", "singles"):
    im = Image.open(f"img/{n}.jpg").convert("RGB")
    im = im.resize((1400, int(im.height * 1400 / im.width)), Image.LANCZOS)
    save(im, f"{n}.jpg")
for n in ("wire", "dan", "cx", "mb"):
    im = Image.open(f"img/{n}.jpg").convert("RGB")
    w, h = im.size
    im = im.crop((int(.19 * w), 0, int(.81 * w), int(.73 * h))).resize((1200, 743), Image.LANCZOS)
    save(im, f"{n}.jpg")
# screenshots in a window frame with rounded corners
def frame(src, box, name, bar=64, rad=30):
    im = Image.open(f"shots/{src}.png").convert("RGB").crop(box)
    w, h = im.size
    pad = 34
    big = Image.new("RGB", (w + 2 * pad, h + 2 * pad), (255, 255, 255)); big.paste(im, (pad, pad)); im = big
    w, h = im.size
    can = Image.new("RGB", (w, h + bar), (255, 255, 255))
    d = ImageDraw.Draw(can)
    d.rectangle((0, 0, w, bar), fill=(232, 234, 240))
    for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        d.ellipse((30 + i * 44, bar // 2 - 13, 56 + i * 44, bar // 2 + 13), fill=c)
    can.paste(im, (0, bar))
    m = Image.new("L", can.size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h + bar - 1), rad, fill=255)
    can = can.convert("RGBA"); can.putalpha(m)
    if w > 1900:
        can = can.resize((1900, int(can.height * 1900 / w)), Image.LANCZOS)
    save(can, name)
X0, X1 = 310, 2690
frame("home", (640, 50, 2990, 1250), "s_home.png")
frame("brain", (X0, 1390, X1, 2500), "s_brain.png")
frame("sentiment", (X0, 1052, X1, 2005), "s_sentiment.png")
frame("specialty", (X0, 1052, X1, 2250), "s_specialty.png")
frame("summary", (X0, 1108, X1, 2050), "s_summary.png")
frame("icd", (X0, 1470, X1, 2490), "s_icd.png")
frame("similar", (X0, 1590, X1, 2395), "s_similar.png")
json.dump(sizes, open("a/sizes.json", "w"), indent=1)
for k, v in sizes.items():
    print(k, v, os.path.getsize(f"a/{k}") // 1024, "KB")
