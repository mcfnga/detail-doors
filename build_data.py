#!/usr/bin/env python3
"""Build the data files for Detail Doors from the National Gallery of Art open data.

What it does
  1. Reads objects.csv and published_images.csv (downloads them if missing).
  2. Picks open-access works: all paintings plus a sample of prints, drawings
     and photographs (sizes set below or on the command line).
  3. Works out each work's physical size in cm from its dimensions text, and
     keeps it only if its shape agrees with the image's shape.
  4. Downloads each work's 200px thumbnail (cached in .cache/thumbs).
  5. Describes the whole image, and every piece of a 3x3 and a 5x5 grid over
     it, with a small "looks like" descriptor (colour layout + edge directions).
  6. Writes data/works.json, data/whole.bin and data/patches-NNN.bin.

Usage
  pip install pillow numpy
  python3 build_data.py                  # defaults
  python3 build_data.py --prints 500     # fewer prints
  python3 build_data.py --limit 200      # quick trial run
"""
import argparse, csv, io, json, math, os, random, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(ROOT, ".cache")
RAW = "https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/"

GRID = 4                     # colour layout: GRID x GRID cells, Lab
BINS = 8                     # edge-direction histogram bins
FEAT = GRID * GRID * 3 + BINS + 2   # + edge energy + lightness spread
GRIDS = (3, 5)               # patch grids stored per work
NPATCH = sum(g * g for g in GRIDS)
SHARD = 256                  # works per patches file

csv.field_size_limit(10**9)


def fetch(url, timeout=30, tries=3):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "detail-doors-build/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (i + 1))
    raise last


def ensure_csv(name, src):
    path = os.path.join(src, name)
    if not os.path.exists(path):
        os.makedirs(src, exist_ok=True)
        print(f"[build] downloading {name} ...", flush=True)
        open(path, "wb").write(fetch(RAW + name, timeout=300))
    return path


# ---------- sizes ----------
NUM = r"(\d+(?:\.\d+)?)"
PAIR = re.compile(NUM + r"\s*[x×]\s*" + NUM + r"(?:\s*[x×]\s*" + NUM + r")?\s*cm")
DIAM = re.compile(r"diameter\)?:\s*" + NUM + r"\s*cm")
SKIP = ("framed", "mat", "mount", "case", "book", "page", "weight", "axis", "volume", "box", "frame")
PREFER = ("painted surface", "image", "sheet", "overall", "support", "plate", "block")


def physical_size(text, px_w, px_h):
    """Return (height_cm, width_cm) or None if no line agrees with the image shape."""
    if not px_w or not px_h:
        return None
    img_ratio = px_h / px_w
    cands = []
    for line in text.split("\n"):
        low = line.strip().lower()
        if not low or any(low.startswith(s) for s in SKIP):
            continue
        label = low.split(":")[0]
        m = PAIR.search(line)
        if m:
            h, w = float(m.group(1)), float(m.group(2))
        else:
            d = DIAM.search(low)
            if not d:
                continue
            h = w = float(d.group(1))
        if h <= 0 or w <= 0:
            continue
        rank = next((i for i, p in enumerate(PREFER) if label.startswith(p)), len(PREFER))
        cands.append((rank, h, w))
    for _, h, w in sorted(cands, key=lambda c: c[0]):
        if abs(math.log((h / w) / img_ratio)) < 0.12:   # shapes agree within ~12%
            return round(h, 1), round(w, 1)
    return None


# ---------- descriptor ----------
def srgb_to_lab(rgb):
    c = rgb / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)


def describe(region):
    """region: PIL RGB image. Returns uint8 vector of length FEAT."""
    small = np.asarray(region.resize((GRID, GRID), Image.BOX), dtype=np.float64)
    lab = srgb_to_lab(small).reshape(-1, 3)
    col = np.empty(GRID * GRID * 3)
    col[0::3] = lab[:, 0] * 2.55
    col[1::3] = lab[:, 1] + 128
    col[2::3] = lab[:, 2] + 128
    g = np.asarray(region.convert("L").resize((24, 24), Image.BOX), dtype=np.float64)
    gx = g[1:-1, 2:] - g[1:-1, :-2]
    gy = g[2:, 1:-1] - g[:-2, 1:-1]
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) % math.pi) / math.pi * BINS
    hist = np.bincount(np.minimum(ang.astype(int), BINS - 1).ravel(), weights=mag.ravel(), minlength=BINS)
    tot = hist.sum()
    hist = hist / tot * 255 if tot > 0 else np.full(BINS, 255 / BINS)
    energy = min(255, mag.mean() * 4)
    spread = min(255, g.std() * 3)
    v = np.concatenate([col, hist, [energy, spread]])
    return np.clip(np.round(v), 0, 255).astype(np.uint8)


def patches(img):
    W, H = img.size
    out = []
    for g in GRIDS:
        for r in range(g):
            for c in range(g):
                box = (round(c * W / g), round(r * H / g), round((c + 1) * W / g), round((r + 1) * H / g))
                out.append(describe(img.crop(box)))
    return out


# ---------- main ----------
def short_medium(m):
    m = (m or "").split("\n")[0].strip()
    return m if len(m) <= 80 else m[:77].rstrip() + "…"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(CACHE, "opendata"), help="folder holding the two CSVs")
    ap.add_argument("--prints", type=int, default=1500)
    ap.add_argument("--drawings", type=int, default=900)
    ap.add_argument("--photographs", type=int, default=400)
    ap.add_argument("--limit", type=int, default=0, help="cap the total, for a trial run")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--image-base", default="", help="testing only: replace https://api.nga.gov/iiif")
    a = ap.parse_args()

    objs_path = ensure_csv("objects.csv", a.src)
    imgs_path = ensure_csv("published_images.csv", a.src)

    images = {}
    for r in csv.DictReader(open(imgs_path, encoding="utf-8")):
        if r["viewtype"] == "primary" and r["openaccess"] == "1" and r["iiifthumburl"]:
            images[r["depictstmsobjectid"]] = r

    pools = {"Painting": [], "Print": [], "Drawing": [], "Photograph": []}
    for r in csv.DictReader(open(objs_path, encoding="utf-8")):
        c = r["classification"]
        if c in pools and r["objectid"] in images and r.get("isvirtual", "0") == "0":
            im = images[r["objectid"]]
            # works on paper are sampled only from those with a trusted size, so the size twist works
            if c != "Painting" and not physical_size(r["dimensions"], int(im["width"] or 0), int(im["height"] or 0)):
                continue
            pools[c].append(r)
    rng = random.Random(a.seed)
    want = {"Painting": None, "Print": a.prints, "Drawing": a.drawings, "Photograph": a.photographs}
    chosen = []
    for c, rows in pools.items():
        rows.sort(key=lambda r: int(r["objectid"]))
        n = want[c]
        chosen += rows if n is None or n >= len(rows) else rng.sample(rows, n)
    rng.shuffle(chosen)
    if a.limit:
        chosen = chosen[: a.limit]
    print(f"[build] {len(chosen)} works chosen "
          + ", ".join(f"{c}: {sum(1 for r in chosen if r['classification'] == c)}" for c in pools), flush=True)

    tdir = os.path.join(CACHE, "thumbs")
    os.makedirs(tdir, exist_ok=True)

    def thumb_url(im):
        u = im["iiifthumburl"]
        if a.image_base:
            u = u.replace("https://api.nga.gov/iiif", a.image_base.rstrip("/"))
        return u

    def work(r):
        im = images[r["objectid"]]
        path = os.path.join(tdir, im["uuid"] + ".jpg")
        try:
            if not os.path.exists(path):
                blob = fetch(thumb_url(im))
                Image.open(io.BytesIO(blob)).verify()
                open(path, "wb").write(blob)
            img = Image.open(path).convert("RGB")
            if min(img.size) < 30:
                return None
            return r, im, describe(img), patches(img)
        except Exception as e:  # noqa: BLE001
            return ("ERR", str(e)[:120])

    works, whole, patch_rows, fails, first_err = [], [], [], 0, None
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, res in enumerate(ex.map(work, chosen), 1):
            if res is None:
                fails += 1
            elif res[0] == "ERR":
                fails += 1
                first_err = first_err or res[1]
                if fails >= 25 and not works:
                    sys.exit(f"[build] ERROR: the first 25 thumbnails all failed. First error: {first_err}")
            else:
                r, im, wf, pf = res
                size = physical_size(r["dimensions"], int(im["width"] or 0), int(im["height"] or 0))
                works.append({
                    "id": int(r["objectid"]),
                    "t": r["title"].strip(),
                    "a": (r["attribution"] or "Unknown artist").strip(),
                    "d": (r["displaydate"] or "").strip(),
                    "y": int(r["beginyear"]) if (r["beginyear"] or "").lstrip("-").isdigit() else None,
                    "c": r["classification"],
                    "m": short_medium(r["medium"]),
                    "cl": (r["creditline"] or "").strip(),
                    "cm": size,
                    "u": im["iiifurl"].replace("https://api.nga.gov/iiif/", ""),
                    "w": int(im["width"] or 0), "h": int(im["height"] or 0),
                    "alt": (im["assistivetext"] or "").strip()[:400],
                })
                whole.append(wf)
                patch_rows.append(np.stack(pf))
            if i % 250 == 0 or i == len(chosen):
                print(f"[build] {i}/{len(chosen)} done, {fails} skipped, {time.time() - t0:.0f}s", flush=True)

    if len(works) < 50:
        sys.exit(f"[build] ERROR: only {len(works)} works could be built. First error: {first_err}")

    os.makedirs(DATA, exist_ok=True)
    for f in os.listdir(DATA):
        if f.startswith("patches-") and f.endswith(".bin"):
            os.remove(os.path.join(DATA, f))
    np.stack(whole).tofile(os.path.join(DATA, "whole.bin"))
    allp = np.stack(patch_rows)
    for s in range(0, len(works), SHARD):
        allp[s:s + SHARD].tofile(os.path.join(DATA, f"patches-{s // SHARD:03d}.bin"))
    meta = {
        "built": time.strftime("%Y-%m-%d"),
        "feat": FEAT, "grid": GRID, "bins": BINS, "grids": list(GRIDS), "shard": SHARD,
        "iiif": "https://api.nga.gov/iiif/",
        "works": works,
    }
    json.dump(meta, open(os.path.join(DATA, "works.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    sized = sum(1 for w in works if w["cm"])
    print(f"[build] wrote {len(works)} works ({sized} with a trusted size), {fails} skipped", flush=True)


if __name__ == "__main__":
    main()
