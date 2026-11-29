#!/usr/bin/env python3
"""Build Detail Doors from the National Gallery of Art open data.

Three steps, so the slow middle one can run as parallel jobs:

  select    Pick the works (every work with a primary image, open access or not, except
            portfolio covers, volumes and technical material) and write .cache/works.json.
  embed     For one share of the works (--shard i --of n): download each image at up to
            600px, and for the whole image and every cell of a 3x3 and a 5x5 grid compute
            a CLIP embedding and a tiny colour summary. Cached per work in .cache/feat.
            Writes .cache/out/shard-i.npz.
  assemble  Combine the shards, compress the embeddings, correct for "hub" works that
            match everything, label pieces with words from the Gallery's own keyword list,
            and write the site to dist/ (index.html + data/).

  all       select + embed (one shard) + assemble, for running on one computer.

Usage
  pip install pillow numpy torch open_clip_torch
  python3 tools/build_data.py all --limit 300           # quick trial
  python3 tools/build_data.py select
  python3 tools/build_data.py embed --shard 0 --of 12
  python3 tools/build_data.py assemble
"""
import argparse, collections, csv, glob, io, json, math, os, random, re, shutil, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, ".cache")
DIST = os.path.join(ROOT, "dist")
RAW = "https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/"
SKIP_CLASSES = {"Portfolio", "Volume", "Technical Material"}

GRIDS = (3, 5)
NREG = 1 + sum(g * g for g in GRIDS)      # whole image + pieces
BIG = "!600,600"
COL = 12                                  # colour summary: 2x2 grid of Lab
PIECE_SHARD = 32                          # works per pieces file
DETAIL_SHARD = 512                        # works per details file

csv.field_size_limit(10**9)


def log(*a):
    print("[build]", *a, flush=True)


def fetch(url, timeout=30, tries=3):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "detail-doors-build/2.0"})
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
        log(f"downloading {name} ...")
        open(path, "wb").write(fetch(RAW + name, timeout=300))
    return path


# ---------- sizes ----------
NUM = r"(\d+(?:\.\d+)?)"
PAIR = re.compile(NUM + r"\s*[x×]\s*" + NUM + r"(?:\s*[x×]\s*" + NUM + r")?\s*cm")
DIAM = re.compile(r"diameter\)?:\s*" + NUM + r"\s*cm")
SKIP = ("framed", "mat", "mount", "case", "book", "page", "weight", "axis", "volume", "box", "frame")
PREFER = ("painted surface", "image", "sheet", "overall", "support", "plate", "block")


def physical_size(text, px_w, px_h):
    """(height_cm, width_cm), or None unless a dimension line has the image's proportions."""
    if not px_w or not px_h:
        return None
    img_ratio = px_h / px_w
    cands = []
    for line in (text or "").split("\n"):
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
        if abs(math.log((h / w) / img_ratio)) < 0.12:
            return round(h, 1), round(w, 1)
    return None


# ---------- image pieces ----------
def regions(img):
    W, H = img.size
    out = [img]
    for g in GRIDS:
        for r in range(g):
            for c in range(g):
                out.append(img.crop((round(c * W / g), round(r * H / g), round((c + 1) * W / g), round((r + 1) * H / g))))
    return out


def srgb_to_lab(rgb):
    c = rgb / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def colour(region):
    """2x2 grid of Lab colours as 12 bytes: L in 0..100 scaled to 0..250, a and b offset by 128."""
    lab = srgb_to_lab(np.asarray(region.resize((2, 2), Image.BOX), dtype=np.float64)).reshape(-1, 3)
    v = np.empty(COL)
    v[0::3] = lab[:, 0] * 2.5
    v[1::3] = lab[:, 1] + 128
    v[2::3] = lab[:, 2] + 128
    return np.clip(np.round(v), 0, 255).astype(np.uint8)


def old_colour(c58):
    """Convert a v1 cached colour row (4x4 Lab grid, L*2.55) to the v2 2x2 summary."""
    g = c58[..., :48].astype(np.float64).reshape(c58.shape[:-1] + (4, 4, 3))
    g = g.reshape(g.shape[:-3] + (2, 2, 2, 2, 3)).mean(axis=(-4, -2))
    g = g.reshape(g.shape[:-3] + (12,))
    g[..., 0::3] *= 2.5 / 2.55
    return np.clip(np.round(g), 0, 255).astype(np.uint8)


class Clip:
    def __init__(self, model, pretrained, threads):
        import torch, open_clip
        self.torch = torch
        torch.set_num_threads(threads)
        self.model, _, pre = open_clip.create_model_and_transforms(model, pretrained=None if pretrained == "none" else pretrained)
        self.model.eval()
        self.tok = open_clip.get_tokenizer(model)
        norm = [t for t in pre.transforms if t.__class__.__name__ == "Normalize"][0]
        self.mean = torch.tensor(norm.mean).view(3, 1, 1)
        self.std = torch.tensor(norm.std).view(3, 1, 1)

    def embed(self, ims):
        t = self.torch
        x = t.stack([t.from_numpy(np.asarray(im.resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255).permute(2, 0, 1) for im in ims])
        x = (x - self.mean) / self.std
        out = []
        with t.inference_mode():
            for i in range(0, len(x), 64):
                e = self.model.encode_image(x[i:i + 64]).float()
                out.append(e / e.norm(dim=-1, keepdim=True))
        return t.cat(out).numpy()

    def text(self, prompts):
        t = self.torch
        with t.inference_mode():
            e = self.model.encode_text(self.tok(prompts)).float()
        return (e / e.norm(dim=-1, keepdim=True)).numpy()


def tag_of(a):
    return re.sub(r"[^A-Za-z0-9]+", "-", f"{a.model}-{a.pretrained}")


# ---------- select ----------
def cmd_select(a):
    objs = ensure_csv("objects.csv", a.src)
    imgs = ensure_csv("published_images.csv", a.src)
    terms = ensure_csv("objects_terms.csv", a.src)
    images = {}
    for r in csv.DictReader(open(imgs, encoding="utf-8")):
        if r["viewtype"] == "primary" and r["iiifurl"]:
            images[r["depictstmsobjectid"]] = r
    kw = collections.defaultdict(list)
    for r in csv.DictReader(open(terms, encoding="utf-8")):
        if r["termtype"] == "Keyword" and r["objectid"] in images:
            kw[r["objectid"]].append(r["term"].strip())
    works = []
    for r in csv.DictReader(open(objs, encoding="utf-8")):
        oid = r["objectid"]
        if oid not in images or r.get("isvirtual", "0") != "0" or r["classification"] in SKIP_CLASSES:
            continue
        im = images[oid]
        w, h = int(im["width"] or 0), int(im["height"] or 0)
        if not w or not h:
            continue
        works.append({
            "id": int(oid), "acc": (r["accessionnum"] or "").strip(), "uuid": im["uuid"], "iiif": im["iiifurl"].rstrip("/"),
            "t": r["title"].strip(), "a": (r["attribution"] or "Unknown artist").strip(),
            "d": (r["displaydate"] or "").strip(),
            "y": int(r["beginyear"]) if (r["beginyear"] or "").lstrip("-").isdigit() else None,
            "c": r["classification"], "m": (r["medium"] or "").split("\n")[0].strip()[:120],
            "cl": (r["creditline"] or "").strip(), "cm": physical_size(r["dimensions"], w, h),
            "w": w, "h": h, "alt": (im["assistivetext"] or "").strip()[:400], "kw": kw.get(oid, []),
            "oa": im["openaccess"] == "1",
        })
    works.sort(key=lambda x: x["id"])
    if a.limit:
        works = random.Random(a.seed).sample(works, min(a.limit, len(works)))
        works.sort(key=lambda x: x["id"])
    os.makedirs(CACHE, exist_ok=True)
    json.dump(works, open(os.path.join(CACHE, "works.json"), "w", encoding="utf-8"), ensure_ascii=False)
    log(f"{sum(1 for w in works if not w['oa'])} of them have images that are not open access")
    log(f"selected {len(works)} works: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(w["c"] for w in works).most_common()))


# ---------- embed ----------
def cmd_embed(a):
    works = json.load(open(os.path.join(CACHE, "works.json"), encoding="utf-8"))
    # shares are fixed by object id, so adding works never moves existing ones to another job
    mine = [w for w in works if w["id"] % a.of == a.shard]
    log(f"shard {a.shard + 1} of {a.of}: {len(mine)} works")
    fdir = os.path.join(CACHE, "feat")
    os.makedirs(fdir, exist_ok=True)
    tag = tag_of(a)
    fpath = lambda w: os.path.join(fdir, f"{w['uuid']}-{tag}.npz")

    def url(w, size):
        u = w["iiif"] + f"/full/{size}/0/default.jpg"
        return u.replace("https://api.nga.gov/iiif", a.image_base.rstrip("/")) if a.image_base else u

    def download(w):
        if os.path.exists(fpath(w)):
            return w, None, "cached"
        err = "image too small"
        for size, kind in ((BIG, "big"), ("!200,200", "thumb")):
            try:
                img = Image.open(io.BytesIO(fetch(url(w, size), tries=2 if kind == "big" else 3))).convert("RGB")
                if min(img.size) >= 30:
                    return w, img, kind
            except Exception as e:  # noqa: BLE001
                err = str(e)[:120]
        return w, None, "ERR " + err

    clip = Clip(a.model, a.pretrained, a.threads)
    counts = collections.Counter()
    first_err, t0, stopped, done = None, time.time(), False, []
    CH = 24
    with ThreadPoolExecutor(a.workers) as ex:
        nxt = ex.map(download, mine[:CH])
        for s in range(0, len(mine), CH):
            batch = list(nxt)
            if s + CH < len(mine):
                nxt = ex.map(download, mine[s + CH:s + 2 * CH])
            todo = []
            for w, img, kind in batch:
                if kind.startswith("ERR"):
                    counts["failed"] += 1
                    first_err = first_err or kind[4:]
                    continue
                counts[kind] += 1
                if img is None:
                    done.append(w)
                    continue
                regs = regions(img)
                todo.append((w, regs, np.stack([colour(x) for x in regs])))
            if todo:
                emb = clip.embed([x for t in todo for x in t[1]])
                for i, (w, regs, col) in enumerate(todo):
                    np.savez(fpath(w), clip=emb[i * NREG:(i + 1) * NREG].astype(np.float16), color=col)
                    done.append(w)
            n = min(s + CH, len(mine))
            if counts["failed"] >= 25 and not done:
                sys.exit(f"[build] ERROR: the first 25 images all failed. First error: {first_err}")
            if n % 480 == 0 or n == len(mine):
                log(f"{n}/{len(mine)} works, {(time.time() - t0) / 60:.1f} min. cached {counts['cached']}, "
                    f"600px {counts['big']}, 200px only {counts['thumb']}, failed {counts['failed']}")
            if a.max_minutes and time.time() - t0 > a.max_minutes * 60 and n < len(mine):
                log(f"stopping after {a.max_minutes:g} minutes at {n}/{len(mine)}; run again to continue")
                stopped = True
                break
    if first_err:
        log(f"first download error: {first_err}")
    ids, cl, co = [], [], []
    for w in done:
        z = np.load(fpath(w))
        c = z["color"]
        ids.append(w["id"]); cl.append(z["clip"]); co.append(old_colour(c) if c.shape[-1] != COL else c)
    # keep only this share's cached results, so each job's saved cache stays small
    keep = {f"{w['uuid']}-{tag}.npz" for w in mine}
    pruned = 0
    for f in os.listdir(fdir):
        if f not in keep:
            os.remove(os.path.join(fdir, f)); pruned += 1
    if pruned:
        log(f"removed {pruned} cached results that belong to other shares")
    os.makedirs(os.path.join(CACHE, "out"), exist_ok=True)
    np.savez(os.path.join(CACHE, "out", f"shard-{a.shard:02d}.npz"), ids=np.array(ids, np.int64),
             clip=np.stack(cl) if cl else np.zeros((0, NREG, 512), np.float16),
             color=np.stack(co) if co else np.zeros((0, NREG, COL), np.uint8), stopped=stopped)
    log(f"shard {a.shard + 1} wrote {len(ids)} works" + (" (not finished)" if stopped else ""))


# ---------- assemble ----------
VISUAL_TERMS = ["a person", "a nude figure", "sky", "clouds", "sea", "waves", "foliage", "drapery", "hands", "a face", "an eye", "hair",
                "a pattern", "stripes", "lettering", "shadow", "light", "fire", "smoke", "snow", "flowers",
                "fabric", "stone", "wood", "a crowd", "a doorway", "a ceiling", "a floor", "a column"]
# Keywords that are never used as labels. A label is CLIP's guess from a square of an image, so it should
# only name things you can see. Left out: identity (race, ethnicity, gender, occupation), named people,
# places, record formats, and abstract ideas.
GENERIC = {
    # too general to help
    "figures", "figure", "frame", "writing", "costume", "seated figure", "standing figure", "profile", "nude",
    "male figure", "female figure", "standing", "seated", "reclining", "walking", "playing", "form", "design",
    "color", "art", "painting", "drawing", "sculpture", "text", "words", "numeral", "sign",
    # identity: not something to guess from an image
    "african american", "african-americans", "native american", "female", "male", "men", "women",
    "artist", "photographer", "poet", "writer", "actor", "musician", "athlete", "dancer", "soldier", "soldiers",
    "police", "peasants", "portrait of a man", "self-portrait", "mother",
    # named people and places
    "christ", "christ child", "john the baptist", "o'keeffe, georgia", "new york", "new york city", "california",
    "lake george", "louisiana", "massachusetts", "pennsylvania", "france", "venice", "washington, dc", "mexico",
    "paris", "italy", "rome", "england", "colorado", "chicago", "germany", "texas", "virginia", "london",
    "arizona", "india", "oregon", "brooklyn", "san francisco", "china", "japan", "florida", "vietnam",
    "western united states",
    # record formats
    "cdv", "cabinet card", "stereograph", "postcard", "theater program",
    # ideas, events and themes
    "time", "motion", "death", "nature", "history", "politics", "political", "religious", "religion",
    "environment", "science", "social", "commercial", "domestic", "rural", "travel", "industry", "labor",
    "technology", "illness", "violence", "war", "military", "transportation", "agriculture", "time of day",
    "sports and recreation", "movement", "civil rights movement", "space race", "world war ii", "protest",
    "non-representational", "family", "children", "child", "fashion", "music", "party", "blood", "combat",
    # people are labelled neutrally (see VISUAL_TERMS) rather than by gender or age
    "man", "woman", "girl", "boy", "girls", "female nude", "male nude", "prison", "farmer",
}


def cmd_assemble(a):
    works = json.load(open(os.path.join(CACHE, "works.json"), encoding="utf-8"))
    byid = {w["id"]: w for w in works}
    packs = sorted(glob.glob(os.path.join(CACHE, "out", "shard-*.npz")))
    if not packs:
        sys.exit("[build] ERROR: no shard files in .cache/out")
    ids, cl, co, unfinished = [], [], [], 0
    for p in packs:
        z = np.load(p)
        ids.append(z["ids"]); cl.append(z["clip"]); co.append(z["color"]); unfinished += bool(z["stopped"])
    ids = np.concatenate(ids); co = np.concatenate(co)
    cl = np.concatenate(cl)          # works x regions x 512, float16 (about 4 GB for 113,000 works)
    keep = np.array([int(i) in byid for i in ids])
    if not keep.all():
        ids, cl, co = ids[keep], cl[keep], co[keep]
    N = len(ids)
    log(f"assembling {N} works from {len(packs)} shards ({len(works) - N} missing)")
    if N < 50:
        sys.exit("[build] ERROR: too few works")
    W = [byid[int(i)] for i in ids]

    # ---- compress: try several sizes and two methods on the real data, keep the best that fits ----
    rng = np.random.default_rng(1)
    flat = cl.reshape(-1, cl.shape[-1])
    samp = flat[rng.choice(len(flat), min(60000, len(flat)), replace=False)].astype(np.float32)
    mu = samp.mean(0)
    vals, vecs = np.linalg.eigh(np.cov((samp - mu).T))
    Pc = vecs[:, ::-1].astype(np.float32)                       # centred principal directions
    Pu = np.linalg.svd(samp, full_matrices=False)[2].T.astype(np.float32)   # uncentred directions

    def q8(v):
        m = np.abs(v).max(-1, keepdims=True)
        m[m == 0] = 1
        return np.round(v / m * 127).astype(np.int8), (m[..., 0] / 127).astype(np.float32)

    def make_project(method, D):
        if method == "centred":
            P = Pc[:, :D]
            def f(x):
                y = (x.astype(np.float32) - mu) @ P
                return y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-6)
        else:
            P = Pu[:, :D]
            def f(x):
                return x.astype(np.float32) @ P              # keeps raw dot products, like full CLIP
        return f

    fq = rng.choice(N * (NREG - 1), min(400, N), replace=False)
    full_q = cl[:, 1:].reshape(-1, cl.shape[-1])[fq].astype(np.float32)
    full_w = cl[:, 0].astype(np.float32)
    S_full = full_q @ full_w.T
    top_full = np.argsort(-S_full, axis=1)[:, :10]
    best_sim = np.take_along_axis(S_full, top_full, 1).mean()
    site_other = 60e6
    trials = []
    for D in (128, 160, 192):
        size = N * (NREG - 1) * (D + COL + 3) + N * (D + COL + 12) + site_other
        for method in ("centred", "uncentred"):
            f = make_project(method, D)
            qw_, sw_ = q8(f(cl[:, 0]))
            qq, _ = q8(f(full_q))
            top = np.argsort(-(qq.astype(np.float32) @ qw_.T.astype(np.float32) * sw_), axis=1)[:, :10]
            agree = float(np.mean([len(set(x) & set(y)) / 10 for x, y in zip(top_full, top)]))
            kept_sim = float(np.take_along_axis(S_full, top, 1).mean() / best_sim)
            trials.append((D, method, agree, kept_sim, size))
            log(f"compression trial: {D} numbers, {method}: top-10 agree {agree:.0%}, "
                f"similarity of picks {kept_sim:.1%} of the best possible, site about {size / 1e6:.0f} MB")
    fits = [t for t in trials if t[4] <= a.max_site_mb * 1e6] or [min(trials, key=lambda t: t[4])]
    top_agree = max(t[2] for t in fits)
    D, method, agree, kept_sim, _ = min([t for t in fits if t[2] >= top_agree - 0.02], key=lambda t: (t[0], -t[2]))
    project = make_project(method, D)
    whole = project(cl[:, 0])
    qw, sw = q8(whole)
    wq = qw.astype(np.float32) * sw[:, None]          # what the browser will compute with
    overlap, kept = agree, kept_sim
    log(f"compression chosen: 512 -> {D} numbers, {method}; top-10 matches agree {agree:.0%} with full size, "
        f"picks keep {kept_sim:.1%} of the best similarity")

    # ---- hub correction: how close each work is, on average, to its 10 nearest pieces ----
    nq = min(20000, N * (NREG - 1))
    qi = rng.choice(N * (NREG - 1), nq, replace=False)
    Q = project(cl[:, 1:].reshape(-1, cl.shape[-1])[qi])
    hub = np.empty(N, np.float32)
    for s in range(0, N, 4096):
        S = Q @ wq[s:s + 4096].T
        k = min(10, nq)
        hub[s:s + 4096] = np.sort(np.partition(S, -k, axis=0)[-k:], axis=0).mean(0)

    # ---- words: the Gallery's own keywords, scored by CLIP's text side ----
    kwc = collections.Counter(k.lower() for w in W for k in set(w["kw"]))
    # the 184 most-used keywords that pass the exclusions; past that the list fills with places, names and events
    vocab = [k for k, n in kwc.most_common() if n >= a.min_keyword and k not in GENERIC][:184]
    vocab += [t for t in VISUAL_TERMS if t not in vocab]
    clip = Clip(a.model, a.pretrained, a.threads)
    T = np.mean([clip.text([tmpl.format(t) for t in vocab]) for tmpl in
                 ("an artwork showing {}.", "a detail of a painting showing {}.", "a drawing of {}.")], axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    vidx = {t: i for i, t in enumerate(vocab)}
    lab_top = np.empty((N, NREG, 2), np.uint8)
    lab_conf = np.empty((N, NREG), np.uint8)
    for s in range(0, N, 2048):
        S = cl[s:s + 2048].astype(np.float32) @ T.T          # n x regions x vocab
        e = np.exp((S - S.max(-1, keepdims=True)) * 100)      # CLIP's usual temperature
        p = e / e.sum(-1, keepdims=True)
        top = np.argsort(-p, axis=-1)[..., :2]
        lab_top[s:s + 2048] = top
        lab_conf[s:s + 2048] = np.round(np.take_along_axis(p, top[..., :1], -1)[..., 0] * 255)

    pc = lab_conf[:, 1:].ravel() / 255
    log(f"word labels: confidence of pieces' best word, 25/50/75%: "
        f"{np.percentile(pc, 25):.2f} / {np.percentile(pc, 50):.2f} / {np.percentile(pc, 75):.2f}; "
        f"{np.mean(pc >= a.label_min):.0%} of pieces clear the --label-min of {a.label_min}")

    # ---- write the site ----
    out = os.path.join(DIST, "data")
    if os.path.exists(DIST):
        shutil.rmtree(DIST)
    os.makedirs(out)
    for f in ("index.html", ".nojekyll"):
        if os.path.exists(os.path.join(ROOT, f)):
            shutil.copy(os.path.join(ROOT, f), DIST)
    qw.tofile(os.path.join(out, "whole.bin"))
    sw.tofile(os.path.join(out, "whole_scale.bin"))
    hub.tofile(os.path.join(out, "hub.bin"))
    co[:, 0].tofile(os.path.join(out, "whole_color.bin"))
    # one record per work: pieces' CLIP (int8), pieces' colour, pieces' two best words, confidence
    for s in range(0, N, PIECE_SHARD):
        e = slice(s, s + PIECE_SHARD)
        qp, _ = q8(project(cl[e, 1:]))   # a piece is only ever the query, so its scale isn't needed
        n = qp.shape[0]
        rec = np.concatenate([qp.view(np.uint8).reshape(n, -1), co[e, 1:].reshape(n, -1),
                              lab_top[e, 1:].reshape(n, -1), lab_conf[e, 1:]], axis=1)
        rec.tofile(os.path.join(out, f"pieces-{s // PIECE_SHARD:04d}.bin"))
    for s in range(0, N, DETAIL_SHARD):
        json.dump([[w["m"], w["cl"], w["alt"]] for w in W[s:s + DETAIL_SHARD]],
                  open(os.path.join(out, f"details-{s // DETAIL_SHARD:03d}.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, separators=(",", ":"))
    classes = sorted({w["c"] for w in W})
    cidx = {c: i for i, c in enumerate(classes)}
    index = {
        "id": [w["id"] for w in W], "acc": [w.get("acc", "") for w in W], "t": [w["t"] for w in W], "a": [w["a"] for w in W], "d": [w["d"] for w in W],
        "y": [w["y"] for w in W], "c": [cidx[w["c"]] for w in W],
        "cm": [w["cm"] or 0 for w in W], "u": [w["uuid"] for w in W], "wh": [[w["w"], w["h"]] for w in W],
        "kw": [sorted({vidx[k.lower()] for k in w["kw"] if k.lower() in vidx}) for w in W],
        "lab": lab_top[:, 0, :].tolist(), "lc": lab_conf[:, 0].tolist(),
        "oa": [1 if w.get("oa", True) else 0 for w in W],
    }
    json.dump(index, open(os.path.join(out, "index.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    meta = {
        "built": time.strftime("%Y-%m-%d"), "n": N, "dim": D, "col": COL, "grids": list(GRIDS),
        "pieceShard": PIECE_SHARD, "detailShard": DETAIL_SHARD, "classes": classes, "vocab": vocab,
        "iiif": "https://api.nga.gov/iiif/", "model": f"{a.model} ({a.pretrained})",
        "check": {"method": method, "top10Agreement": round(overlap, 3), "similarityKept": round(kept, 4)},
        "labelMin": a.label_min,
        "unfinishedShards": unfinished,
    }
    json.dump(meta, open(os.path.join(out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False)
    total = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out))
    sized = sum(1 for w in W if w["cm"])
    log(f"wrote {N} works ({sized} with a trusted size), {len(vocab)} words, {total / 1e6:.0f} MB in dist/data"
        + (f"; {unfinished} shard(s) did not finish, run the build again to add the rest" if unfinished else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "embed", "assemble", "all"])
    ap.add_argument("--src", default=os.path.join(CACHE, "opendata"))
    ap.add_argument("--limit", type=int, default=0, help="random sample of this many works, for a trial")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4, help="parallel image downloads per job")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--model", default="ViT-B-32")
    ap.add_argument("--pretrained", default="openai", help="'none' = untrained, for testing only")
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--min-keyword", type=int, default=40, help="keywords used at least this often become labels")
    ap.add_argument("--max-site-mb", type=float, default=900, help="largest site size a compression choice may produce")
    ap.add_argument("--label-min", type=float, default=0.08, help="only show a word label above this confidence")
    ap.add_argument("--image-base", default="", help="testing only: replace https://api.nga.gov/iiif")
    a = ap.parse_args()
    if a.step in ("select", "all"):
        cmd_select(a)
    if a.step in ("embed", "all"):
        cmd_embed(a)
    if a.step in ("assemble", "all"):
        cmd_assemble(a)


if __name__ == "__main__":
    main()
