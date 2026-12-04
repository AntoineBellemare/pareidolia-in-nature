"""Embed transformed iNaturalist photographs and part-of-speech word bags.

Run with a Python that has torch + transformers (the system Python 3.10 here).

  python src/embedding/transform_embed.py check     re-embed 256 originals, compare with stored
  python src/embedding/transform_embed.py preview   write a contact sheet of the transformations
  python src/embedding/transform_embed.py images    embed all photographs under each transformation
  python src/embedding/transform_embed.py bags      embed noun / verb / quality bags per motif

Image transformations, each removing one thing:
  habitat   the organism is masked out (CLIPSeg, prompted by iconic taxon) and
            filled with the mean colour of the rest of the photograph
  organism  the complement: everything except the organism is filled
  texture   the photograph is cut into an 8 x 8 grid and the tiles are shuffled
  shape     an edge drawing of the photograph (grey, blurred, edge filter)

Outputs go to dataset/imagery/embeddings/siglip2-large/inat_transformed/ and
are row-aligned with inat_basic/img_paths.parquet.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[2]
EMB = ROOT / "dataset/imagery/embeddings/siglip2-large"
IMG = ROOT / "dataset/imagery/inaturalist/images"
OUT = EMB / "inat_transformed"
MODEL = r"C:\Users\skite\.cache\huggingface\local\siglip2-large-patch16-384"
SEG = "CIDAS/clipseg-rd64-refined"
SIDE = 384
GRID = 8
BATCH = 48
PROMPT = {"Mammalia": "an animal", "Aves": "a bird", "Reptilia": "a reptile",
          "Amphibia": "a frog", "Insecta": "an insect", "Arachnida": "a spider",
          "Actinopterygii": "a fish", "Mollusca": "a snail or shell",
          "Plantae": "a flower or plant in the foreground", "Fungi": "a mushroom",
          "Animalia": "an animal"}
NAMES = ["habitat", "organism", "texture", "shape"]


def table():
    im = pd.read_parquet(EMB / "inat_basic/img_paths.parquet").reset_index(drop=True)
    # the stored local_path has a stale folder prefix; the file name is right
    im["file"] = [IMG / Path(str(p).replace("\\", "/")).name for p in im["local_path"]]
    return im


def load(path):
    try:
        return Image.open(path).convert("RGB").resize((SIDE, SIDE), Image.BICUBIC)
    except Exception:
        return None


def texture(img, seed):
    a = np.asarray(img)
    t = SIDE // GRID
    tiles = [a[i * t:(i + 1) * t, j * t:(j + 1) * t] for i in range(GRID) for j in range(GRID)]
    order = np.random.default_rng(seed).permutation(len(tiles))
    rows = [np.concatenate([tiles[order[i * GRID + j]] for j in range(GRID)], 1)
            for i in range(GRID)]
    return Image.fromarray(np.concatenate(rows, 0))


def shape(img):
    g = ImageOps.grayscale(img).filter(ImageFilter.GaussianBlur(1.5))
    e = ImageOps.autocontrast(g.filter(ImageFilter.FIND_EDGES), cutoff=1)
    return ImageOps.invert(e).convert("RGB")


def fill(img, mask):
    """Replace the masked pixels with the mean colour of the unmasked ones."""
    a = np.asarray(img).copy()
    keep = ~mask
    col = a[keep].mean(0) if keep.any() else a.reshape(-1, 3).mean(0)
    a[mask] = col.astype(np.uint8)
    return Image.fromarray(a)


class Models:
    def __init__(self, seg=True):
        from transformers import AutoModel, AutoProcessor
        self.dev = "cuda"
        self.proc = AutoProcessor.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL).to(self.dev).eval()
        if seg:
            from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
            self.sproc = CLIPSegProcessor.from_pretrained(SEG)
            self.seg = CLIPSegForImageSegmentation.from_pretrained(SEG).to(self.dev).eval()

    @torch.no_grad()
    def embed(self, images):
        inp = self.proc(images=images, return_tensors="pt").to(self.dev)
        f = self.model.get_image_features(**inp)
        if hasattr(f, "pooler_output"):
            f = f.pooler_output
        f = f / f.norm(dim=-1, keepdim=True)
        return f.float().cpu().numpy()

    @torch.no_grad()
    def masks(self, images, taxa):
        prompts = [PROMPT.get(t, "an animal") for t in taxa]
        inp = self.sproc(text=prompts, images=images, padding=True,
                         return_tensors="pt").to(self.dev)
        logits = self.seg(**inp).logits
        if logits.dim() == 2:
            logits = logits[None]
        prob = torch.sigmoid(logits)[:, None]
        prob = torch.nn.functional.interpolate(prob, size=(SIDE, SIDE), mode="bilinear")
        # widen the mask a little so the outline of the organism goes too
        prob = torch.nn.functional.max_pool2d(prob, 15, stride=1, padding=7)
        return (prob[:, 0] > 0.35).cpu().numpy()

    @torch.no_grad()
    def text(self, sentences):
        from transformers import AutoTokenizer
        if not hasattr(self, "tok"):
            self.tok = AutoTokenizer.from_pretrained(MODEL)
        out = []
        for i in range(0, len(sentences), 64):
            inp = self.tok(sentences[i:i + 64], padding="max_length", truncation=True,
                           max_length=64, return_tensors="pt").to(self.dev)
            f = self.model.get_text_features(**inp)
            if hasattr(f, "pooler_output"):
                f = f.pooler_output
            f = f / f.norm(dim=-1, keepdim=True)
            out.append(f.float().cpu().numpy())
        return np.vstack(out)


def transform_batch(M, imgs, taxa, ids):
    mk = M.masks(imgs, taxa)
    return {"habitat": [fill(im, m) for im, m in zip(imgs, mk)],
            "organism": [fill(im, ~m) for im, m in zip(imgs, mk)],
            "texture": [texture(im, int(i)) for im, i in zip(imgs, ids)],
            "shape": [shape(im) for im in imgs]}, mk.reshape(len(imgs), -1).mean(1)


def check():
    M = Models(seg=False)
    im = table()
    stored = np.load(EMB / "inat_basic/img_emb.npy")
    idx = np.random.default_rng(0).choice(len(im), 256, replace=False)
    full, resized, keep = [], [], []
    for i in idx:
        try:
            raw = Image.open(im["file"][i]).convert("RGB")
        except Exception:
            continue
        full.append(raw); resized.append(raw.resize((SIDE, SIDE), Image.BICUBIC)); keep.append(i)
    for name, lst in [("as stored pipeline (full image)", full), ("pre-resized to 384", resized)]:
        e = np.vstack([M.embed(lst[k:k + BATCH]) for k in range(0, len(lst), BATCH)])
        c = (e * stored[keep]).sum(1)
        print(f"{name}: cosine with stored  mean {c.mean():.4f}  min {c.min():.4f}  n={len(c)}")


def preview():
    M = Models()
    im = table()
    idx = np.random.default_rng(3).choice(len(im), 8, replace=False)
    imgs = [load(im["file"][i]) for i in idx]
    tr, frac = transform_batch(M, imgs, im["iconic_taxon"].values[idx], im["photo_id"].values[idx])
    w = 192
    sheet = Image.new("RGB", (w * 5, w * len(imgs)), "white")
    for r, img in enumerate(imgs):
        for c, pic in enumerate([img] + [tr[n][r] for n in NAMES]):
            sheet.paste(pic.resize((w, w)), (c * w, r * w))
    OUT.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT / "preview.png")
    print("columns: original |", " | ".join(NAMES))
    print("taxa:", list(im["iconic_taxon"].values[idx]))
    print("masked fraction:", np.round(frac, 2))
    print("wrote", OUT / "preview.png")


def images():
    from concurrent.futures import ThreadPoolExecutor
    M = Models()
    im = table()
    n = len(im)
    out = {k: np.zeros((n, 1024), np.float32) for k in NAMES}
    frac = np.full(n, np.nan, np.float32)
    ok = np.zeros(n, bool)
    pool = ThreadPoolExecutor(8)
    taxa, ids, files = im["iconic_taxon"].fillna("").values, im["photo_id"].values, im["file"].values
    for s in range(0, n, BATCH):
        sl = np.arange(s, min(s + BATCH, n))
        loaded = list(pool.map(load, files[sl]))
        good = [k for k, x in enumerate(loaded) if x is not None]
        if not good:
            continue
        rows = sl[good]
        imgs = [loaded[k] for k in good]
        tr, fr = transform_batch(M, imgs, taxa[rows], ids[rows])
        for k in NAMES:
            out[k][rows] = M.embed(tr[k])
        frac[rows] = fr
        ok[rows] = True
        if (s // BATCH) % 50 == 0:
            print(f"{s + len(sl)}/{n}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for k in NAMES:
        np.save(OUT / f"img_emb_{k}.npy", out[k])
    pd.DataFrame({"photo_id": ids, "ok": ok, "masked_fraction": frac}).to_parquet(OUT / "meta.parquet")
    print("done", int(ok.sum()), "of", n, "mean masked fraction", float(np.nanmean(frac)))


def bags():
    M = Models(seg=False)
    df = pd.read_csv(ROOT / "dataset/analysis/pos_bags.csv").fillna("")
    meta = pd.read_parquet(EMB / "motif_meta_llm_pass2_sentpooled.parquet")
    mids = meta[meta["valid"]]["motif_id"].astype(str).tolist()
    df["motif_id"] = df["motif_id"].astype(str)
    df = df.set_index("motif_id").reindex(mids).fillna("")
    OUT.mkdir(parents=True, exist_ok=True)
    for k in ["noun", "verb", "quality"]:
        chunks, sl, cur = [], [], 0
        for words in df[k]:
            w = words.split()
            c = [", ".join(w[i:i + 12]) for i in range(0, len(w), 12)][:50]
            sl.append(slice(cur, cur + len(c))); cur += len(c); chunks.extend(c)
        e = M.text(chunks)
        v = np.zeros((len(mids), e.shape[1]), np.float32)
        valid = np.zeros(len(mids), bool)
        for i, s in enumerate(sl):
            if s.stop > s.start:
                x = e[s].mean(0); v[i] = x / (np.linalg.norm(x) + 1e-12); valid[i] = True
        np.save(OUT / f"motif_emb_bag_{k}.npy", v)
        np.save(OUT / f"motif_valid_bag_{k}.npy", valid)
        print(k, "bags embedded:", int(valid.sum()), "of", len(mids), "| chunks", len(chunks), flush=True)


if __name__ == "__main__":
    {"check": check, "preview": preview, "images": images, "bags": bags}[sys.argv[1]]()
