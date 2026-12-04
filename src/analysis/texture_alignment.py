"""How much of the myth-image alignment survives when photographs keep only
their texture and colour?

Each photograph is re-embedded after a transformation that removes form
(src/embedding/transform_embed.py, tasks `images` and `texture`):

  grid4 .. grid32   tiles of 96, 48, 24 or 12 px shuffled at random
  grey16            24 px tiles shuffled, in greyscale (texture without colour)
  phase             amplitude spectrum kept, phase randomised (colour and grain, no form)
  pixels            every pixel moved at random (colour palette only)
  shape             edge drawing (form without colour or texture), for contrast

The motif side is the anonymised text, unchanged. The statistic is the same
Delta as in the main analysis (taxon-stratified on iNaturalist, marginal on
Places365). For each condition we report the mean Delta with its permutation
p value, the share it keeps of the alignment with the resized photographs
(every condition starts from the same 384 px resize) with a paired bootstrap
95% interval over motifs, the number of biomes significant after BH-FDR, and
the per-biome correlation with the original photographs.

Writes paper/tables/texture_alignment.csv, texture_alignment_perbiome.csv and
texture_alignment_by_taxon.csv.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EMB = ROOT / "dataset/imagery/embeddings/siglip2-large"
OUT = ROOT / "paper/tables"
N_PERM, N_BOOT = 1000, 1000
COND = ["original", "resized", "grid4", "grid8", "grid16", "grid32", "grey16", "phase", "pixels", "shape"]
LABEL = {"original": "original photographs (stored)", "resized": "resized to 384 px (baseline)", "grid4": "tiles shuffled, 96 px",
         "grid8": "tiles shuffled, 48 px", "grid16": "tiles shuffled, 24 px",
         "grid32": "tiles shuffled, 12 px", "grey16": "24 px tiles, greyscale",
         "phase": "phase-scrambled", "pixels": "pixels shuffled (colour only)",
         "shape": "edge drawing (form only)"}


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = np.empty_like(p)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        prev = min(prev, p[i] * len(p) / (len(p) - rank))
        q[i] = prev
    return q


def corpus(name):
    """Motif embeddings, image table, membership matrix and condition files."""
    meta = pd.read_parquet(EMB / "motif_meta_llm_pass2_sentpooled.parquet")
    v = meta["valid"].values
    me = np.load(EMB / "motif_emb_llm_pass2_abstract_sentpooled.npy")[v]
    mids = meta[v]["motif_id"].astype(str).tolist()
    if name == "inat":
        im = pd.read_parquet(EMB / "inat_basic/img_paths.parquet").reset_index(drop=True)
        tr = EMB / "inat_transformed"
        files = {"original": EMB / "inat_basic/img_emb.npy", "shape": tr / "img_emb_shape.npy"}
        ok = pd.read_parquet(tr / "meta.parquet")["ok"].values & \
            pd.read_parquet(tr / "meta_texture.parquet")["ok"].values
        min_imgs = 50
    else:
        im = pd.read_parquet(EMB / "places365_dedup/img_paths.parquet").reset_index(drop=True)
        tr = EMB / "places365_dedup/transformed"
        files = {"original": EMB / "places365_dedup/img_emb.npy"}
        ok = pd.read_parquet(tr / "meta_texture.parquet")["ok"].values
        min_imgs = 20
    for k in COND:
        files.setdefault(k, tr / f"img_emb_{k}.npy")
    ib = im["photo_biome_wwf"].fillna("").values
    tx = im["iconic_taxon"].fillna("").values
    from motif_specificity_controls import biome_motif_membership_count
    mb, _ = biome_motif_membership_count()
    order = [b for b in sorted({b for s in mb.values() for b in s}) if (ib == b).sum() >= min_imgs]
    inmem = np.array([[b in mb.get(m, set()) for b in order] for m in mids])
    return me, ib, tx, order, inmem, ok, {k: f for k, f in files.items() if f.exists()}


def profile(me, ie, ib, tx, order, ivalid):
    """Motif x biome matrix of residualised similarity, averaged over taxa."""
    taxa = [t for t in np.unique(tx[ivalid]) if t and t != "N/A"]
    S = (me @ ie[ivalid].T).astype(np.float32)
    S -= S.mean(1, keepdims=True)
    b, t = ib[ivalid], tx[ivalid]
    P = np.full((len(me), len(order)), np.nan, np.float32)
    for j, bj in enumerate(order):
        cols = [S[:, (b == bj) & (t == x)].mean(1) for x in taxa if ((b == bj) & (t == x)).sum() >= 20]
        if cols:
            P[:, j] = np.mean(cols, axis=0)
    return P


def delta(P, m):
    n_in = m.sum(0)
    s_in = np.where(m, P, 0).sum(0)
    return (s_in / n_in - (P.sum(0) - s_in) / (len(P) - n_in)) * 1000


def evaluate(P, P0, mem, rng):
    obs = delta(P, mem)
    keep = np.isfinite(obs)
    null = np.vstack([delta(P, mem[rng.permutation(len(mem))]) for _ in range(N_PERM)])
    p = (1 + (null >= obs).sum(0)) / (N_PERM + 1)
    mu = np.nanmean(obs)
    p_mu = (1 + (np.nanmean(null, 1) >= mu).sum()) / (N_PERM + 1)
    base = delta(P0, mem)
    share = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(P), len(P))
        share.append(np.nanmean(delta(P[i], mem[i])) / np.nanmean(delta(P0[i], mem[i])))
    q = np.full_like(p, np.nan)
    q[keep] = bh(p[keep])
    return dict(mean_delta_x1e3=mu, p_mean=p_mu, n_biomes=int(keep.sum()),
                n_sig_bh=int((q < 0.05).sum()),
                r_with_original=np.corrcoef(obs[keep], base[keep])[0, 1],
                share=mu / np.nanmean(base), share_lo=np.percentile(share, 2.5),
                share_hi=np.percentile(share, 97.5)), obs, p, q


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rng = np.random.default_rng(0)
    summ, per, bytax = [], [], []
    for name in (sys.argv[1:] or ["inat", "places"]):
        me, ib, tx, order, mem, ok, files = corpus(name)
        P = {k: profile(me, np.load(f), ib, tx, order, ok) for k, f in files.items()}
        for k in [c for c in COND if c in P]:
            row, obs, p, q = evaluate(P[k], P["resized"], mem, rng)
            summ.append({"corpus": name, "condition": k, "label": LABEL[k], **row})
            per += [{"corpus": name, "condition": k, "biome": b, "delta_x1e3": o, "p": pp, "q": qq}
                    for b, o, pp, qq in zip(order, obs, p, q)]
            print(f"{name:7s} {LABEL[k]:32s} {row['mean_delta_x1e3']:+.3f}  share {row['share']:.2f} "
                  f"[{row['share_lo']:.2f}, {row['share_hi']:.2f}]  p {row['p_mean']:.3f}  "
                  f"sig {row['n_sig_bh']}/{row['n_biomes']}  r {row['r_with_original']:.2f}", flush=True)
        if name == "inat":
            for t in ["Plantae", "Aves", "Insecta", "Mammalia"]:
                iv = ok & (tx == t)
                Pt = {k: profile(me, np.load(f), ib, tx, order, iv) for k, f in files.items()}
                for k in [c for c in COND if c in Pt]:
                    row, *_ = evaluate(Pt[k], Pt["resized"], mem, rng)
                    bytax.append({"taxon": t, "condition": k, "n_img": int(iv.sum()), **row})
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        return
    pd.DataFrame(summ).to_csv(OUT / "texture_alignment.csv", index=False)
    pd.DataFrame(per).to_csv(OUT / "texture_alignment_perbiome.csv", index=False)
    bt = pd.DataFrame(bytax)
    bt.to_csv(OUT / "texture_alignment_by_taxon.csv", index=False)
    print(bt.pivot(index="taxon", columns="condition", values="share")[COND].round(2).to_string())


if __name__ == "__main__":
    main()
