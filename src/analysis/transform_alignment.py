"""Biome alignment under transformed images and under part-of-speech word bags.

Same taxon-stratified Delta as the main analysis, with one side swapped:

  images   the anonymised motif text against photographs that were transformed
           (habitat only, organism only, texture only, shape only)
  bags     noun / verb / quality word bags of each motif against the original
           photographs

Inputs come from src/embedding/transform_embed.py. Writes
paper/tables/transform_alignment.csv and transform_alignment_perbiome.csv.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EMB = ROOT / "dataset/imagery/embeddings/siglip2-large"
TR = EMB / "inat_transformed"
OUT = ROOT / "paper/tables"
N_PERM = 1000


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = np.empty_like(p)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        prev = min(prev, p[i] * len(p) / (len(p) - rank))
        q[i] = prev
    return q


def setup():
    meta = pd.read_parquet(EMB / "motif_meta_llm_pass2_sentpooled.parquet")
    v = meta["valid"].values
    me = np.load(EMB / "motif_emb_llm_pass2_abstract_sentpooled.npy")[v]
    mids = meta[v]["motif_id"].astype(str).tolist()
    im = pd.read_parquet(EMB / "inat_basic/img_paths.parquet").reset_index(drop=True)
    ib = im["photo_biome_wwf"].fillna("").values
    tx = im["iconic_taxon"].fillna("").values
    from motif_specificity_controls import biome_motif_membership_count
    mb, _ = biome_motif_membership_count()
    order = [b for b in sorted({b for s in mb.values() for b in s}) if (ib == b).sum() >= 50]
    inmem = np.zeros((len(mids), len(order)), bool)
    for i, mid in enumerate(mids):
        s = mb.get(mid, set())
        for j, b in enumerate(order):
            inmem[i, j] = b in s
    return me, mids, ib, tx, order, inmem


def align(me, ie, ib, tx, order, inmem, mvalid=None, ivalid=None, rng=None):
    rng = rng or np.random.default_rng(0)
    mvalid = np.ones(len(me), bool) if mvalid is None else mvalid
    ivalid = np.ones(len(ie), bool) if ivalid is None else ivalid
    taxa = [t for t in np.unique(tx) if t and t != "N/A"]
    S = (me[mvalid] @ ie.T).astype(np.float32)
    S -= S[:, ivalid].mean(1, keepdims=True)
    K = len(order)
    P = np.full((S.shape[0], K), np.nan, np.float32)
    for j, bj in enumerate(order):
        cols = [S[:, ivalid & (ib == bj) & (tx == t)].mean(1) for t in taxa
                if (ivalid & (ib == bj) & (tx == t)).sum() >= 20]
        if cols:
            P[:, j] = np.mean(np.vstack(cols), axis=0)
    mem = inmem[mvalid]

    def d(m):
        n_in = m.sum(0)
        s_in = np.where(m, P, 0).sum(0)
        s_all = P.sum(0)
        return (s_in / n_in - (s_all - s_in) / (len(P) - n_in)) * 1000

    obs = d(mem)
    null = np.vstack([d(mem[rng.permutation(len(mem))]) for _ in range(N_PERM)])
    p = (1 + (null >= obs).sum(0)) / (N_PERM + 1)
    mu = np.nanmean(obs)
    p_mu = (1 + (np.nanmean(null, 1) >= mu).sum()) / (N_PERM + 1)
    return obs, p, mu, p_mu


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    which = sys.argv[1:] or ["images", "bags"]
    me, mids, ib, tx, order, inmem = setup()
    ie0 = np.load(EMB / "inat_basic/img_emb.npy")
    base, p0, mu0, _ = align(me, ie0, ib, tx, order, inmem)
    rows = [("original photographs, full text", base, p0, mu0, 0.0)]
    if "images" in which:
        ok = pd.read_parquet(TR / "meta.parquet")["ok"].values
        b_ok, _, mu_ok, _ = align(me, ie0, ib, tx, order, inmem, ivalid=ok)
        print(f"original photographs restricted to the {int(ok.sum())} re-read files: {mu_ok:+.3f}")
        for k in ["habitat", "organism", "texture", "shape"]:
            ie = np.load(TR / f"img_emb_{k}.npy")
            o, p, mu, pm = align(me, ie, ib, tx, order, inmem, ivalid=ok)
            rows.append((f"images: {k} only", o, p, mu, pm))
    if "bags" in which:
        for k in ["noun", "verb", "quality"]:
            mb_ = np.load(TR / f"motif_emb_bag_{k}.npy")
            mv = np.load(TR / f"motif_valid_bag_{k}.npy")
            o, p, mu, pm = align(mb_, ie0, ib, tx, order, inmem, mvalid=mv)
            rows.append((f"text: {k} bag", o, p, mu, pm))
    summ, per = [], []
    for name, o, p, mu, pm in rows:
        q = bh(p)
        r = np.corrcoef(o, base)[0, 1]
        summ.append({"condition": name, "mean_delta_x1e3": mu, "p_mean": pm,
                     "n_sig_bh": int((q < 0.05).sum()), "n_nominal": int((p < 0.05).sum()),
                     "r_with_original": r, "share_of_original": mu / mu0})
        for b, x, pp, qq in zip(order, o, p, q):
            per.append({"condition": name, "biome": b, "delta_x1e3": x, "p": pp, "q": qq})
    s = pd.DataFrame(summ)
    print(s.round(3).to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_".join(which)
    s.to_csv(OUT / f"transform_alignment_{tag}.csv", index=False)
    pd.DataFrame(per).to_csv(OUT / f"transform_alignment_perbiome_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
