"""Within-macro-area biome-swap null (fast, standalone).

Each tradition is reassigned to a different biome that is also represented
in its own Glottolog macro-area; motif-to-biome membership is rebuilt and the
taxon-stratified delta recomputed. Same definition as the swap block in
biome_tell.py, vectorised, with +1-smoothed p-values and Benjamini-Hochberg
correction across biomes.

Output: v3_glottolog_swap_null.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from glottolog_swap import macroarea_from_coords

ROOT = Path(__file__).resolve().parents[2]
EMB = ROOT / "dataset/imagery/embeddings/siglip2-large"
MAP = ROOT / "dataset/mapping_v2"
N_PERMS, MIN_BIOME_IMGS, MIN_TAXON_IMGS = 1000, 50, 20


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n); prev = 1.0
    for r in range(n - 1, -1, -1):
        i = o[r]; prev = min(prev, p[i] * n / (r + 1)); q[i] = prev
    return q


def main():
    me = np.load(EMB / "motif_emb_llm_pass2_abstract_sentpooled.npy")
    meta = pd.read_parquet(EMB / "motif_meta_llm_pass2_sentpooled.parquet")
    v = meta["valid"].values; me = me[v]
    motif_ids = meta[v]["motif_id"].astype(str).tolist()
    midx = {m: i for i, m in enumerate(motif_ids)}
    ie = np.load(EMB / "inat_basic/img_emb.npy")
    im = pd.read_parquet(EMB / "inat_basic/img_paths.parquet").reset_index(drop=True)
    img_biome = im["photo_biome_wwf"].fillna("").values
    img_taxon = im["iconic_taxon"].fillna("").values

    trad = pd.read_parquet(MAP / "traditions.parquet")
    trad["macroarea"] = [macroarea_from_coords(a, b) for a, b in zip(trad.lat, trad.lon)]
    trad = trad[trad.biome_wwf.apply(lambda x: isinstance(x, str) and x != "N/A")].reset_index(drop=True)
    print(trad["macroarea"].value_counts(dropna=False).to_string(), flush=True)
    tm = pd.read_parquet(MAP / "tradition_motif.parquet")
    tm["motif_id"] = tm["motif_id"].astype(str)
    tidx = {o: i for i, o in enumerate(trad.oid)}
    inc = np.zeros((len(trad), len(motif_ids)), dtype=bool)      # tradition x motif
    for o, m in zip(tm.oid, tm.motif_id):
        if o in tidx and m in midx:
            inc[tidx[o], midx[m]] = True

    biomes = sorted(trad.biome_wwf.unique())
    bcode = {b: j for j, b in enumerate(biomes)}
    tb = trad.biome_wwf.map(bcode).values

    # per (biome, taxon) mean residualised similarity per motif
    strata = sorted([t for t in pd.unique(img_taxon) if t and t != "N/A"])
    per = {}
    for b in biomes:
        bm = img_biome == b
        if bm.sum() < MIN_BIOME_IMGS:
            continue
        rows = []
        for t in strata:
            m = bm & (img_taxon == t)
            if m.sum() >= MIN_TAXON_IMGS:
                s = ie[m] @ me.T
                rows.append(s.mean(0))
        if len(rows) >= 2:
            per[b] = np.vstack(rows)
    # residualise per motif (subtract motif mean over all images)
    gm = (ie @ me.T).mean(0)
    per = {b: x - gm for b, x in per.items()}

    def delta(b, in_b):
        if in_b.sum() < 5 or (~in_b).sum() < 5:
            return np.nan
        x = per[b]
        return float((x[:, in_b].mean(1) - x[:, ~in_b].mean(1)).mean())

    def membership(tb_now):
        return {b: inc[tb_now == bcode[b]].any(0) for b in per}

    obs_m = membership(tb)
    obs = {b: delta(b, obs_m[b]) for b in per}

    # swap: every tradition gets a different biome present in its macro-area
    rng = np.random.default_rng(0)
    groups = []
    for ma, sub in trad.groupby("macroarea"):
        here = np.unique(tb[sub.index.values])
        groups.append((sub.index.values, here))
    null = {b: [] for b in per}
    for k in range(N_PERMS):
        tb_new = tb.copy()
        for idx, here in groups:
            if len(here) < 2:
                continue
            for i in idx:
                others = here[here != tb[i]]
                tb_new[i] = rng.choice(others)
        mem = membership(tb_new)
        for b in per:
            null[b].append(delta(b, mem[b]))
        if (k + 1) % 200 == 0:
            print(f"  swap {k+1}/{N_PERMS}", flush=True)

    rows = []
    for b in per:
        n = np.array(null[b]); n = n[~np.isnan(n)]
        rows.append({"biome": b, "delta_strat_observed": obs[b],
                     "null_mean": n.mean(), "null_std": n.std(), "n_null_valid": len(n),
                     "p_swap_null": (1 + int((n >= obs[b]).sum())) / (1 + len(n))})
    df = pd.DataFrame(rows).sort_values("delta_strat_observed", ascending=False)
    df["q_bh"] = bh(df["p_swap_null"].values)
    df.to_csv(EMB / "v3_glottolog_swap_null.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.round(6).to_string())
    print(f"mean observed {df.delta_strat_observed.mean()*1e3:+.3f}, mean null {df.null_mean.mean()*1e3:+.3f} (x1e-3)")
    print(f"p<.05 unadjusted: {(df.p_swap_null<.05).sum()}/{len(df)};  BH q<.05: {(df.q_bh<.05).sum()}/{len(df)}")


if __name__ == "__main__":
    main()
