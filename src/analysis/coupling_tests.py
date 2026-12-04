"""Subset tests that probe where the biome alignment sits.

Each test takes a subset of motifs, treats it as its own corpus and asks
whether, inside that subset, the motifs told in a biome resemble that biome's
photographs more than the subset's motifs told elsewhere (taxon-stratified
Delta on iNaturalist, same construction as the main statistic).

  sky        motifs whose subject is the sky (Berezkin sections A and I)
  seeingas   motifs in which a natural form is read as a being

For each subset the script reports the mean Delta over biomes, a permutation
p-value (membership rows shuffled among the subset's motifs) and where the
subset falls among random subsets of the same size and breadth mix.

Usage: python src/analysis/coupling_tests.py sky [--collapsed]
"""
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EMB = ROOT / "dataset/imagery/embeddings/siglip2-large"
MAP = ROOT / "dataset/mapping_v2"
OUT = ROOT / "paper/tables"
N_PERM = 2000
N_RAND = 1000


def load(collapsed=False):
    tag = "collapsed" if collapsed else "abstract"
    me = np.load(EMB / f"motif_emb_llm_pass2_{tag}_sentpooled.npy")
    meta = pd.read_parquet(EMB / ("motif_meta_llm_pass2_collapsed_sentpooled.parquet"
                                  if collapsed else "motif_meta_llm_pass2_sentpooled.parquet"))
    v = meta["valid"].values
    me = me[v]
    mids = meta[v]["motif_id"].astype(str).tolist()
    length = meta[v]["n_sentences"].values.astype(float)
    ie = np.load(EMB / "inat_basic/img_emb.npy")
    im = pd.read_parquet(EMB / "inat_basic/img_paths.parquet").reset_index(drop=True)
    ib = im["photo_biome_wwf"].fillna("").values
    tx = im["iconic_taxon"].fillna("").values

    from motif_specificity_controls import biome_motif_membership_count
    mb, _ = biome_motif_membership_count()
    all_b = sorted({b for s in mb.values() for b in s})
    order = [b for b in all_b if (ib == b).sum() >= 50]
    K = len(order)
    inmem = np.zeros((len(mids), K), bool)
    for i, mid in enumerate(mids):
        s = mb.get(mid, set())
        for j, b in enumerate(order):
            inmem[i, j] = b in s
    breadth = np.array([len(mb.get(m, ())) for m in mids])

    taxa = [t for t in np.unique(tx) if t and t != "N/A"]
    S = (me @ ie.T).astype(np.float32)
    S -= S.mean(1, keepdims=True)
    P = np.full((S.shape[0], K), np.nan, dtype=np.float32)
    for j, bj in enumerate(order):
        cols = [S[:, (ib == bj) & (tx == t)].mean(1) for t in taxa
                if ((ib == bj) & (tx == t)).sum() >= 20]
        if cols:
            P[:, j] = np.mean(np.vstack(cols), axis=0)
    return mids, P, inmem, breadth, length, order


def deltas(P, inmem, mask, min_n=5):
    """Per-biome Delta inside the subset `mask` (x1e3); NaN where too few."""
    out = np.full(P.shape[1], np.nan)
    for j in range(P.shape[1]):
        a = mask & inmem[:, j]
        b = mask & ~inmem[:, j]
        if a.sum() >= min_n and b.sum() >= min_n and not np.isnan(P[0, j]):
            out[j] = (P[a, j].mean() - P[b, j].mean()) * 1000
    return out


def run(name, mask, mids, P, inmem, breadth, order, rng):
    obs = deltas(P, inmem, mask)
    idx = np.where(mask)[0]
    null = np.empty((N_PERM, len(obs)))
    for r in range(N_PERM):
        perm_in = inmem.copy()
        perm_in[idx] = inmem[rng.permutation(idx)]
        null[r] = deltas(P, perm_in, mask)
    used = ~np.isnan(obs)
    mu = np.nanmean(obs)
    mu_null = np.nanmean(null[:, used], axis=1)
    p_mu = (1 + (mu_null >= mu).sum()) / (N_PERM + 1)
    p_b = (1 + (null >= obs).sum(0)) / (N_PERM + 1)

    # random subsets with the same size and breadth mix, drawn from the rest
    grp = np.where(breadth <= 3, 0, np.where(breadth <= 7, 1, 2))
    rest = ~mask
    rand = []
    for _ in range(N_RAND):
        pick = np.zeros(len(mask), bool)
        for g in range(3):
            pool = np.where(rest & (grp == g))[0]
            k = min(int((mask & (grp == g)).sum()), len(pool))
            pick[rng.choice(pool, k, replace=False)] = True
        rand.append(np.nanmean(deltas(P, inmem, pick)[used]))
    rand = np.array(rand)

    print(f"\n== {name}: {int(mask.sum())} motifs, {int(used.sum())} biomes testable")
    print(f"mean Delta = {mu:+.3f} x1e-3   permutation p = {p_mu:.4f}   "
          f"(null mean {mu_null.mean():+.3f})")
    print(f"random subsets of same size and breadth mix: mean {rand.mean():+.3f}, "
          f"5th-95th pct {np.percentile(rand, 5):+.3f} to {np.percentile(rand, 95):+.3f}; "
          f"subset sits at pct {100 * (rand < mu).mean():.0f}")
    df = pd.DataFrame({"biome": order, "delta_x1e3": obs, "p": p_b,
                       "n_in": [(mask & inmem[:, j]).sum() for j in range(len(order))]})
    df = df[used].sort_values("delta_x1e3", ascending=False)
    print(df.round(3).to_string(index=False))
    df.insert(0, "subset", name)
    return df, {"subset": name, "n_motifs": int(mask.sum()), "mean_delta": mu, "p_perm": p_mu,
                "rand_mean": rand.mean(), "rand_p5": np.percentile(rand, 5),
                "rand_p95": np.percentile(rand, 95), "pct_among_random": 100 * (rand < mu).mean()}


SKY = re.compile(
    r"\b(sun|moon|stars?|constellations?|pleiades|orion|ursa|big dipper|milky way|venus|"
    r"morning star|evening star|polar star|polaris|eclipse|rainbow|thunder|lightning|"
    r"aurora|comet|meteor|celestial|luminar(y|ies))\b", re.I)

# a natural form read as a being, or a being fixed into a natural form
SEEING_SKY = re.compile(
    r"\b(spots? (on|of) the moon|man in the moon|(seen|visible) (on|in) the (moon|sun|sky)|"
    r"in the moon\b|"
    r"(pleiades|orion|ursa|big dipper|milky way|constellations?|stars?|rainbow|thunder|"
    r"lightning|sun|moon|aurora|polar star|venus|morning star|evening star) "
    r"(is|are) (a |an |the |\w+ )?\w+|"
    r"(turn|become|became|transform)\w* (in)?to (a |an |the )?(stars?|constellations?))", re.I)
SEEING_EARTH = re.compile(
    r"\b(petrif\w+|"
    r"(turn|become|became|transform)\w* (in)?to (a |an |the )?"
    r"(stones?|rocks?|mountains?|hills?|islands?|cliffs?|lakes?|rivers?|trees?)|"
    r"(rocks?|stones?|mountains?|hills?|islands?|cliffs?|lakes?|rivers?|trees?) "
    r"(is|are|was|were) (a |an |the |\w+ )?"
    r"(person|people|man|men|woman|women|giants?|body|bodies|bones?|blood|hair|being|beings)|"
    r"(footprints?|tracks?|traces?|imprints?) (of|left by) )", re.I)


def subsets(mids):
    m = pd.read_parquet(MAP / "motifs.parquet")
    m["motif_id"] = m["motif_id"].astype(str)
    m = m.set_index("motif_id").reindex(mids)
    text = (m["name_en"].fillna("") + ". " + m["description_en"].fillna("")).values
    sky = np.array([bool(SKY.search(t)) for t in text])
    s_sky = np.array([bool(SEEING_SKY.search(t)) for t in text]) & sky
    s_earth = np.array([bool(SEEING_EARTH.search(t)) for t in text])
    return {"sky": sky, "sky_seeingas": s_sky, "sky_other": sky & ~s_sky,
            "earth_seeingas": s_earth & ~s_sky, "seeingas": s_sky | s_earth,
            "not_sky": ~sky}, text


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    which = [a for a in sys.argv[1:] if not a.startswith("--")] or ["sky"]
    collapsed = "--collapsed" in sys.argv
    mids, P, inmem, breadth, length, order = load(collapsed)
    sub, text = subsets(mids)
    rng = np.random.default_rng(0)
    print(f"text: {'class words collapsed' if collapsed else 'anonymised'}; "
          f"{len(mids)} motifs, {len(order)} biomes")
    full = deltas(P, inmem, np.ones(len(mids), bool))
    print(f"full corpus mean Delta = {np.nanmean(full):+.3f} x1e-3")
    tabs, summ = [], []
    for w in which:
        df, s = run(w, sub[w], mids, P, inmem, breadth, order, rng)
        tabs.append(df); summ.append(s)
    suffix = "_collapsed" if collapsed else ""
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(tabs).to_csv(OUT / f"coupling_tests_perbiome{suffix}.csv", index=False)
    pd.DataFrame(summ).to_csv(OUT / f"coupling_tests_summary{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
