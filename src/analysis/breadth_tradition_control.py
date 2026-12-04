"""Breadth gradient controlled for the number of traditions carrying a motif.

Breadth (number of biomes) correlates strongly with the number of traditions
that carry a motif, and each abstract pools the variants of all its
traditions. This script asks whether the breadth gradient survives when
tradition count is held roughly constant (bands) and in a per-motif
regression with breadth, tradition count and length entered together.

(Adapted from breadth_length_control.py; original docstring follows.)
Breadth-gradient sensitivity to a text-property confound.

Referee concern: universal (wide-breadth) motifs are longer / more abstract /
less biome-lexical, so the breadth gradient could be a text-property artefact
rather than ecological decoupling. We test whether breadth still predicts
per-motif own-biome alignment AFTER controlling for motif length.

Per-motif own-biome alignment delta_m = (taxon-stratified mean similarity of
motif m to its OWN biome's images) - (mean over the other biomes). Regress
delta_m on breadth (number of biomes a motif spans) and length (number of
sentences), standardized; report partial effects. Also report the breadth
gradient within length terciles.
"""
from pathlib import Path
import numpy as np
import pandas as pd

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ROOT = Path(__file__).resolve().parents[2]
EMB = ROOT / "dataset/imagery/embeddings/siglip2-large"
MAP = ROOT / "dataset/mapping_v2"
from make_phase2_figures import short_biome


def primary_and_breadth(motif_ids):
    trad = pd.read_parquet(MAP / "traditions.parquet")
    tm = pd.read_parquet(MAP / "tradition_motif.parquet"); tm["motif_id"] = tm["motif_id"].astype(str)
    b = trad.set_index("oid")["biome_wwf"].to_dict()
    prim, nb, nt = {}, {}, {}
    for mid, sub in tm.groupby("motif_id"):
        c = {}
        for oid in sub["oid"]:
            x = b.get(oid)
            if isinstance(x, str) and x != "N/A":
                c[x] = c.get(x, 0) + 1
        if c:
            prim[mid] = max(c, key=c.get); nb[mid] = len(c); nt[mid] = sum(c.values())
    return prim, nb, nt


def main():
    me = np.load(EMB / "motif_emb_llm_pass2_abstract_sentpooled.npy")
    meta = pd.read_parquet(EMB / "motif_meta_llm_pass2_sentpooled.parquet")
    v = meta["valid"].values
    me = me[v]
    mids = meta[v]["motif_id"].astype(str).tolist()
    length = meta[v]["n_sentences"].values.astype(float)
    ie = np.load(EMB / "inat_basic/img_emb.npy")
    im = pd.read_parquet(EMB / "inat_basic/img_paths.parquet").reset_index(drop=True)
    ib = im["photo_biome_wwf"].fillna("").values
    tx = im["iconic_taxon"].fillna("").values

    prim, nb, ntd = primary_and_breadth(mids)
    ntrad = np.array([ntd.get(m, 0) for m in mids], dtype=float)
    primA = np.array([prim.get(m) for m in mids], dtype=object)
    breadth = np.array([nb.get(m, 0) for m in mids], dtype=float)

    biomes = sorted({p for p in primA if p})
    order = [b for b in biomes if (ib == b).sum() >= 50 and (primA == b).sum() >= 20]
    K = len(order)
    taxa = [t for t in np.unique(tx) if t and t != "N/A"]

    S = (me @ ie.T).astype(np.float32); S -= S.mean(1, keepdims=True)
    P = np.full((S.shape[0], K), np.nan, dtype=np.float32)
    for j, bj in enumerate(order):
        cols = [S[:, (ib == bj) & (tx == t)].mean(1) for t in taxa
                if ((ib == bj) & (tx == t)).sum() >= 20]
        if cols:
            P[:, j] = np.mean(np.vstack(cols), axis=0)

    # membership: motif m is "in" biome b if b is among its traditions' biomes
    from motif_specificity_controls import biome_motif_membership_count
    mb, _ = biome_motif_membership_count()
    inmem = np.zeros((len(mids), K), bool)
    for i, mid in enumerate(mids):
        s = mb.get(mid, set())
        for j, b in enumerate(order):
            if b in s:
                inmem[i, j] = True

    def agg_mu(mask):
        """Aggregate stratified muDelta over the K biomes, with the in-biome set
        restricted to motifs in `mask` (matches the headline Delta construction)."""
        ds = []
        for j in range(K):
            inb = inmem[:, j] & mask
            outb = ~inmem[:, j]
            if inb.sum() >= 5 and outb.sum() >= 5:
                ds.append(P[inb, j].mean() - P[outb, j].mean())
        return np.mean(ds) * 1000 if ds else np.nan

    valid_motif = ~np.isnan(P).any(axis=1)
    vm = valid_motif
    print(f"n = {int(vm.sum())} motifs; corr(breadth, n_trad) = "
          f"{np.corrcoef(breadth[vm], ntrad[vm])[0,1]:+.3f}; "
          f"corr(breadth, log n_trad) = {np.corrcoef(breadth[vm], np.log(ntrad[vm]))[0,1]:+.3f}", flush=True)
    G = [("specific(1-3)", breadth <= 3), ("semi(4-7)", (breadth >= 4) & (breadth <= 7)),
         ("universal(8+)", breadth >= 8)]
    print("Overall: " + "  ".join(f"{n}={agg_mu(vm & g):+.3f} (n={int((vm&g).sum())})" for n, g in G), flush=True)
    print("Gradient within tradition-count bands (stratified muDelta x1e-3; n motifs):", flush=True)
    rows = []
    for lo, hi in [(1, 5), (6, 10), (11, 20), (21, 40), (41, 80), (81, 10000)]:
        band = vm & (ntrad >= lo) & (ntrad <= hi)
        cells = []
        for n, g in G:
            m = band & g
            cells.append(f"{agg_mu(m):+7.3f} ({int(m.sum()):4d})" if m.sum() >= 30 else f"   --   ({int(m.sum()):4d})")
            rows.append({"band": f"{lo}-{hi}", "group": n, "n": int(m.sum()),
                         "mu_delta_x1e3": agg_mu(m) if m.sum() >= 30 else np.nan})
        print(f"  n_trad {lo:>3}-{hi:<5} " + "   ".join(cells), flush=True)
    pd.DataFrame(rows).to_csv(EMB / "v3_breadth_tradcount_control.csv", index=False)

    # permutation test: shuffle breadth-group labels within each tradition-count band
    grp = np.where(breadth <= 3, 0, np.where(breadth <= 7, 1, 2))
    bands = [(6, 10), (11, 20), (21, 40), (41, 80)]
    def stat(g):
        d = []
        for lo, hi in bands:
            band = vm & (ntrad >= lo) & (ntrad <= hi)
            mu = [agg_mu(band & (g == k)) if (band & (g == k)).sum() >= 30 else np.nan for k in range(3)]
            for k in (0, 1):
                if not np.isnan(mu[k]) and not np.isnan(mu[k + 1]):
                    d.append(mu[k] - mu[k + 1])
        return np.mean(d), len(d)
    obs, npairs = stat(grp)
    rng = np.random.default_rng(7); null = []
    for _ in range(1000):
        g = grp.copy()
        for lo, hi in bands:
            idx = np.where(vm & (ntrad >= lo) & (ntrad <= hi))[0]
            g[idx] = rng.permutation(grp[idx])
        null.append(stat(g)[0])
    null = np.array(null)
    print(f"Within-band narrower-minus-broader difference: mean {obs:+.3f} x1e-3 over {npairs} "
          f"adjacent comparisons; null mean {null.mean():+.3f}; "
          f"p = {(1 + (null >= obs).sum()) / (1 + len(null)):.4f}", flush=True)

    # per-motif alignment: own (member) biomes minus non-member biomes
    a = np.full(len(mids), np.nan)
    for i in range(len(mids)):
        if vm[i] and inmem[i].any() and (~inmem[i]).any():
            a[i] = P[i, inmem[i]].mean() - P[i, ~inmem[i]].mean()
    ok = ~np.isnan(a)
    z = lambda x: (x - x.mean()) / x.std()
    y = z(a[ok]); xb = z(breadth[ok]); xt = z(np.log(ntrad[ok])); xl = z(np.log(length[ok] + 1))
    from scipy import stats
    def ols(X, names):
        X1 = np.column_stack([np.ones(len(y))] + X)
        beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
        res = y - X1 @ beta; dof = len(y) - X1.shape[1]
        se = np.sqrt(np.diag(np.linalg.inv(X1.T @ X1)) * (res @ res) / dof)
        for n, b_, s_ in zip(names, beta[1:], se[1:]):
            print(f"    {n:12s} beta = {b_:+.3f}  (se {s_:.3f}, t = {b_/s_:+.2f}, p = {2*stats.t.sf(abs(b_/s_), dof):.2g})", flush=True)
    print(f"Per-motif regression (n = {int(ok.sum())}; standardised):", flush=True)
    print("  breadth alone:"); ols([xb], ["breadth"])
    print("  log n_trad alone:"); ols([xt], ["log n_trad"])
    print("  breadth + log n_trad:"); ols([xb, xt], ["breadth", "log n_trad"])
    print("  breadth + log n_trad + log length:"); ols([xb, xt, xl], ["breadth", "log n_trad", "log length"])
    # residual breadth: breadth relative to what tradition count predicts
    print("Spearman(alignment, breadth) =", "%.3f" % stats.spearmanr(a[ok], breadth[ok])[0],
          " partial given log n_trad =",
          "%.3f (p=%.2g)" % stats.spearmanr(a[ok] - np.polyval(np.polyfit(xt, a[ok], 1), xt),
                                   breadth[ok] - np.polyval(np.polyfit(xt, breadth[ok], 1), xt)), flush=True)


if __name__ == "__main__":
    main()
