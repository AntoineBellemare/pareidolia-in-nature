"""Per-taxon tests behind the taxonomic-decomposition paragraph of the Results.

Reads the per-(biome x taxon) marginal Delta for the anonymised text and for
the class-word-collapsed text, and reports

  1. each taxon against zero across biomes (one-sided Wilcoxon signed-rank,
     Benjamini-Hochberg across taxa), for both encodings;
  2. the per-taxon drop caused by the collapse (two-sided Wilcoxon on the
     paired biome values, BH across taxa);
  3. the paired contrast of the mammal drop against the plant drop.

Writes paper/tables/taxon_contrast_tests.csv.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
EMB = ROOT / "dataset/imagery/embeddings/siglip2-large"
OUT = ROOT / "paper/tables/taxon_contrast_tests.csv"


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = np.empty_like(p)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        prev = min(prev, p[i] * len(p) / (len(p) - rank))
        q[i] = prev
    return q


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    a = pd.read_csv(EMB / "v3_byTaxon_sentpool_iNat.csv")
    b = pd.read_csv(EMB / "v3_byTaxon_sentpool_collapsed_iNat.csv")
    m = a.merge(b, on=["biome", "taxon_group"], suffixes=("_anon", "_coll"))
    m = m[m.taxon_group != "all"]
    rows = []
    for t, g in m.groupby("taxon_group"):
        g = g.dropna(subset=["delta_anon", "delta_coll"])
        va, vc = g.delta_anon.values * 1000, g.delta_coll.values * 1000
        ok = len(g) >= 6
        rows.append({
            "taxon": t, "n_biomes": len(g),
            "mean_anon": va.mean(), "mean_collapsed": vc.mean(),
            "p_anon_gt0": stats.wilcoxon(va, alternative="greater")[1] if ok else np.nan,
            "p_collapsed_gt0": stats.wilcoxon(vc, alternative="greater")[1] if ok else np.nan,
            "mean_drop": (va - vc).mean(),
            "p_drop": stats.wilcoxon(va - vc)[1] if ok else np.nan,
        })
    r = pd.DataFrame(rows)
    for c in ["p_anon_gt0", "p_collapsed_gt0", "p_drop"]:
        r[c.replace("p_", "q_")] = bh(r[c].fillna(1).values)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT, index=False)
    print(r.round(3).to_string(index=False))

    m["drop"] = (m.delta_anon - m.delta_coll) * 1000
    piv = m[m.taxon_group.isin(["Mammalia", "Plantae"])].pivot(
        index="biome", columns="taxon_group", values="drop").dropna()
    p = stats.wilcoxon(piv.Mammalia, piv.Plantae)[1]
    print(f"\nmammal drop vs plant drop: p = {p:.3f} (n = {len(piv)} biomes)")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
