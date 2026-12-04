"""Supplementary figure: how much of the myth-image alignment survives when the
photographs keep only their texture and colour.

Reads paper/tables/texture_alignment.csv and texture_alignment_by_taxon.csv
(src/analysis/texture_alignment.py). Writes paper/figures/figS_texture.png.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "paper/tables"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
CORPUS = {"inat": ("iNaturalist photographs", "#257de0", "o"),
          "places": ("Places365 landscapes", "#f47230", "s")}
TAXON = {"Aves": ("Birds", "#00b894", "o"), "Mammalia": ("Mammals", "#f2a600", "s"),
         "Insecta": ("Insects", "#ee7fac", "^"), "Plantae": ("Plants", "#008a17", "D")}
TILES = ["resized", "grid4", "grid8", "grid16", "grid32"]
TILE_LAB = ["whole", "96", "48", "24", "12"]
NOFORM = ["grid16", "grey16", "phase", "pixels", "shape"]
NOFORM_LAB = ["24 px\ncolour", "24 px\ngrey", "phase\nscrambled", "colour\nonly", "edges\nonly"]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-0.08, 1.1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])


def err(d):
    return np.vstack([d["share"] - d["share_lo"], d["share_hi"] - d["share"]])


def main():
    s = pd.read_csv(TAB / "texture_alignment.csv").set_index(["corpus", "condition"])
    t = pd.read_csv(TAB / "texture_alignment_by_taxon.csv").set_index(["taxon", "condition"])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1, 1.1]})

    ax = axes[0]
    x = np.arange(len(TILES))
    for k, (lab, col, mk) in CORPUS.items():
        d = s.loc[k].loc[TILES]
        dx = -0.06 if k == "inat" else 0.06
        ax.errorbar(x + dx, d["share"], yerr=err(d), color=col, marker=mk, ms=4.5, lw=1.6,
                    capsize=0, elinewidth=1, mec="white", mew=0.6, label=lab, zorder=3)
    ax.set_xticks(x, TILE_LAB)
    ax.set_xlabel("width of shuffled tiles (px)")
    ax.set_ylabel("alignment kept (share of whole photo)")
    style(ax)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.07), fontsize=7, handlelength=1.6)

    ax = axes[1]
    x = np.arange(len(NOFORM))
    for k, (lab, col, mk) in CORPUS.items():
        cond = [c for c in NOFORM if (k, c) in s.index]
        d = s.loc[k].loc[cond]
        xi = np.array([NOFORM.index(c) for c in cond]) + (-0.12 if k == "inat" else 0.12)
        ax.errorbar(xi, d["share"], yerr=err(d), color=col, marker=mk, ms=4.5, ls="none",
                    capsize=0, elinewidth=1, mec="white", mew=0.6, label=lab, zorder=3)
    ax.set_xticks(x, NOFORM_LAB, fontsize=7)
    ax.set_xlabel("what the photograph keeps")
    style(ax)

    ax = axes[2]
    x = np.arange(len(TILES))
    for k, (lab, col, mk) in TAXON.items():
        d = t.loc[k].loc[TILES]
        ax.plot(x, d["share"], color=col, marker=mk, ms=4, lw=1.6, mec="white", mew=0.6,
                label=lab, zorder=3)
        ax.annotate(lab, (x[-1], d["share"].iloc[-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK)
    ax.set_xticks(x, TILE_LAB)
    ax.set_xlim(-0.3, len(TILES) - 0.2)
    ax.set_xlabel("width of shuffled tiles (px), iNaturalist")
    style(ax)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.07), fontsize=7, handlelength=1.6)

    for ax, letter in zip(axes, "ABC"):
        ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
                ha="right", va="bottom")
    fig.tight_layout(w_pad=1.2)
    out = ROOT / "paper/figures/figS_texture.png"
    fig.savefig(out, dpi=300)
    print("wrote", out)


if __name__ == "__main__":
    main()
