"""Box 1 (key concepts) rendered as an image for insertion in the manuscript."""
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper/figures/box1_key_concepts.png"

ROWS = [
    ("Motif", "A recurring narrative element, such as an episode or an image, "
              "recorded across several traditions."),
    ("Motif abstract", "Berezkin's summary of a motif, which gathers the variants told "
                       "by every tradition that carries it."),
    ("Tradition", "An ethnolinguistic group in the catalogue, located by its coordinates."),
    ("Biome", "One of the 14 WWF terrestrial biome types, such as tundra or tropical "
              "moist forest."),
    ("Breadth", "The number of biomes in which a motif's traditions are found."),
    ("Alignment (Δ)", "How much more similar a biome's images are to the motifs told "
                           "in that biome than to motifs told elsewhere."),
]

WRAP = 68
LINE = 0.215      # inches per text line
GAP = 0.13        # inches between rows
HEAD = 0.55       # header band height, inches
PAD = 0.22
W = 7.0

ACCENT = "#2f5d50"
FILL = "#f4f1ea"
INK = "#222222"


def main():
    wrapped = [(t, textwrap.wrap(d, WRAP)) for t, d in ROWS]
    body = sum(len(w) * LINE for _, w in wrapped) + GAP * (len(wrapped) - 1)
    H = HEAD + PAD + body + PAD
    fig = plt.figure(figsize=(W, H), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    m = 0.04
    ax.add_patch(FancyBboxPatch((m, m), W - 2 * m, H - 2 * m,
                                boxstyle="round,pad=0,rounding_size=0.12",
                                fc=FILL, ec=ACCENT, lw=1.2))
    ax.text(PAD + 0.05, H - HEAD / 2 - 0.05, "Box 1", fontsize=12, fontweight="bold",
            color=ACCENT, va="center", ha="left")
    ax.text(PAD + 0.72, H - HEAD / 2 - 0.05, "Key concepts", fontsize=12,
            color=INK, va="center", ha="left")
    ax.plot([PAD, W - PAD], [H - HEAD, H - HEAD], color=ACCENT, lw=0.8)

    y = H - HEAD - PAD
    for term, lines in wrapped:
        ax.text(PAD + 0.05, y, term, fontsize=10, fontweight="bold", color=ACCENT,
                va="top", ha="left")
        for k, ln in enumerate(lines):
            ax.text(1.75, y - k * LINE, ln, fontsize=10, color=INK, va="top", ha="left")
        y -= len(lines) * LINE + GAP

    fig.savefig(OUT, dpi=300, facecolor="white")
    print(OUT)


if __name__ == "__main__":
    main()
