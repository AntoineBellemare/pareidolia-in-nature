"""Build the de-duplicated Places365 scene set.

In the original manifest three scene categories were mapped to two biomes
each, so 179 images were counted twice. Here every category belongs to one
biome:
  forest/broadleaf, forest_path -> Temperate Broadleaf & Mixed Forests
  swamp                         -> Flooded Grasslands & Savannas
Tropical & Subtropical Dry Broadleaf Forests is dropped: once forest/broadleaf
is assigned elsewhere its only remaining category is tree_farm (plantations).

Reads  places365_strict/{img_emb.npy,img_paths.parquet}
Writes places365_dedup/{img_emb.npy,img_paths.parquet}
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EMB = ROOT / "dataset/imagery/embeddings/siglip2-large"
SINGLE = {
    "forest/broadleaf": "Temperate Broadleaf & Mixed Forests",
    "forest_path": "Temperate Broadleaf & Mixed Forests",
    "swamp": "Flooded Grasslands & Savannas",
}
DROP_BIOMES = {"Tropical & Subtropical Dry Broadleaf Forests"}


def main():
    src, dst = EMB / "places365_strict", EMB / "places365_dedup"
    dst.mkdir(exist_ok=True)
    m = pd.read_parquet(src / "img_paths.parquet").reset_index(drop=True)
    e = np.load(src / "img_emb.npy")
    keep = np.ones(len(m), bool)
    for cat, biome in SINGLE.items():
        keep &= ~((m.places_name == cat) & (m.photo_biome_wwf != biome)).values
    keep &= ~m.photo_biome_wwf.isin(DROP_BIOMES).values
    keep &= ~m.duplicated(subset=["sub_path"]).values | keep  # no-op guard
    out = m[keep].reset_index(drop=True)
    assert out.sub_path.is_unique, "an image is still counted twice"
    out.to_parquet(dst / "img_paths.parquet"); np.save(dst / "img_emb.npy", e[keep])
    print(f"{len(m)} rows -> {len(out)} unique images, {out.photo_biome_wwf.nunique()} biomes")
    print(out.groupby("photo_biome_wwf").size().to_string())


if __name__ == "__main__":
    main()
