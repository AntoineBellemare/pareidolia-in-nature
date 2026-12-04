"""Split each anonymised motif text into part-of-speech bags.

For every motif the anonymised English text is tagged with NLTK and its
content words are sorted into three bags: nouns, verbs, and qualities
(adjectives and adverbs). Each bag keeps unique lower-cased words in order of
first appearance. Output: dataset/analysis/pos_bags.csv

The bags are embedded by src/embedding/transform_embed.py (task `bags`).
"""
from pathlib import Path
import re
import sys

import nltk
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ANA = ROOT / "dataset/analysis"
STOP = set("""be is are was were been being am have has had having do does did doing
say says said go goes went gone get gets got come comes came make makes made take takes
took taken give gives gave given other same such own many much more most several certain
then there here also so very too not only just now again once ever never always
one two three first second place people person character thing""".split())
PLACEHOLDER = re.compile(r"\[(place|people)\]", re.I)


def bags(text):
    text = PLACEHOLDER.sub(" ", text)
    out = {"noun": [], "verb": [], "quality": []}
    for sent in nltk.sent_tokenize(text):
        for w, t in nltk.pos_tag(nltk.word_tokenize(sent)):
            w = w.lower()
            if not w.isalpha() or len(w) < 3 or w in STOP:
                continue
            k = ("noun" if t.startswith("NN") else "verb" if t.startswith("VB")
                 else "quality" if t.startswith(("JJ", "RB")) else None)
            if k and w not in out[k]:
                out[k].append(w)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p2 = pd.read_csv(ANA / "llm_rewrite_specA_gemini_pass2.csv")
    p2 = p2[p2["status"] == "OK"].copy()
    p2["motif_id"] = p2["motif_id"].astype(str)
    text = (p2["refined_oneliner_en"].fillna("").astype(str) + " "
            + p2["refined_translated_abstract_en"].fillna("").astype(str))
    rows = []
    for mid, t in zip(p2["motif_id"], text):
        b = bags(t)
        rows.append({"motif_id": mid, **{k: " ".join(v) for k, v in b.items()},
                     **{f"n_{k}": len(v) for k, v in b.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(ANA / "pos_bags.csv", index=False)
    print(df[["n_noun", "n_verb", "n_quality"]].describe().round(1).to_string())
    for k in ["noun", "verb", "quality"]:
        print(k, "|", df[k].iloc[3][:160])
    print("wrote", ANA / "pos_bags.csv")


if __name__ == "__main__":
    main()
