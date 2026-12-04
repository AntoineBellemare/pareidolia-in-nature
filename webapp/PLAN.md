# Myth-to-biome companion page (plan)

## Goal

A visitor types a myth. The page shows which biomes the text leans toward, the closest motifs in the Berezkin catalogue, and iNaturalist photographs of the ecosystems it aligns with. It runs the paper's own model and measure, so the visitor sees the paper's method applied to one text.

## What the pipeline already gives us (checked on main)

- Text encoder `google/siglip2-large-patch16-384`, 1024-d. A motif embedding is the mean of its sentence embeddings (nltk sentence split, capped at 50 sentences), from `src/embedding/sentence_pooled_siglip.py`.
- The paper's biome score is linear in the myth embedding. `recompute_all.py` subtracts each motif's mean similarity over all images, so the score for biome b equals t·(c_b − c̄), with c_b the mean image embedding of biome b and c̄ the mean over all images. The stratified score averages per-taxon centroids and is also a fixed 14×1024 matrix. The image side therefore ships as about 100 kB.
- 2,158 motif embeddings (2158×1024) with LLM-clean English text and tradition and biome links.
- 46,481 iNat images whose metadata carries `photo_url_medium`, `license` and `attribution`, so photos load from iNat with credit and need no rehosting.
- Expected per-myth strength. A linear classifier on the anonymised text reaches balanced accuracy 0.37 over 10 biomes against a chance level of 0.10 (`biome_tell_textonly.py`, 5-fold CV). Image-side own-biome retrieval sits at the 64th percentile. The signal is solid at corpus level and modest for a single myth, and the page wording follows from that.

## What the visitor sees

1. A text box with five or six preloaded public-domain myths, so a result shows before anyone types. English works best because the paper embedded English text.
2. A toggle between "names removed" (default) and "as written". Removed mode turns species into class words, places and peoples into placeholders, and drops biome words (forest, desert, tundra, steppe, jungle and similar), mirroring the paper's anonymisation. Both results sit side by side as a small version of the paper's identity-naming test.
3. Biome bars. All 14 biomes ranked with a chance line, and the held-out accuracy printed under the bars.
4. A map of WWF biomes with the top biome highlighted and dots for the traditions of the closest motifs.
5. Closest motifs. The top 8 by cosine, each with its anonymised English abstract, Berezkin motif code linking to the catalogue, and its traditions and their biomes.
6. Ecosystem photographs. A grid of iNat photos from the top biome, ranked by similarity to the visitor's myth, each with license and photographer credit.
7. Sentence highlights. Each sentence is coloured by how far it pushes toward the top biome. These contributions are exact, since pooling is a mean and the score is linear.
8. A "How this works" panel with the method in a few sentences, the accuracy numbers, a Limitations section, and links to the paper and code.

## Architecture

- A static front end in plain HTML and JS. All data assets are precomputed.
- The only heavy runtime step is embedding the visitor's sentences with the SigLIP-2 text tower. It sits behind one `embed(sentences)` function with two interchangeable backends.
  - **A, recommended first.** A small FastAPI service on a free Hugging Face Space (PyTorch, CPU). It uses the paper's exact checkpoint, so results match the paper. Text goes to the server and is never logged.
  - **B, optional later.** In-browser inference with transformers.js and a quantised ONNX text tower (roughly 300 MB first download, cached afterwards). Hosting becomes fully static and the text stays on the visitor's machine. It needs a parity test, with cosine ≥ 0.99 against PyTorch on the 2,158 motifs and the same top biome on ≥ 98% of them.
- Scoring, nearest motifs, image ranking, masking and sentence contributions all run in the browser on precomputed arrays.

| asset | shape | approx. size |
|---|---|---|
| biome score matrices (iNat marginal + stratified) | 2 × 14 × 1024 fp32 | 115 kB |
| classifier weights | ≤14 × 1024 | 60 kB |
| motif index | 2158 × 1024 fp16 (or PCA-256) | 4.4 MB (1.1 MB) |
| motif metadata (text, codes, traditions, biomes) | JSON, gzipped | ~1.5 MB |
| image index (~300 per biome) | 4,200 × 256 fp16 after PCA | 2.2 MB |
| image metadata (URL, license, credit) | JSON | 0.5 MB |
| biome map | simplified TopoJSON | ~1 MB |
| masking dictionaries (species to class word, peoples, places, biome words) | JSON | ~1 MB |

Total about 10 MB, plus the model if backend B is used.

## Phases

### Phase 0. Decisions and permissions
- Hosting can wait. The backend switch keeps it open.
- Ask Berezkin and Duvakin whether the page may show catalogue-derived abstracts. The page shows our anonymised English rewrites and links each motif to its catalogue entry.
- Display iNat photos only, with per-photo license and credit. Places365 stays out of the display because its terms cover research use.
- Confirm the license of the Ecoregions 2017 polygons and credit it on the map.

### Phase 1. Choose and evaluate the predictor (offline, local)
`webapp/build/evaluate_predictor.py`, held-out 5-fold CV on motifs. Labels follow `biome_tell_textonly.py` (primary biome), with a multi-label score against every biome a motif occurs in.

| candidate | input |
|---|---|
| A. image-side score (the paper's measure) | argmax of t·(c_b − c̄) |
| B. text kNN | biome vote of the k nearest motifs |
| C. logistic regression on text | the 0.37 baseline |
| D. logistic regression on both | 14 image-side scores + text embedding |

- Report top-1, top-3, balanced accuracy and calibration against chance and against shuffled labels.
- Domain-shift check. Berezkin abstracts are terse summaries and visitors will write narratives, so score 15 to 20 public-domain narrative myths with known biomes (Grimm, Kalevala, Popol Vuh, Inuit and Aboriginal Australian tales, for example).
- Masking check. Run the dictionary masker on raw Berezkin text and compare its predictions with the LLM-clean text.
- Decision gate. The best held-out model drives the headline bars, and candidate A always drives the photo panel. If accuracy on the narrative set sits near chance, the page presents an "affinity profile" and avoids the word "predict".

### Phase 2. Export assets
`webapp/build/export_assets.py` writes every asset in the table to `webapp/site/assets/`, plus a manifest with the checkpoint name, git commit and the Phase 1 numbers that the page displays.

### Phase 3. Embedding backend
`webapp/space/app.py` exposes `POST /embed` taking sentences and returning 1024-d vectors. Limits are 50 sentences and 5,000 characters per request, with rate limiting and no text logging. Parity test: re-embed 50 catalogue motifs and require cosine ≥ 0.9999 against the stored embeddings.

### Phase 4. Front end
In `webapp/site/`, build a sentence splitter tested against nltk on sample strings, plus the masker, scorer, nearest-motif search, image ranker, d3-geo map and results layout. Cover phone width, dark mode and keyboard and screen-reader access.

### Phase 5. Text and review
Write the page copy in the paper's voice. Add a Limitations section covering per-myth accuracy, English input, narrative versus summary style, Berezkin coverage biases and approximate masking. Review with Mar.

### Phase 6. Launch
Host the page, link it from the paper's Data and code availability section and from the README, and record a short demo clip for talks.

## Open decisions (recommendation first)

1. Embedding backend. HF Space first (exact and free), or in-browser ONNX (static, heavy first load).
2. Default view. Names removed (the paper's claim), or as written.
3. Headline wording. "Predicts" or "leans toward", settled by the Phase 1 gate.
4. Places365. Scores shown as a second opinion, or left out entirely.

## What sets the pace

The code gets written inside our sessions. Elapsed time depends on these:

- Your calls at three checkpoints: the Phase 1 gate on wording, hosting and backend, and the page's look and copy.
- Compute. The Phase 1 evaluation runs locally in minutes. The parity test re-embeds motifs on the GPU.
- Replies from outside, mainly Berezkin and Duvakin about showing abstracts, and Mar's review.
- Usage limits. Expect three or four sessions: Phases 1 and 2, then Phases 3 and 4, then Phases 5 and 6 with fixes from review.
