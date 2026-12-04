# Paper 2: perceptual sources of myth and pareidolia (notes)

Status: ideas only, nothing run except the exploratory tests listed at the end. Kept apart from the current paper by decision of 2026-12-04.

## Question

One source of myth, and of archetypal stories, may be pareidolia in nature: seeing figures, faces and creatures in rocks, clouds, the moon and vegetation. This links to animism and to imaginary creatures. The broader question is how resolving perceptual ambiguity relates to the divine in animist traditions.

Working term for the variable: the **perceptual source** (or perceptual mode) of a motif, meaning the kind of perceptual event a motif explains or comes from. "Man carved on the moon" is clearly seeing-as. Other motifs come from social interaction and have no perceptual source.

## Literature to build on

- Guthrie, S. 1993. Faces in the Clouds: A New Theory of Religion. Religion as anthropomorphism, resolving ambiguous percepts as agents. Closest existing theory.
- Barrett, J. L. 2000. Hyperactive agency detection (Trends in Cognitive Sciences).
- Andersen, M. 2019. Predictive coding in agency detection (Religion, Brain & Behavior).
- Lewis-Williams, D. 2002. The Mind in the Cave. Imagery from altered states and rock relief.
- Wisher et al. 2024. Cave relief guides figure placement.
- Hamilton et al. 2024. "Faces in Things" pareidolia dataset (MIT).
- Animism: Bird-David 1999, Viveiros de Castro 1998, Descola 2013.
- d'Huy 2013 (cosmic hunt) for sky motifs and their spread.

## Candidate approaches

| | Approach | Idea |
|---|---|---|
| A | Seeing-as markers | Flag pareidolic motifs by formulas in the wording ("the spots on the moon are", "turned to stone, the rock can still be seen", "shape of", "looks like") |
| B | Perceptual-source codebook with a local LLM | Code every motif on mode, modality and object, validate against human coding |
| C | Moon orientation test | Moon markings appear rotated by latitude, so the figure a tradition sees should depend on its latitude |
| D | Biome pareidolia rate | Run a face or pareidolia detector over the biome photographs and compare with the share of motifs with animate landscapes |
| E | Ambiguity and the unseen | Low-visibility biomes (closed canopy, fog, long twilight) should have more heard or glimpsed beings, open biomes more sky and landform figures |
| F | Petrified beings and geology | "Turned to stone" motifs should be more frequent near anthropomorphic rock formations (OpenStreetMap features) |

### A. Seeing-as markers
"Can still be seen today" is a strong marker, since the story explains a form visible now. Misses motifs that leave the resemblance implicit.

### B. Codebook
Axes:
- Mode: seeing-as, agency in sound or motion, explaining a feature of an animal or plant, sky and weather events, dreams and visions, social or moral.
- Modality: sight, sound, body.
- Object: sky, landform, organism, weather, people.

Coding by a local open-weights model (no metered API calls; model download of about 10 GB needs the user's approval). Two human coders on about 200 motifs for agreement. B is the variable that D, E and F need.

### C. Moon orientation (most decisive)
1. Render the full moon at the rotations seen from each tradition's latitude (across the night).
2. Score candidate figures with SigLIP ("a rabbit", "a man's face", "a woman carrying water", "a toad").
3. Test whether a tradition's reported figure fits its own rotations better than those of other latitudes.

A prediction that a description-only account does not make. Risk: figures spread by contact, so use a permutation null that respects language families.

### D. Biome pareidolia rate
Reuses the iNaturalist and Places365 photographs and the local GPU setup. Gives a pareidolia measure on the environment side.

### E. Ambiguity and the unseen
Visibility per biome from the photographs (depth, openness). Outcome from the B coding. Speaks most directly to ambiguity and the divine.

### F. Petrified beings and geology
Simple to explain, noisy geographic data.

## Recommendation at the time
Start with B and C. B builds the variable, C is the test where pareidolia predicts something no other account does. D is the cheapest follow-up.

## Open design questions
1. Unit of analysis: motif (B, E) or tradition share (C, F).
2. Scope and venue of the second paper.

## Exploratory results already in the repo (from the first paper's side tests)
- Seeing-as sky motifs (103): alignment +0.54 (p = .055), +0.46 with class words collapsed, against +0.15 for other sky motifs and +0.11 for the corpus. Contrast p = .09 to .19. Suggestive, underpowered.
- Sky motifs (267): +0.32, p = .048.
- Transformed photographs: texture only keeps 90 % of the alignment, habitat only 83 %, organism only 75 %, edge drawing 49 %.
- Word bags: nouns +0.11, verbs +0.04, quality words +0.03 (n.s.).

Code: `src/analysis/coupling_tests.py` (regexes SKY, SEEING_SKY, SEEING_EARTH), `src/analysis/pos_bags.py`, `src/embedding/transform_embed.py`, `src/analysis/transform_alignment.py`. Tables: `paper/tables/coupling_tests_*.csv`, `paper/tables/transform_alignment_*.csv`.
