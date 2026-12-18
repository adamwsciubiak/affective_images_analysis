# CLAUDE.md: Study 3, structure of per-image ratings: humans vs vision-language models

Study-specific guidelines. The global rules (working with the user, notebook workflow, language, notes for
the report, shared code) are in the root `CLAUDE.md` and apply here too, **especially: add nothing to the code
that the user did not explicitly ask for (suggest and ask instead), keep the reasoning in markdown cells above
and below each code cell, and back every result in the notes with a code cell**.

**Status:** started 2026-12-14. A **small side project for another course**. It will be **excluded from the
thesis analysis**, so its data live in this folder (`data/`), not in the project-wide `data/`. Keep the scope
small: when a step could be skipped or postponed, say so. The user will not have much time to present it, so
keep the notebook lean (e.g. no listing of rejected images).

**Change of scope (2026-12-17, agreed with the course supervisor): no clustering.** The study analyzes the
correlations and the structure already computed and focuses on **deepening the interpretation**. Small extra
analyses are allowed only if they help to understand what is already there. Everything about clustering is kept
in *If the study is to be continued* below.

## Where we left off (2026-12-17)

- **Done:** step 1 (loading, Gemini dropped, granularity table with humans as reference) and step 2 in
  `LAI-GAI_humans_vs_ai.ipynb`: 12 × 12 Spearman matrices per source; similarity of the emotion structures
  (Spearman + Mantel); RSA (Euclidean, Spearman, Mantel, 9,999 shuffles, ~1.5 min); the rule for combining
  the models (holds for all 5); separate 3D PCA per source; consensus (mean); 3D PCA humans vs consensus;
  2D PCA fitted on humans with the consensus projected; spread of each emotion (SD across images, ratio to
  humans). Markdown reasoning above and conclusions below every cell; notes updated.
- **The user edits cells by hand** (global rule 2): never change them; tell the user if a change affects them.
  Hand-edited at the time of writing: the to-do cell at the top, setup text, the loading and Gemini cells,
  both granularity markdown cells, an empty code cell and an empty markdown cell. The user's to-do cell
  lists: reorder the notebook; (done) 3D PCA projected on human axes; MDS probably not needed, maybe UMAP vs
  t-SNE instead.
- Fourth round (2026-12-15): similarity section simplified to a check before combining the models (12 × 12 →
  structure 6 × 6 → RSA 6 × 6 → rule → 2D PCA of humans and models); the spread of the single models and the
  "reading together"/GPT-4.1 explanation removed (the user found it confusing). Consensus section: consensus →
  12 × 12 humans vs consensus → RSA consensus → spread consensus (with a reading guide: weight in distances
  ∝ ratio²) → distributions humans vs consensus (`plot_distribution_overlay`, new; `plot_distributions` of
  study 1 untouched) → 2D PCA humans vs consensus. Only 2D PCA kept. Heatmaps vmin = 0.75.
- Fifth round (2026-12-15): image-preview server (`start_image_server`, cell at the top; the user chose the
  URL approach because of the future Streamlit interface; thumbnails 320 px; tooltip = target emotion bold,
  gap, 12 means with the highest bold; specific message when the server is not running); interactive 2D PCA
  (`pca_projection` + `plot_embedding`, replacing the matplotlib `plot_pca`); t-SNE (separate maps, PCA start)
  and UMAP (fitted on humans, consensus transformed) for humans vs consensus, with parameters and distortions
  below each plot. Hover with images not testable by Claude: the user checks it in VS Code.
- Step 3 done (2026-12-16): pre-testing with `clusterability_tests`, decided by the user before the results:
  dip on distances (described as main) + dip on PCA, all 480 images, raw scale, structure if any dip p < .05;
  **no Silverman** (families); classic dip (`reduction = "none"`) only for illustration, outside the rule.
  Results: all four dips p < .001 (humans: distances 0.0148, PCA 0.0456; consensus: 0.0026, 0.0444). Classic
  cells deleted by the user. Silverman on all 480 images added for illustration (all p < .001), `Passed` column.
  Step-3 notes appended to the notes cell with the user's permission (2026-12-16).
- **The notes cell was edited outside Claude** (key-limitation block about image versions at the top, added
  2026-12-15/16): do not change its existing text without the user's permission.
- **2026-12-17:** pre-testing cells removed (user) and the step-3 notes section removed with them; added the
  section *A closer look: humans vs consensus* (difference matrix, agreement per emotion, profiles by target
  emotion, selectivity, co-elevated emotions in the top quarter of each image's range, top-10 disagreement
  images) and an *Interpretation* cell (similarities, differences, cautions); notes updated. Key results:
  the consensus is **not** more selective overall (2.56 vs 2.60 co-elevated emotions); the differences
  concentrate on Awe, Excitement and Neutral; top disagreements = snarling/attacked animals (hypothesis: shown vs
  evoked emotion). The user added a `# Presentation` heading (hand-edited) before the notes.
- **Presentation (2026-12-17):** five markdown cells under the user's `# Presentation` heading (Background,
  Research question, Methods, Results, Discussion/limitations/conclusions; ~30 min), written from the LAI-GAI
  paper (`LAIGAI-main-paper.pdf`, Behnke et al., 2026, AMPPS) and the LAI-GAI parts of `2602.00123v2.pdf`;
  results refer to the notebook cells by their headings. The "fire = anger" example of web-scraped datasets is
  the user's illustration, not from the papers.
- **Research questions (2026-12-17, agreed):** main question "can VLMs stand in for human raters when validating
  affective images, and for which uses of the ratings?"; RQ1 one model or several, RQ2 selecting images, RQ3 pure vs
  mixed, RQ4 matching images, RQ5 norms (table "use → what the model must reproduce → analysis"). The notebook is
  ordered by RQ1–RQ5 (level-1 headers), granularity opens RQ1; the presentation was rewritten slide by slide (22
  slides) on this structure; the 480 × 480 and 12 × 12 group-distance cells stay in the notebook but not on slides.
  `LAI-GAI_humans_vs_ai copy.ipynb` is the user's backup: never touch it. No new analyses wanted.
- The key-limitation block at the top of the notes (written outside Claude) still mentions clustering (ARI) and
  pre-testing (Silverman): now outdated for this study; ask the user before changing it.
- Note: `functions.py` also contains `clusterability_tests` and the repo has `clusterability.R`, written in
  another session (study 2); do not touch them here.
- Resolved pending note: the chat claim "weak Intern/Qwen-7B most human-like" was **not confirmed** (Spearman,
  5 models, 480 images): GPT-4.1 least human-like overall (0.87) is confirmed; Intern/Qwen-7B are closest only
  in the block of positive emotions. Notes contain the verified version only.
- Suggestions not added (ask): the consensus in the granularity table (check that averaging removed the
  duplicated profiles); emotion-structure similarity of the consensus vs the humans.

## Goal

- Compare the **structure** of per-image emotion ratings given by **humans** with the structure of ratings
  **predicted by vision-language models (VLMs)** for the same 480 AI-generated LAI-GAI images.
- Each image is a profile of mean ratings of the **12 discrete emotions** (1–7). Only the emotions are
  analyzed (the 6 affective scales are not, not even to describe clusters).
- The comparison is made with correlations: the emotion structure (12 × 12 matrices and their similarity), RSA
  (the arrangement of the images), the spread and the distributions of the emotions, and projections (PCA, t-SNE,
  UMAP). **No clustering** (see *Change of scope*). The emphasis is on the interpretation.

## Data

| file | contents |
|---|---|
| `data/LAIGAI-human-reg.csv` | Human means used in the study (the paper's ground truth, used as published). 480 images (`image`), `*_Mean` / `*_Std` of 18 scales, `n`, `target_emotion`, flags. |
| `data/models/LAIGAI-reg-<model>.csv` | Model means: `image`, `*_Mean` / `*_Std` of 18 scales. Six models from `results/LAIGAI/reg/` of https://github.com/filnow/VAA-VLM. |

Column names: lower case with spaces (`attachment love_Mean`); the notebook maps them to `style.py` names.
Model ratings: one prompt per image and per scale, 50 samples at temperature 0.5 (paper, Task 2).

## Analysis decisions

Decided (each has a note in the notebook):
- Per-image means (`reg`); `cls` and `context` rejected.
- Human means: `LAIGAI-human-reg.csv` as published (no re-cleaning with the rules of studies 1–2).
- Only the 12 discrete emotions.
- Gemini-2.5-Flash rejected (15 blocked images). Five models: GPT-4.1, Gemma-3-27B, Qwen-2.5-VL-72B,
  Qwen-2.5-VL-7B, InternVL-3.5-8B.
- No `_Std`.
- Raw 1–7, no row operations.
- **Consensus = mean of the 5 models** as the model source (rule: each model closer to the other models than to
  the humans on both RSA and the emotion structure; holds for all 5); **no jitter**.
- Comparison measures: 12 × 12 Spearman matrices + their similarity (Spearman, Mantel); RSA (Euclidean,
  Spearman, Mantel, 9,999 shuffles, one-sided, uncorrected); spread of each emotion (SD across images).
- Visualizations: interactive 2D PCA fitted on the humans (sources projected), t-SNE, UMAP; image preview server.

## If time allows

- **⚠️ MOST IMPORTANT: mark the versions of the same image.** The 480 images are the AI images of S1 (96), S2 (144) and
  S3 (240). By file names they come from about 243 source images, and 94 of them form 47 pairs of identical files (chat
  check, 2026-12-15). The versions are **ignored for now** (user's decision). Consequences for this study:
  - the Mantel p-values (RSA) can be too small: they assume exchangeable, independent images. The r values are
    descriptive, but count repeated scenes more than once;
  - (only if the clustering is resumed) the agreement of the partitions (ARI) would describe about 243 scenes, not 480;
  - Silverman's test is unreliable on all 480 images. **Step 3:** use the procedure of
    `literature/Clustability/CLAUDE.md`, *Decision rule*.
  Full list: `MOST_IMPORTANT_DECISIONS.md`, point 1.

## Plan of the study

Steps, in order (one at a time, step by step with the user). Remind the user of the next step.
1. **Loading and checks.** Done.
2. **Similarity of the models (and with humans), consensus, humans vs consensus.** Done.
3. **Pre-testing (clusterability).** Done (before the change of scope; keep or drop: the user decides).
4. **Deeper interpretation** of the correlations and structure, with small extra analyses only where they help.
5. **Report** (for the course).

## If the study is to be continued

Everything decided or planned for the clustering before the change of scope (2026-12-17):
- **Pre-testing as a gate:** decision rule fixed before the results (dip on distances as main + dip on PCA, all 480
  images, raw scale, structure if any dip p < .05; no Silverman because of the versions of the same image). Both
  sources passed (all p < .001), so the clustering could start.
- **Clustering** of the humans and of the consensus **separately with the same pipeline**; single models not
  clustered (granular data); k = 2 … 18 (project-wide rule; an optimum at 18 must be flagged); proposed reduced
  method set: k-means, Ward, GMM; optimal k per method and validation index (see
  `literature/aggregated_validity_indexes/CLAUDE.md`).
- **Comparison of the structures:** optimal k per source; ARI between the human and the consensus partitions (at
  the same k and at each source's optimal k); matching of cluster profiles (e.g. Hungarian matching of centroids;
  level differences matter here); cross-tabulation of the clusters.
- **Families:** the ARI would describe about 243 scenes, not 480; any stability assessment would be overestimated
  (see *Reminders for Claude*).
- Hypothesis from t-SNE/UMAP to check with clustering: Craving as a separate group in both sources.

## Reminders for Claude

- **⚠️ Stability and the ignored versions of the same image.** Whenever the user starts or discusses a **stability**
  assessment (split halves, bootstrap, prediction strength, consensus), remind them **before any code is written** that
  versions of one scene land on both sides of a split, so stability is overestimated. Say what it means for the planned
  measure and what can be claimed. Details: `MOST_IMPORTANT_DECISIONS.md`, point 1.
- **⚠️ Comparing S1–S3 within the 480 images.** If the user wants to compare or split the data by study, remind them that
  S3 contains versions of the scenes of S1 and S2, so it is not a replication on new images. Analyze critically what such
  a comparison is worth and whether it is worth the work in this small side project, and recommend doing or skipping it.
- The user will send literature for each step; remind them if a step starts without it. Suggestions so far
  (from memory, to be checked): Kriegeskorte, Mur & Bandettini (2008, RSA); Mantel (1967); Hubert & Arabie
  (1985, ARI); Ogg et al. (2025, arXiv:2508.14214); Behnke et al. (2026, LAI-GAI).
- Results of this study must not leak into the thesis analysis (studies 1–2).
