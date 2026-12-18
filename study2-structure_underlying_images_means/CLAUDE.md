# CLAUDE.md: Study 2, structure underlying per-image mean ratings

Study-specific guidelines. The global rules (working with the user, notebook workflow, language, notes for
the report, shared code) are in the root `CLAUDE.md` and apply here too.

**Status: current focus** (since 2026-12-10, at the supervisor's request; study 1 is on hold).

## Where we left off (2026-12-15)

- **Done:** data file `LAI-GAI_means_self-excluded.csv` (built by `make_means_self_excluded.py`); preprocessing
  decided (raw 1–7, no row operations; see *Analysis decisions*); design decisions for k, validation and the
  search space; the notebook `LAI-GAI.ipynb` has the data loading (`images`, `EMOTIONS`) and the notes.
- **The numbers in the notes** (skewness, precision, preprocessing comparison, GMM/BIC check) come from
  exploratory checks run in the chat on `LAI-GAI_means_self-excluded.csv`. No notebook cell reproduces them
  yet; when the corresponding steps are built, the cells should reproduce them (or the notes be updated).
- **Next:** **pre-testing (clusterability)**: the two dip tests on all images (approved), with a note on the decision
  to leave out Silverman's test in *Notes for the report*. The literature for pre-testing **was sent** (2026-12-15): Neville et al.
  (2026) and Adolfsson et al. (2019), in `literature/Clustability/`. **Read `literature/Clustability/CLAUDE.md`
  first**: how to run the tests (`clusterability_tests` in `functions.py`), the warnings, and the decision
  rule. The tests have not been run on the real ratings yet.
- **Claude's other literature suggestions so far:** pre-testing: Hartigan & Hartigan (1985, dip test);
  Bezdek & Hathaway (2002, VAT); validation: Tibshirani, Walther & Hastie (2001, gap
  statistic), Tibshirani & Walther (2005, prediction strength), Hennig (2007, stability), Milligan & Cooper
  (1985), Arbelaitz et al. (2013); general: Hennig (2015), Dalmaijer, Nord & Astle (2022).
- **Old analysis notebook:** its elements were judged earlier for study 1 (65,000 single ratings), where
  VAT/iVAT, hierarchical clustering and UMAP/t-SNE were rejected as too heavy. With 943 images they are
  feasible again: re-evaluate them for this study when suggesting steps (and propose them for approval).
- **Shared code:** `functions.py` already has `describe_ratings`, `plot_distributions` and
  `plot_correlation_heatmaps` (from study 1). `style.py` keys are the capitalized raw names (`Fear`,
  `Attachment_love`), while this file uses `fear_mean`: map the column names before using the style.

## Goal

- Find out which **types of images** there are, based on the emotions they evoke on average: cluster the
  images by their profile of mean ratings of the 12 discrete emotions.
- **Unit of analysis:** an image (its mean ratings over raters). A cluster is a type of image with a
  typical ("average rater") emotional profile, not a type of individual reaction.
- **Two aims, both served by the multiverse:**
  1. **Substantive:** what is the typology of the images, and is it stable across the multiverse?
  2. **Methodological:** how do the researcher's analytic decisions (researcher degrees of freedom) change
     the typology? Comparisons of analytic choices are results in their own right: show and describe them.
- Preprocessing is fixed (see below); the multiverse varies other choices. Every decision and every
  rejected alternative gets a note in *Notes for the report*.

## Plan of the study

Steps, in order (one at a time, step by step with the user). Remind the user of the next step, and say so
explicitly if a step is about to be skipped.
1. **LAI-GAI end to end with one set of parameter values:** preprocessing → pre-testing (clusterability
   analysis) → clustering → validation (aggregated metrics) → visual exploration → analysis of the results.
   In this step, also define a **standard format of the results** (tidy tables: one row per run with the
   method, its parameters and k; the cluster label of every image; every validation score), so that the
   multiverse and the UI can reuse it.
   **Pre-testing:** procedure in `literature/Clustability/CLAUDE.md`, *Decision rule* (on all images).
   **⚠️ Versions of the same image are ignored for now** (user's decision, 2026-12-15; see *If time allows*). Until they
   are marked, stability measures are overestimated: check them on the independent subset.
2. **Replication within LAI-GAI:** check whether the typology found on some of the studies S1–S6 recurs on the
   others (e.g. prediction strength or centroid transfer between studies). A cheap rehearsal of step 7.
   **Warning: the studies do not have independent images.** Versions of the same source, and even identical
   files, occur in several studies. By file names, all images of S3 and S4, 92% of S5, 84% of S6, 38% of S2 and
   31% of S1 have a version in another study. Replication between studies would therefore mostly compare versions
   of the same images. While the versions are ignored: compare S1 with S2 (no shared source image by file name), or
   limit the claim (the typology recurs for other versions and other raters, not for new images).
   **Before starting, analyze with the user whether this step is worth the work** (see *Reminders*).
3. **Multiverse analysis of LAI-GAI** (see *Reminders*).
4. **Streamlit UI** for interactive visualization of the results, built **after** the multiverse on top of the
   standard results format (built before, it would have to be rebuilt for the multiverse). Keep it light:
   the UI is not required by the thesis and can easily eat time.
5. **Analysis and multiverse of the other datasets.**
6. **Comparison of the results across datasets** (see *Reminders*).
7. **Cross-dataset validation** (see *Reminders*).

The user will send literature for each step. Remind them if they start a step without it, and suggest
helpful literature yourself (see the global `CLAUDE.md`).

## Data

**Use `data/LAI-GAI/LAI-GAI_means_self-excluded.csv` for this study** (not the original `LAI-GAI_means.csv`).

| file | contents |
|---|---|
| `data/LAI-GAI/LAI-GAI_means_self-excluded.csv` | **The data of this study.** One row per image (943 images, studies S1–S6): `*_mean` / `*_std` of the 12 emotions, the 6 affective scales and `target_emo_ind_score`; `n` = number of ratings (54–93); `target_val/aro/mot` (mean rating on the scale matching the image's target); `target_emotion`, `is_positive`, `is_arousing`, `is_approach`, `used_in_study`; `is_ai`, `culture`, `prompt_gpt` (taken from the original file). Built by `make_means_self_excluded.py` in this folder. |
| `data/LAI-GAI/LAI-GAI_means.csv` | The original per-image file. Used only as the source of the image metadata (`is_ai`, `culture`, `prompt_gpt`). |
| `data/LAI-GAI/raw/S1–S6_data.csv` | Trial-level ratings, the input of `make_means_self_excluded.py`. |

`make_means_self_excluded.py` applies the same cleaning as study 1 (before its missing-value and
minimum-ratings steps, which concern single reactions): the rules of `data/LAI-GAI/exclusion rules.md`
(attention check, consent, age 18–100; single-image ratings; all-empty rows dropped) plus the removal of
repeated sessions on the same images (6 sessions: S3 P1174; S5 P008, P051, P333, P412; S6 P297; P333 is a
copy of P322). Result: 2,464 participants, 68,316 ratings. Differences from the original file: means and SDs
changed for 121 images (0.019 on average, at most 0.11); `n` lower by 1 for 70 images and by 2 for 68;
`target_emo_ind_score` corrected for 1 image; rating-derived columns of the original (`is_efficient`,
`is_max`, `discreteness`, `intensity`, `success_index`, …) are not included (undocumented formulas).

Facts:
- Ratings on a 1–7 scale. Column names are lower case (`fear_mean`), unlike the raw files (`Fear`).
- 847 AI-generated images and 96 originals. The raw `is_AI` flag is wrong for 53 images; use `is_ai` of the
  per-image files. Images form **families** (an original and its AI versions), which are not independent;
  some files are byte-identical (see the earlier analysis in `archive/`).
- **Versions of the same image** (checked in the chat on 2026-12-15; by file names, so the numbers are approximate
  until the table of sources is built):
  - about 270 source images, 1–13 versions each; about 8% of the variance of the ratings lies within a source;
  - at least 80 groups of **byte-identical** files (174 images; 94 of them are repeats), almost always used in
    different studies and rated by different people. The files of the 96 originals are not available;
  - **file names are not a sufficient rule.** The same number can mean different scenes: `anger_new_11` (polluted
    beach; `_ai_age*` a graffiti sprayer; `_ai_sex*` an argument), `fear_new_2` (S2 vs `_ai_age*`),
    `craving_new_2`, `_3`, `_4` (S2 vs the cultural versions, which are different dishes). Different names can mean
    the same file: `craving_new_12` = `craving_new_4_midj_euna`, `craving_new_14` = `craving_new_3_midj_euna`,
    `craving_new_8` = `craving_new_2_midj_euna`, `craving_new_9` = `craving_new_2_midj_as`,
    `people_364_v_mid` = `people_364_v_ai_sex2`. Spelling: `faces_172_h` / `faces_172_midj`, `picture197_mid`.
    Only some of the groups were checked by looking at the images.
- Image means are very reliable: 0.92–0.99 of their variance between images is signal (lowest: Neutral 0.92, Awe 0.94).

## Analysis decisions

Decided:
- Cluster per-image means of the 12 discrete emotions (the 6 affective scales describe the clusters).
- **Preprocessing is fixed for the whole study** (the multiverse varies other choices and is complex enough):
  - axis 1 (operations on a row): **none**. Keep the full profile: level, scatter and shape all enter the
    distances. Row centering / row standardization change the research question;
  - axis 2 (metric): **raw 1–7 scale**. All emotions share one scale, centroids are directly interpretable.
- **Do not distort the clusters:** neutral images and the real differences between the levels of the
  emotions must stay visible. Do not transform the data to reduce skewness: the skewness comes from the
  mixture of image groups, i.e. it is the cluster signal.
- GMM (if used) is fitted on the raw means; its BIC-based k is read together with the distance-based
  methods and null models, because skewed clusters can make GMM over-extract components.
- Rejected preprocessing (reasons in the notes): z-score, range (min–max), Yeo-Johnson / Box-Cox per
  emotion, rank / quantile normalization, median/IQR scaling, winsorizing, row centering, row standardization.
- **To-do if time allows:**
  - **⚠️ MOST IMPORTANT: mark the versions of the same image** (a table with the source image of every image: names +
    identical files + manual corrections; see *Versions of the same image*). Consequences of ignoring them, accepted on
    2026-12-15: Silverman's test is unreliable on all images; stability is overestimated; replication between S1–S6 is
    not a real replication; scenes with many versions weigh more in the clusters. Full list:
    `MOST_IMPORTANT_DECISIONS.md`, point 1;
  - a comparison with a variance-stabilizing scale, logit of (x − 0.5)/7 preferred over log (log increases
    the skew of high ratings);
  - **taxometric analysis** (MAMBAC, MAXEIG, L-Mode with the comparison curve fit index, CCFI), as a
    complement to the pre-testing step: it asks whether a structure is categorical (a taxon) or dimensional.
    Paper sent by the user: "Taxometric Analysis: An Empirically Grounded Approach to Implementing the
    Method", https://doi.org/10.1177/0093854807307027. Limits to check before using it: it tests one taxon
    against its complement (two groups), not a typology of up to 18 clusters, so it fits targeted questions
    (e.g. is a negative-image or a fear-image group a taxon?); it needs indicators that separate the groups
    well and correlate weakly within groups (the emotions correlate strongly within valence); the standard
    implementation is the R package `RTaxometrics` (no Python equivalent).
- **k = 2 … 18** (⌊1.5 × 12 emotions⌋) for methods that need k; the optimal k is chosen per method from the
  validation scores (project-wide decision, see the global `CLAUDE.md`, with its consequences).
- **Parameters and methods:** the widest rational parameter space and as many rational methods as time allows.
- **Aggregated validation metrics** are used on purpose, to make the interpretation of a very large set of
  results feasible. The user knows this is a researcher's decision (note in *Notes for the report*). The
  aggregation rule must be fixed before the results are seen.
- Data: means recomputed from the raw files with the cleaning of study 1 (`LAI-GAI_means_self-excluded.csv`,
  see *Data*).

## Reminders for Claude

- **⚠️ Stability and the ignored versions of the same image.** Whenever the user starts or discusses a **stability**
  assessment (split halves, bootstrap, prediction strength, consensus), remind them **before any code is written** that
  versions of one scene land on both sides of a split, so stability is overestimated. Say what it means for the planned
  measure and what can be claimed. Details: `MOST_IMPORTANT_DECISIONS.md`, point 1.
- **⚠️ Comparing the studies S1–S6 (especially important).** Before this step, remind the user that the studies share
  scenes and identical files, so it is not a replication on new images. Then **analyze critically whether the step is
  worth doing at all** and give a clear recommendation (do it, do a smaller version, or skip it):
  1. what exactly would be replicated (other raters? other versions? new images?) and for which pairs of studies;
  2. which claim in the thesis it would support, and whether that claim is needed;
  3. the cost (time, code, pages) compared with the other remaining steps;
  4. the alternatives: only S1 vs S2 (no shared scenes by file name, but only 192 and 144 images), another dataset
     (cross-dataset validation, really new images), or marking the versions first.
- **Multiverse (step 3).** When the study reaches it, remind the user of these suggestions and **ask for their
  plan, based on the multiverse literature they will have read**:
  - define the decisions and their options before running anything; keep only principled (rational)
    options, because arbitrary ones inflate the multiverse (Del Giudice & Gangestad, 2021);
  - control the number of branches (methods × k × parameters × data variants multiply quickly);
  - plan how the results will be summarized for both aims: stability of the typology (distribution of the
    chosen k across branches; how often each pair of images lands in the same cluster) and the effect of the
    decisions (which decisions change the partition most, e.g. ARI between branches broken down by decision);
  - how k is chosen in each branch (the project-wide rule: k = 2 … ⌊1.5 × number of emotions⌋, best k per method and
    validation index).
- **Comparison across datasets (step 6) and cross-dataset validation (step 7).** When the study reaches them,
  remind the user to settle first:
  - harmonization: datasets may differ in emotions, scales and numbers of raters; comparisons are possible
    only on shared emotions (or by matching profiles), with identical preprocessing;
  - definitions: *comparison* = do similar types appear in the other datasets (e.g. matching centroids);
    *validation* = do clusters learned on dataset A recur in dataset B (e.g. prediction strength across
    datasets, or classifying B with A's centroids and comparing with B's own clustering, ARI).

- **Logit robustness test.** Remind the user of it twice: when the LAI-GAI analysis is finished
  (before the multiverse is introduced) and again after the multiverse. Claude's assessment: do not make the
  metric a multiverse axis; instead run one targeted robustness test at the end:
  - logit of (x − 0.5)/7 only, not log (logit was better on every check);
  - only for the final solution (the final k and the 1–2 main methods);
  - report one table: whether the chosen k recurs and how well the partitions agree (ARI).

  It takes a few code cells and answers the most likely question of a reviewer. If GMM is one of the main
  methods, the test is more needed than "if time allows". The final assessment depends on the user's
  multiverse plan.

