# CLAUDE.md: Study 1, structure underlying emotion ratings

Study-specific guidelines. The global rules (notebook workflow, language) are in the root `CLAUDE.md`
and apply here too.

**Status: on hold since 2026-12-10.** The supervisor asked to focus on study 2 (clustering of per-image
means) first. Do not develop this study further until the user resumes it.
Where it stopped: cleaning, within-person centering and descriptive statistics (distributions; total /
within- / between-person correlations) are done in `LAI-GAI.ipynb`, with *Notes for the report*. Pending
when resumed: the user's decisions on the elements of the old analysis notebook proposed in the chat
(PCA with parallel analysis on centered data, null-model comparison, prediction strength split by
participants or studies, clustree, cluster profiling; rejected: VAT/iVAT, UMAP/t-SNE, Ward and density-based
methods on 65,000 rows), then the choice of k for k-means.

## Goal

The study has two aims of equal weight:
1. **Substantive:** find out which **types of emotional reactions** occur when people view affective images.
2. **Methodological:** show how the researcher's analytic decisions (researcher degrees of freedom)
   change the results and their interpretation. Comparisons of analytic choices (e.g. raw vs centered
   data, total vs within- vs between-person correlations, cleaning rules) and their descriptions are
   **wanted results**, not side notes: show and describe them, and record them in *Notes for the report*.
   Later they feed the multiverse analysis.

- **Unit of analysis:** a single reaction, i.e. one participant's ratings of one image
  (participant × image), **not** per-image mean ratings.
- **Interpretation:** a cluster is a type of emotional reaction, not a type of image. The same image
  can fall into different clusters for different participants, so an image is described by its
  distribution over clusters.

## Analysis decisions

Decided:
- Cluster trial-level (raw) ratings, not per-image means.
- Data: all six LAI-GAI studies (S1–S6), cleaned with the rules of `data/LAI-GAI/exclusion rules.md`
  (participant exclusions; single-image rows only; all-empty rows dropped), plus:
  - repeated sessions on the same images are removed: if a person (`prolific_id`) rated an image they had
    already rated in an earlier session, the whole later session is removed (6 sessions: S3 P1174;
    S5 P008, P051, P333, P412; S6 P297). P333 is a copy of P322 (identical time and ratings).
    Sessions of the same person on different images are kept;
  - ratings with a missing value on any of the 12 emotions are dropped **before** centering
    (about 1% per emotion, 4.9% of rows). Missing values do not behave like an unsaved default "1":
    "1" is recorded in 53% of ratings, and missing cells occur on images and in people with typical,
    not low, ratings;
  - participants with fewer than 15 ratings left after dropping missing values are removed
    (13 participants); their mean, and so the centering, would be unreliable;
  - target emotion names are harmonized to the emotion column names (`Attachment_love`, `Nurturant_love`).
- Main analysis: **within-person centering** within (`study`, `participantID`): for each participant and
  each emotion, subtract the participant's mean of that emotion. Cluster centroids then read as
  "more/less than usual for this person".
- Correlations between emotions: Pearson, without p-values (descriptive effect sizes). The within-person
  correlation is the Pearson correlation of the centered ratings (= repeated-measures correlation,
  Bakdash & Marusich, 2017); it is shown next to the correlation of the raw ratings (total) and the
  correlation of participant means (between-person).

Proposed in discussion, to be confirmed when implemented:
- Describe clusters on the raw ratings as well as on the centered ones.
- Sensitivity analysis: centering divided by **one pooled SD per participant** (across all emotions and trials).
- Not as the main analysis: within-person z-scores per emotion. Floor effects make the per-emotion SD
  degenerate (SD = 0 for some participants; one "2" among "1"s gets the same z as one "7").
- Clustering features: the 12 discrete emotions; the 6 affective scales describe the clusters.
- Checks for k-means on nested data: clusters are not just participants, stability under bootstrap
  over **participants** (not rows), k chosen by several criteria.

## Datasets and notebooks

Study 1 will cover several datasets, one notebook per dataset, all in this folder. Later, a
**multiverse cross-dataset analysis** will compare the datasets using aggregated validation indices.
It will be built step by step, like the notebooks.

| dataset | notebook | data file |
|---|---|---|
| LAI-GAI | `LAI-GAI.ipynb` | `data/LAI-GAI/raw/S1–S6_data.csv` |

### LAI-GAI (`data/LAI-GAI/raw/S1–S6_data.csv`)

- One row per survey page; page type in `rating_cat` (0 = single image rated on the 18 scales,
  1 = two-image comparison in S1 and S3 only, 2 = mood at start, 3 = attention check).
- Analyzed: single-image ratings only (`rating_cat == 0`).
- Comparison pages (S1, S3) are a separate block **after** the single-image ratings, use different
  stimuli (`*_comp.jpg`) and different responses (`Comp_*`), and have no values on the 18 scales.
- Each study used a **different, non-overlapping image set** (S1 192, S2 144, S3 240, S4 120, S5 102,
  S6 145 images; 943 in total). Study and image set are fully confounded.
- Ratings on a 1–7 scale:
  - 12 discrete emotions: `Amusement, Awe, Anger, Attachment_love, Craving, Disgust, Excitement,
    Fear, Joy, Neutral, Nurturant_love, Sadness`;
  - 6 affective scales: `Positive, Negative, Aroused, Calm, Approach, Avoid`.
- Participants:
  - Identify a participant by (`study`, `participantID`); `participantID` restarts in each study.
  - `prolific_id` identifies a person. 408 people took part in 2–4 studies (they rated different
    images in each); this is ignored.
  - Some people have two sessions in the same study: on the same images (removed, see above) or on
    another image set of that study (kept).
- `target_emo_ind_name` is spelled inconsistently in the raw files (`Attachment love` / `Attachmentlove`,
  `Nurturant love` / `Nurturantlove`).
- Data cleaning: `data/LAI-GAI/exclusion rules.md` documents how the processed files
  (`LAI-GAI_means.csv`, `LAIGAI-human-context.csv`) were cleaned. Use it as a reference for the cleaning
  steps only; the processed files themselves are not used in this study.
