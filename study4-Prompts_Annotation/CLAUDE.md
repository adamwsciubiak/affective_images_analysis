# CLAUDE.md: Study 4, LLM ratings of image prompts vs human ratings of images

Study-specific guidelines. The global rules (working with the user, notebook workflow, language, notes for
the report, shared code) are in the root `CLAUDE.md` and apply here too, **especially: add nothing to the code
that the user did not explicitly ask for (suggest and ask instead), keep the reasoning in markdown cells above
and below each code cell, and back every result in the notes with a code cell**.

**Status:** started 2026-12-18. A **course project (RiL), excluded from the thesis**. Keep the scope small: when a
step could be skipped or postponed, say so. Deadline: report on 14–15.01.2027.

## Goal

- Can an LLM's ratings of **image-generation prompts** predict human ratings of the **generated images** well enough to
  be used when planning affective stimuli (screening and refining prompts before generation and human validation), and
  for which uses? Theoretical side: how much of an image's affect is determined by its content (the prompt) vs its
  visual realization (the generator).
- Research questions by use (description file): RQ1 ranking, RQ2 categories, RQ3 norms, RQ4 failures. **No human
  split-half ceiling** (user, 2026-12-19: small course project; a limitation in the description).
- Description of the study: `Do texts arouse LLMs as images arouse humans? - RiL project - Adam Wściubiak.md`
  (renamed 2026-12-19 to match its title).

## Data

| file | contents |
|---|---|
| `data/LAI-GAI/LAI-GAI_means.csv` | 943 images (S1–S6): human per-image means and SDs of 18 scales, `n`, `target_emotion`, `is_ai`, `used_in_study`, `culture`, **`prompt_gpt`** (generation prompt). |
| `data/LAI-GAI/emotions description.md` | Definitions of the 18 scales shown to the participants. Copied by the user from the supplementary materials of Behnke et al. (2026) (confirmed 2026-12-19); the LLM instructions use these definitions. |

- **Prompts:** all **847 AI images** have a prompt, the 96 originals none (cell *How many images have a prompt?*).
- **Excluded** (cell *Excluding prompts with added notes or broken encoding*): 46 images whose prompt has a note or
  edit instruction added after generation (31) or broken encoding (17; 2 both) → 801 images.
- **One row per prompt** (cell *Human means for each prompt*): images with an identical prompt (after strip) are
  combined; human means of the 6 scales averaged with `n` as weights (`human`, index `P001`…).
- **Excluded** (cell *Excluding prompts whose images have different target emotions*): 3 prompts, 9 images (S6
  versions relabeled) → 792 images → **674 prompts**; `human` has one `target_emotion` per prompt.

## Analysis decisions

- **Six unipolar scales, not combined** (user, 2026-12-19): positive, negative, aroused, calm, approach, avoid; no
  valence / arousal / motivation indices. Reasons: the participants rated six scales, not three; from earlier analyses
  the user knows that the two poles of arousal correlate weakly.
- **No VLM extension** (user, 2026-12-19): no image-based model ratings, no VLM descriptions, no embeddings.
  Consequence: a disagreement cannot be attributed to modality vs generator vs interpretation (a limitation).
- **Model and runs (user, 2026-12-19):** gpt-6-luna, temperature **0.5**, **reasoning off** (`reasoning={"effort": "none"}`;
  without it the API rejects `temperature`; the user does not want reasoning; also in the Batch request body), each scale in a **separate request** (as
  Nowicki et al.), **no `n` parameter** (the Responses API has none; checked in the openai SDK 3.74.1), so every run is
  its own request. **Annotation: 10 runs per prompt × scale** through the **Batch API** (674 prompts → 40,440 requests;
  about 260 input tokens each → about $0.5 of input at $0.05 / 1M; output cost depends on whether the model "thinks":
  calibration: 5 output tokens, no reasoning). Final rating = mean of the runs. **10 runs are final** (user,
  2026-12-19): the plan to add 40 runs if money was left was dropped, because the calibration answers differ only in
  the decimal (v2 median SD 0.08), so 50 runs would change the means by hundredths of a point (note *Number of runs
  per scale* in the notebook). Definitions of the scales from the supplementary materials of Behnke et al. (2026); question
  about "an average person"; **our own wording of the question and of the ends of the scale** (user: not worth the time
  to look up the wording the raters saw; a noted limitation).
- **Optimization of the instructions** (system + user prompt) on **5 calibration images** (see step 3): up to 5
  versions, 10 requests per prompt × scale; criterion fixed in advance (minimax of the category MAE); the calibration
  images are excluded from the evaluation. Every request is a separate HTTP call (no memory); the instructions contain
  no human ratings. The user rejected describing the results as "not zero-shot".
- **Agreement measures (agreed 2026-12-19):** Spearman (ranking, RQ1), category agreement (RQ2: the calibration rules
  positive / negative / neutral / other, applied to both; Cohen's kappa; user 2026-12-22), **CCC + MAE + mean bias** (norms, RQ3). **Comparing the scales:** on MAE (not on CCC, which
  depends on the spread of the prompts on a scale); the SD of the human means is reported next to every CCC.

## Plan of the study

Steps, in order (one at a time, step by step with the user). Remind the user of the next step.
1. **Loading and checks of the prompts.** Done: all exclusions under one heading `## Exclusions` (steps 1–3 + total:
   151 of 943 excluded → 792 images), one row per prompt (→ 674).
2. **Correlations between all analyzed dimensions** (the six scales; humans, later also the LLM). Humans done
   (cell *Correlations between the six scales*, Spearman, 674 prompts): Aroused–Calm 0.10, Positive–Negative −0.92,
   Approach–Avoid −0.89, Calm goes with the positive scales; other reasons not to combine the scales are in the markdown
   above the cell; shown as a heatmap (`plot_correlation_heatmaps`; GPT can be added as a second panel after the
   annotation). SD of the human means per scale added (Aroused 0.43: see *Reminders*).
3. **Optimization of the instructions** (user, 2026-12-19; section *Step 3* of the notebook). Four calibration
   prompts drawn with seed 2026 (positive: Positive ≥ 5 & Negative ≤ 3; negative: the reverse; neutral: both ≤ 3;
   plus, deterministically, the prompt with the **highest Aroused**, because no prompt reaches 5, max 4.04; user
   2026-12-19, after a random draw from Aroused ≥ 3 gave a weak contrast) and the prompt with the **highest Calm**:
   P138, P545, P589, P409, P610 (`CALIBRATION_IDS`). **The user closed the calibration set: add nothing more.** Each version: 10
   separate requests per prompt × scale = 300, **standard Responses API** (not Batch: each version depends on the
   previous one), saved to `calibration/answers_<v>.csv`, `summary_<v>.csv`, `instructions_<v>.json`;
   `run_calibration` does not call the API again if `answers_<v>.csv` exists. **5 versions**; the user sends the CSVs
   in the chat and Claude writes the next version as a **new cell** (`INSTRUCTIONS["v3"] = …; summary_v3 =
   run_calibration("v3", INSTRUCTIONS["v3"], **CALIBRATION_SETTINGS)`, then a spread cell) above the cell *Choosing the best version*, which picks `BEST_VERSION` = lowest
   **worst-category MAE** (minimax; user 2026-12-19; the mean MAE across 30 values is only shown). API key in
   `study4-Prompts_Annotation/.env` (`OPEN_AI_API_KEY`, gitignored). Temperature can be set per version
   (`"temperature"` in `INSTRUCTIONS`; default 0.5); **the annotation uses the temperature of `BEST_VERSION`**. Status:
   v1 run (worst category neutral 1.19; answers almost deterministic: 22 of 30 identical). v2 = group mean with one
   decimal, **temperature 0.5** (user chose to keep the run accidentally sent at 0.5; 1.0 dropped): worst category
   aroused 1.10, all 0.78 → current best. **Study-4-only functions** (`ask`, `parse_rating`,
   `run_calibration`, `answer_spread`) are in `study4-Prompts_Annotation/functions_study4.py` (not `functions.py`:
   the name would clash with the root module); the notebook passes its settings as `CALIBRATION_SETTINGS`. Spread
   cells per version (`answer_spread`): v2 answers differ only in the decimal (median range 0.20), so the errors are
   systematic → next versions change the instructions, not the temperature. v3 (user: both fixes at once:
   photo on a screen / low felt arousal; an ordinary image evokes little of any feeling, incl. calm): worst calm 1.13,
   all 0.76; arousal fixed but all strong feelings damped (Approach of P610 2.70 vs 6.07) → v2 still best. v4 (as v3, weakening limited to arousal): worst neutral
   0.73, all 0.54 → **best so far**. v5 (user; general reading of neutral and calm images):
   worst neutral 0.62, all 0.48 → **`BEST_VERSION = v5`. Calibration finished (2026-12-19).** Next: step 4. Never delete
   `calibration/answers_<v>.csv` (it would resend the requests). After any change of the API cell, tell the user to
   **restart the kernel and run all**.
4. **Annotation of all prompts** (gpt-6-luna, `BEST_VERSION`, **10 runs** per prompt × scale, Batch API; store
   the run number and the model snapshot `response.model`). Code written 2026-12-20 (section *Step 4*):
   `batch_requests`, `submit_batch`, `collect_batch` in `functions_study4.py` (the request body is built by
   `request_body`, shared with the calibration). **Pilot batch first** (user, 2026-12-20): 2 calibration prompts
   (P138, P545) + **2 new prompts drawn at random** (seed 2026), one from the negative and one from the neutral group
   (user 2026-12-20, after a draw from all prompts gave two similar positive ones), **without versions of the
   calibration images** (cell *Versions of the calibration images*: file name without the culture / sex / age ending;
   10 prompts: P135–P137, P139, P140 of P138; P541–P544, P546 of P545; user 2026-12-20, after the draw gave P546);
   `PILOT_NEW_IDS`: **P626** (negative, assault of an elderly man) and **P132** (neutral, file cabinet), 240 requests; validated like the calibration (`compare_with_humans`, also used by `run_calibration`;
   `answer_spread`). The new prompts **stay in the evaluation**, so **the instructions must not change after the
   pilot** (otherwise they would have to be excluded too). Then the
   full batch (40,440), sent only after `SEND_FULL_BATCH = True` is set by hand. Files in `annotation/`:
   `batch_<name>.json` (sent batch; never delete: it would send again), `answers_<name>.csv` (every answer),
   `gpt_summary.csv`, `gpt_means.csv`. Pilot done (2026-12-20; result cells not written yet). **Full batch at once was
   rejected** (17:12, `token_limit_exceeded`; ~19.4M input tokens) → batch in parts of 70 (`full_01` answered in 14 min;
   `full_02` cancelled, nothing processed) → **standard API for the rest** (user 2026-12-20, for speed; about $2 in
   total instead of $1): `run_standard` (16 at a time, saved every 1,000 to `answers_full_standard_<n>.csv`, resumes,
   failed requests resent at the next run), combined into `annotation/answers_full.csv` with column `api`
   (70 prompts batch, 604 standard). **Done 2026-12-22:** all 40,440 answers valid; result cells written; checks
   added (user): Batch vs standard on the pilot prompts (difference 0.07, negligible) and spread / granularity of
   all answers (median SD 0.11, 55 values, all one-decimal).
5. **Agreement** per scale and per use (RQ1–RQ3). **Code and result cells written 2026-12-22** (section *Step 5*):
   evaluation set **659 prompts** (calibration prompts and their 10 versions excluded; user 2026-12-22); baselines
   (leave-one-out mean and target-emotion mean); `agreement_table` (Spearman, Pearson, CCC + bias correction, MAE,
   bias, SDs); scatter plots; RQ2 with the calibration rules (positive / negative / neutral / other; kappa 0.69);
   GPT vs human correlation heatmaps; MAE / bias by emotion group and target emotion. Key result: GPT does not beat
   the target-emotion baseline on any scale and is worse than a constant on Aroused; but within the target
   emotions it still orders the prompts moderately (pooled Spearman 0.36–0.49, Aroused 0.23; cell *Does GPT add
   information beyond the target emotion?*), so the MAE gap comes mainly from its biased, stretched scale. MAE bar
   chart for the slides added. Study design diagram for the presentation: `study_design.drawio` (2026-12-22).
6. **Failures** (RQ4): code written 2026-12-22 (5 largest errors per scale + image grid, `show_images`); Claude's
   first look at the images is in the result cell, **the user still has to check it**.
7. **Presentation and report.** First version of the deck: `presentation_study4.pptx` (14 slides, English,
   speaker notes; 2026-12-22), described slide by slide in the notebook cell *Presentation (slide by slide)* under
   the notes heading. Open checks: the images of slide 11 (RQ4) and Craving as positive (slide 12).

## Reminders for Claude

- **Open (2026-12-22): the user must confirm that Craving counts as a positive emotion** (cell *Agreement by
  emotion group and by target emotion*; Claude's decision).
- Step 5 evaluation set decided (user, 2026-12-22): the 5 calibration prompts and their 10 versions are excluded
  → 659 prompts (`EVAL_IDS`).
- **Secrets:** `.env` and `Robots_in_language2.ipynb` (the user's course notebook, holds an API key in plain text)
  are in the root `.gitignore`. Never print or copy the key.
- **When the annotation is programmed: save every single GPT answer to a CSV** (one row per prompt × run, with the
  image, the run number and the raw answer of each scale, plus the instruction version and the model settings), not
  only the means, so that the user can check the **granularity** of the answers later (study 3 found that VLMs often
  give the same whole number in all 50 samples).
- **Before the presentation is prepared** (when the analysis is finished), remind the user, without being asked:
  1. **The "problem of image families"** (user's working name): versions of the same image (cultures, ages, sexes,
     identical files) are treated as independent images and can share one prompt. If time allows, the user wants to
     deal with it. See also `MOST_IMPORTANT_DECISIONS.md`, point 1, and the families rules of the root `CLAUDE.md`.
  2. **Optional check:** does the agreement between GPT (prompt) and humans (image) differ by the group of emotion the
     image evokes (positive, negative, neutral) and by each target emotion?
  3. **In the presentation, say** that another reason not to combine the subscales into three indices is that the
     participants rated all six scales, not three (besides the correlations between the scales from step 2).
  4. **Failures (RQ4), to do before the presentation:** take the prompts with the largest difference between the GPT
     and the human ratings (per scale) and look at them together with their images (the user looks; no image model),
     to describe what they have in common.
  5. **In the presentation, show as a limitation** that the origin of a prompt (a description of an image from an
     existing library vs the researchers' own idea; Behnke et al., 2026) cannot be determined from the data (no such
     variable; file names only suggest it), so its effect on the agreement cannot be tested.
- **⚠️ Aroused and CCC: remind the user whenever the agreement is interpreted (step 5) and when the presentation is
  prepared.** The human means hardly differ on Aroused (SD 0.43 vs 1.35–1.86 on the other scales; cell *Spread of the
  human means on each scale*), so its CCC (and Spearman) will be low even if GPT is close in scale points. What to do:
  judge Aroused mainly by **MAE and the mean bias**; report its CCC with the SD next to it and this caution; compare the
  scales with each other on MAE, not CCC; do not conclude "GPT rates arousal worse" from CCC alone. Also say that the
  small spread means that the human ratings themselves hardly distinguish the prompts on arousal.
- The user sends literature for each step; remind them if a step starts without it. Suggested so far (from memory, to
  be checked): Lin (1989, CCC); Plisiecki & Sobieszek (2024); Nowicki et al. (2026, arXiv:2602.00123); Koo & Li (2016,
  ICC); Bland & Altman (1986).
- Results of this study must not leak into the thesis analysis (studies 1–2).
