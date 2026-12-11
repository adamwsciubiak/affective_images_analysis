# CLAUDE.md: global guidelines

Master's thesis project: the structure of emotion ratings of affective images.
This file holds the rules that apply to **every study**. Each study folder has its own
`CLAUDE.md` with study-specific guidelines (goal, files, decisions). Read both before working on a study.

## Repository layout

| path | contents |
|---|---|
| `studyN-<short_name>/` | One folder per study. Holds the study's `CLAUDE.md` and its notebooks (one notebook per dataset). |
| `data/` | Input data, one folder per dataset (e.g. `data/LAI-GAI/`). Never modify or overwrite these files. |
| `data/LAI-GAI/exclusion rules.md` | How the processed LAI-GAI files were derived from `data/LAI-GAI/raw/S1–S6_data.csv` (participant exclusions, row-level rules). |
| `functions.py` | Shared analysis functions for all studies and datasets (see *Shared code* below). |
| `style.py` | Shared plot style: order and colors of the emotions (colors taken from the earlier analysis). |
| `README.md`, `variants.py` | The earlier analysis (clustering of per-image mean ratings). They do not describe the current studies. |
| `archive/` | Old notebooks and code, for reference only. |

Studies so far (each has its own `CLAUDE.md`):
- `study1-structure_underlying_emotion_ratings/`: clustering of single reactions (participant × image).
  **On hold** since 2026-12-10 (the supervisor asked to focus on study 2 first).
- `study2-structure_underlying_images_means/`: clustering of per-image mean ratings. **Current focus.**

## Working with the user

- **Critically evaluate every decision and request of the user, without exception,** before implementing
  it: against best practices, the order of analysis steps, and what it means for the interpretation of the
  results. If something is questionable, say so and propose a better alternative.
- **State the consequences explicitly**, in plain words (e.g. "Consequence: …"), for every decision:
  how many participants, rows or images it removes, which results or interpretations it changes, what it
  rules out later. Do not leave them implicit.
- **Scope.** The project is large. When the user is doing something that could be skipped or postponed
  ("if time allows"), say so directly.
- **Next steps.** Each study's `CLAUDE.md` holds its plan. Remind the user of the next step of the plan,
  and say so explicitly if a planned step is about to be skipped.
- **Literature.** The user sends literature for each step of a study. If a step starts without it, remind
  the user. Also suggest helpful literature yourself (key methods papers, reviews, critiques), and say that
  references given from memory must be checked (DOI, pages) before they go into the thesis.

## Project-wide analysis decisions

- **The number of clusters k is what we are looking for.** Methods that need k are run for every
  k = 2 … ⌊1.5 × number of emotions in the dataset⌋ (LAI-GAI, 12 emotions: k = 2 … 18), and the optimal k is
  chosen per method from the validation scores (for each combination of clustering method and validation
  index). Consequences to keep in mind:
  - k = 1 is not in the search, so "no cluster structure" is **not** tested by the clustering itself: the
    pre-testing step (clusterability analysis, null models) is a required gate, not an option;
  - the upper bound above the number of emotions leaves room for blends and subtypes; it is still a
    decision: an optimum at the bound (k = 18 for LAI-GAI) means the true optimum may lie above it and must be
    flagged, not reported as found;
  - density-based methods (HDBSCAN, DBSCAN, OPTICS) do not take k: their k is an output of their own
    parameters, so they need their own selection rule.
- **Parameters and methods:** search the widest rational parameter space and as many rational methods as
  time allows.

## How we work on notebooks

1. **Step by step, together.** Build notebooks incrementally, one step per request.
2. **Add only what the user asks for.** Do not add extra cells, analyses, plots or checks on your own.
3. **Suggestions go in the chat, not in the notebook.** After each step, suggest in the chat what could
   be useful for the analysis, what to watch out for, and what a sensible next step would be.
   When suggesting next steps, also look at the old analysis notebook
   `archive/old/Massive analyis (images clustering rather than emotions)/02_analysis.ipynb`. It has useful
   elements but also much that is unnecessary: judge each element critically (does it fit the current
   study and its data?) and propose it to the user to **approve or reject**. Implement it only after approval.
4. **One code cell = one analysis step.**
5. **Every code cell has a short markdown cell directly above it** that says what the code cell does.
6. **Language:** all code, comments and notebook text (markdown) are in **English**.
   Chat replies are in the language the user writes in (Polish).
7. **Notes for the report.** Every notebook ends with one markdown cell `## Notes for the report`, and it
   always stays the **last cell** (new steps go above it). When a justification, an important finding or a
   limitation comes up (with its numbers and sources), add it there: the user will use it to write the report.
   **Every important decision gets a note there**: what was decided, why, and why the alternatives were
   rejected (with their consequences). Explanations of concepts the report will need (e.g. what a term
   means in this data) go there too.

## Shared code (`functions.py`)

1. **Build a new `functions.py` from scratch** in the repository root, function by function, as the
   analysis needs them. It is shared by all studies and datasets, so functions must be **flexible**:
   take column names, grouping variables and parameters as arguments instead of hard-coding one dataset.
2. **The old file is a reference only:** `archive/old/Massive analyis (images clustering rather than emotions)/functions.py`.
   You may take ideas and specific values from it. Do not import from it: its functions are often
   overbuilt and needlessly complicated.
3. **Re-implementing an old function:** keep it as simple as possible, and **before writing it, ask the
   user specifically which elements of the old function to keep and which to drop**.
