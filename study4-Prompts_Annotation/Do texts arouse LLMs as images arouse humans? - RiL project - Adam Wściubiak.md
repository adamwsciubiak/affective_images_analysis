# Do texts arouse LLMs as images arouse humans?

### Predicting human affective ratings of AI-generated images from their generation prompts with an LLM

**Background and research problem**

Affective image libraries are the standard tool for inducing emotions in the lab, but building them is slow and expensive. Generative AI has made producing candidate images cheap (Behnke et al., 2026), yet every image must still be validated by human raters (in LAI-GAI: 2,470 participants, about 70 ratings per image). Human validation is now the bottleneck of the pipeline.

In an AI-based pipeline, the **text prompt exists before the image**. If the affective properties of an image could be estimated from its prompt alone, researchers could screen and refine prompts *before* generating and validating images: target a given level of positive or negative affect, arousal or motivation, build balanced or matched stimulus sets, and generate new (e.g. cultural) versions with predictable affective properties. Vision-language models predict human ratings of images reasonably well (Nowicki et al., 2026; Alrasheed et al., 2025), and language models can estimate affective norms of words (e.g. Plisiecki & Sobieszek, 2024). Whether the **prompt** already carries the affective meaning of the generated image has not been tested.


**Main research question**

*Can an LLM's ratings of image-generation prompts predict how people will react to the generated images well enough to be used when planning affective stimuli, and for which uses?*

**Affective scales**

The study uses the **six unipolar scales** on which the human participants rated every image (1–7), with the LAI-GAI definitions:

* Positive and Negative (the two sides of valence)
* Aroused and Calm (the two sides of arousal)
* Motivated to approach and Motivated to avoid (the two sides of motivation)


**Research questions**

| how researchers would use prompt ratings | what the prompt ratings must reproduce | research question |
|---|---|---|
| screen prompts and select the strongest candidates | the order of the images on each scale | **RQ1. Ranking:** Do prompt ratings order the images on each scale as human ratings do? |
| plan sets of e.g. positive vs negative or calm vs arousing images | the category of each image | **RQ2. Categories:** Do prompt ratings place the images in the same category (e.g. low / high) as human ratings? |
| report expected norms | the values themselves | **RQ3. Norms:** Do prompt ratings match the human values (level and spread)? |
| quality control of generation | where the prediction fails | **RQ4. Failures:** Which images depart most from their prompt's prediction, and what do they have in common? |

**Aims of the project**

1. Develop and test the instructions (system and user prompt) for the LLM, so that its output format and rating procedure match the human rating task.
2. Obtain LLM ratings of the original LAI-GAI generation prompts on the six affective scales.
3. Evaluate the prompt-based ratings against the human ratings of the images, for each scale and each intended use (ranking, categories, norms).
4. Identify the images whose human ratings depart most from the prompt-based prediction, and describe what they have in common.
5. Formulate practical recommendations: for which scales and uses prompt ratings could pre-screen stimuli before generation, and where human validation remains necessary.

**Data, materials, methods and tools to be used**

Dataset
The project uses the Library of AI-Generated Affective Images (LAI-GAI; Behnke et al., 2026): the original generation prompts and the human per-image mean ratings of the **847 AI-generated images** of studies S1–S6. The 96 original images from existing libraries are not used: they have no generation prompt.

Preparation of the prompts:
* **Excluded:** images whose prompt has a note or an edit instruction added after the generation (e.g. "+ Replace their clothing to more suitable for their age"), or broken character encoding. Such a prompt is not the text that generated the image, and the LLM would rate the notes too (46 images excluded, 801 kept).
* **Excluded:** prompts whose images were assigned different target emotions (a version relabeled in a later study), because every prompt needs one target emotion (3 prompts, 9 images; 792 images kept).
* **One observation per prompt:** images generated from an identical prompt (versions of the same image) receive the same LLM rating, so their human ratings are averaged, weighted by the number of raters of each image (792 images → 674 prompts).

Methods

1. **Optimization of the instructions:** before all prompts are sent for annotation, the system prompt and the user prompt given to the LLM are tested and optimized on the prompts of **5 images with different affective profiles**, three drawn at random from groups defined on the human ratings (positive, negative, neutral), the most arousing and the calmest one, so that the output matches their human ratings as closely as possible: up to 5 versions of the system and user prompt, each sent 10 times per image and scale. The criterion for choosing the best version is fixed before the testing starts: the MAE across the six scales is computed for each of the five images, and the version whose worst image is best is chosen (so that the instructions work for all kinds of images, not only on average). The images used for the optimization are excluded from the evaluation, because their human ratings were used to tune the instructions. Only the wording of the instructions is optimized: every request is sent separately over HTTP, so the model keeps no memory of earlier requests, and the instructions contain no human ratings.
2. **Prompt annotation:** **gpt-6-luna** rates each image-generation prompt on the six scales (1–7). As in Nowicki et al. (2026), **each scale is asked in a separate request**, with the definition of that scale, asking how much the content would elicit it in an average person. The definitions of the scales are taken from the supplementary materials of the original study (Behnke et al., 2026), i.e. the definitions shown to the human raters; the wording of the question and of the ends of the scale is our own. Each scale of each prompt is rated **10 times at temperature 0.5** (temperature as in Nowicki et al., 2026), each time in a separate request, i.e. 6 × 10 = 60 answers per prompt. Fewer runs than the 50 of Nowicki et al. (2026) are enough here: in the optimization the repeated answers differed only in the decimal, so more runs would change the mean by hundredths of a point. The final rating of a prompt on a scale is the **mean of its runs**. All single answers are stored, so that the spread (granularity) of the model's answers can be checked.
3. **Statistical analysis**, for each scale:
   * the correlations between the six scales, for the humans and for the LLM;
   * agreement between the LLM and the human ratings (see *Measures of agreement*).
4. **Analysis of the failures:** the prompts with the largest disagreement between the LLM and the human ratings are inspected together with their images.

Measures of agreement

| measure | what it shows | used for |
|---|---|---|
| **Spearman correlation** | whether the LLM orders the prompts on a scale as the humans do, regardless of the values | RQ1 (ranking) |
| **agreement of categories** | whether the LLM puts a prompt in the same category (e.g. low / high) as the humans | RQ2 (categories) |
| **Lin's concordance correlation coefficient (CCC)** | how close the LLM values are to the human values: 1 only if they lie on the identity line (same order, same level, same spread). It is the product of the Pearson correlation (*precision*: the order) and a bias-correction factor (*accuracy*: the shift and the stretch of the scale), so it shows whether a disagreement comes from the order or from the scale (Lin, 1989) | RQ3 (norms) |
| **mean absolute error (MAE)** | the average distance between the LLM and the human value in scale points (e.g. "0.9 points on the 1–7 scale"); easy to interpret and comparable with Nowicki et al. (2026) | RQ3 (norms) |
| **mean bias** (LLM − humans) | the direction of the error: whether the LLM over- or underestimates a scale; MAE alone does not show it | RQ3 (norms) |

Comparing the scales: CCC, like every correlation, depends on how much the prompts differ on a scale. The same error of 0.5 points gives a low CCC on a scale where the human means lie between 2 and 3, and a high CCC on a scale where they lie between 1 and 7. A low CCC can therefore mean "the prompts hardly differ on this scale" rather than "the LLM rates this scale worse". Hence:
* the scales are compared with each other on **MAE**, which does not depend on how much the prompts differ;
* the **SD of the human means** is reported for every scale next to its CCC, so that a low CCC can be read in the light of a small spread.

Tools

* LLM: gpt-6-luna (OpenAI API) for the affective annotation of the prompts
* Python: data processing, automated annotation workflow, analysis and visualization of the results
* Modules: openai, pandas, scipy, seaborn

**Work plan**

17-23.12 \- preparation of the LAI-GAI dataset, optimization of the instructions, prompt annotation
23.12-7.01 \- matching the model ratings with the human ratings and calculating the results
7.01-14.01 \- interpreting the results and preparing the visualizations
14.01-15.01 \- writing the report

**Anticipated difficulties**

* Tight schedule (especially given the Christmas break and other projects).
* Modality mismatch: the LLM rates text, the humans rated images. Without image-based model ratings, a disagreement cannot be attributed to the modality, to the generator (the image does not show what the prompt describes) or to a different emotional interpretation.
* A prompt does not always describe the final image exactly: some images were edited after generation, and versions of the same image (e.g. other cultures, ages or sexes) can share one prompt. Prompts with explicit notes about such edits are excluded, but edits that were not noted cannot be detected.
* The origin of a prompt cannot be determined from the data: according to Behnke et al. (2026), some prompts describe images from existing affective libraries and others describe the researchers' own ideas, but the data hold no variable for this (file names suggest it, but this is not confirmed). Whether the agreement depends on the origin of the prompt therefore cannot be tested.
* No human ceiling: the agreement between groups of human raters (split-half reliability) is not estimated, to keep the project small. The results show how close the LLM comes to the human means, but not how close it comes to the best agreement achievable with this number of raters.
* Versions of the same image with different prompts (e.g. cultural versions) remain separate observations, so the observations are not fully independent (the *problem of image families*).
* LLM ratings may depend on the wording of the instructions, the model version and the parameter settings; the model may also answer almost deterministically (the same value in most runs).
* Optimizing the instructions on a few images may tune them to these images' affective profiles rather than to the task in general; arousal is low in the whole dataset, so the instructions cannot be tested on a strongly arousing image (the most arousing image has 4.04 on the 1–7 scale).

**References**

1\. Behnke, M., et al. (2026). Using Artificial Intelligence to Generate Affective Images: Methodology and Initial Library. Advances in Methods and Practices in Psychological Science, 9(1). https\://doi.org/10.1177/25152459251415336
2\. Alrasheed, H., Alghihab, A., Pentland, A., & Alghowinem, S. (2025). Evaluating the capacity of large language models to interpret emotions in images. PLOS ONE. https\://doi.org/10.1371/journal.pone.0324127
3\. Nowicki, et al. (2026). Visual Affect Analysis: Predicting Emotions of Image Viewers with Vision-Language Models. arXiv:2602.00123.
4\. Plisiecki, H., & Sobieszek, A. (2024). Extrapolation of affective norms using transformer-based neural networks and its application to experimental stimuli selection. Behavior Research Methods, 56, 4716–4731.
5\. Lin, L. I.-K. (1989). A concordance correlation coefficient to evaluate reproducibility. Biometrics, 45(1), 255–268.
