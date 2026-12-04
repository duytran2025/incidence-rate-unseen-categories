# 1. Process overview

## What we are doing, in one paragraph
We must predict, for 110 category-geography combinations the model has never seen, the share of survey respondents who qualify (the incidence rate), using only the wording of the qualifying question and options, and give an 80% interval for each prediction. We have 833 training rows covering 524 categories. No category in the prediction set appears in the training data, so the central difficulty is **generalising to new categories**, not fitting the training rows.

## The process
```
Step  1  Data audit & cleaning
   |
Step  2  Noise characterisation
   |
Step  3  Feature engineering
   |
Step  4  Validation design
   |
Step  5  Model development & selection
   |
Step  6  Uncertainty & interval calibration
   |
Step  7  Final fit, prediction & file checks
   |
Step  8  Method write-up
   |
Step  9  Application: Air Conditioners, AU to US (planned)
   |
Step 10  Reproducible repo & submission (planned)
```

## The ten steps in plain words
1. **Audit and clean.** Check the data is internally consistent (incidence recomputed from weights), parse the options, log every oddity. Nothing is dropped silently.
2. **Measure noise.** Two sources of noise cannot be predicted by anyone: sampling noise (finite respondents) and replicate noise (the same wording surveyed again gives a different answer; tau = 0.169 on the logit scale, about 4.2 points at 50%). This sets a floor of about 0.030 MAE.
3. **Build features.** Wording signals, geography, text embeddings, name-neighbour similarity and an LLM prior. No feature may see the outcome of the row it describes.
4. **Design the validation.** Hold out whole categories, because that is how the prediction set differs from training. Write the expected error down before any model is scored.
5. **Select the model.** Compare a ladder of eleven models from "predict the mean" to a stacked ensemble on identical folds. Chosen: **enet_all_nbr** (MAE 0.0723); simplest model within one standard error: ridge_all (MAE 0.0744).
6. **Calibrate the intervals.** Build intervals from out-of-fold errors, scaled by how uncertain each row is, and check coverage overall and by subgroup. Result: coverage 79.7% against a 80% target.
7. **Fit and predict.** Refit on all rows with the same procedure, apply the interval recipe, run 23 file checks (22 pass) and flag 45 rows for manual review.
8. **Write up** (this document set).
9. **Planned:** Air Conditioners, Australia to US (anchor on 34.6%, adjust for the market shift, widen the interval).
10. **Planned:** reproducible repository.

## The three ideas that run through everything
* **Honest validation.** The score that matters is error on categories the model has not seen. A random row split would reuse categories and flatter the result (Step 4: random 0.070 vs grouped 0.075 for the same model).
* **Noise is separated from signal.** Part of the error cannot be removed, so we know how close to the ceiling we are.
* **Uncertainty is decomposed.** The interval is built from three named sources, each of which behaves differently as data grows.
