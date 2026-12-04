# Objective: Predicting category incidence for unseen categories

Given a category qualifier (the wording of a survey question) and a country, this repository predicts the incidence rate a real
incidence test would return, with an 80% prediction interval, and answers the Air Conditioners (Australia to
United States) question.

In particular, we must predict, for 110 category-geography combinations the model has never seen, the share of survey respondents who qualify (the incidence rate), using only the wording of the qualifying question and options, and give an 80% interval for each prediction. We have 833 training rows covering 524 categories. No category in the prediction set appears in the training data, so the central difficulty is **generalising to new categories**, not fitting the training rows.

# The overall process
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
Step  9  Application: Air Conditioners, AU to US 
   |
Step 10  Reproducible repo & submission
```

# The ten steps in plain words
1. **Audit and clean.** Check the data is internally consistent (incidence recomputed from weights), parse the options, log every oddity. Nothing is dropped silently.
2. **Measure noise.** Two sources of noise cannot be predicted by anyone: sampling noise (finite respondents) and replicate noise (the same wording surveyed again gives a different answer; tau = 0.169 on the logit scale, about 4.2 points at 50%). This sets a floor of about 0.030 MAE.
3. **Build features.** Wording signals, geography, text embeddings, name-neighbour similarity and an LLM prior. No feature may see the outcome of the row it describes.
4. **Design the validation.** Hold out whole categories, because that is how the prediction set differs from training. Write the expected error down before any model is scored.
5. **Select the model.** Compare a ladder of eleven models from "predict the mean" to a stacked ensemble on identical folds. Chosen: **enet_all_nbr** (MAE 0.0723); simplest model within one standard error: ridge_all (MAE 0.0744).
6. **Calibrate the intervals.** Build intervals from out-of-fold errors, scaled by how uncertain each row is, and check coverage overall and by subgroup. Result: coverage 79.7% against a 80% target.
7. **Fit and predict.** Refit on all rows with the same procedure, apply the interval recipe, run 23 file checks (22 pass) and flag 45 rows for manual review.
8. **Write up** Explain the method, results and limits honestly to technical and non-technical readers.
9. **Application** Air Conditioners, Australia to US (anchor on 34.6%, adjust for the market shift, widen the interval).
10. **Reproducible repo & submission:** reproducible repository.

# The three ideas that run through everything
* **Honest validation.** The score that matters is error on categories the model has not seen. A random row split would reuse categories and flatter the result.
* **Noise is separated from signal.** Part of the error cannot be removed, so we know how close to the ceiling we are.
* **Uncertainty is decomposed.** The interval is built from three named sources (i.e. Sampling noise, Replicate noise, and Model uncertainty) - each of which behaves differently as data grows.

# Explaining the work...

For each step: the objective, the assumption where one applies, the decision, why it was made, what was rejected, and one number to remember.

| Step | Objective | Assumption | Decision | Why | Rejected alternative | Number to remember |
|---|---|---|---|---|---|---|
| 1 Audit | Produce a clean, checked modelling table and log every oddity | `weight_3 / base_weight_3` is the true incidence; the only mismatch with `percentage_3` is rounding | Recompute the target as weight_3 / base_weight_3 | `percentage_3` is rounded in some rows; the ratio is exact | Using `percentage_3` as given | 833 training rows, 110 prediction rows, no category overlap |
| 2 Noise | Measure how much of the variation is unpredictable noise, to set the best achievable error and feed the intervals | Rows with identical wording in the same geography differ only by random noise (as Tracksuit's reply suggested); the repeat groups are typical of all categories | Treat repeat rows of the same wording as survey noise and estimate the replicate variance | It sets the best achievable error and feeds the intervals | Dropping duplicates or averaging them away | Noise floor about 0.030 MAE |
| 3 Features | Turn wording and category meaning into numbers for categories never seen before | Wording, geography and similarity to measured categories carry the signal; an LLM's general knowledge is a fair input if it is produced without any outcome | Wording flags, geography, text embeddings, name-neighbour similarity and an LLM prior, none using the row's own outcome | The prediction set has unseen categories, so only wording and meaning are available | Using category identity | The LLM prior is the biggest single feature |
| 4.1 Validation | Build a test that mirrors predicting unseen categories | The prediction categories are about as easy to predict as the training ones (name-match rate is lower, so real error may be a little higher) | Repeated 5x5 grouped K-fold by category, plus family-cluster and leave-one-country-out stress tests | The prediction set shares no category with training | Random row split | Random 0.071 vs grouped 0.076 for the same model: the gap is leakage |
| 4.2 Expectation | Fix the expected result before any model is scored | Wording explains part of the spread between categories, but a noise floor remains | Wrote the expected error down before scoring | Honest comparison afterwards | Adjusting the expectation after the results | Expected 0.08 to 0.10; observed 0.0728 |
| 5.1 Models | Find the most accurate point prediction for unseen categories | Differences smaller than one bootstrap standard error are not real | A ladder from the overall mean up to a stack, with nested tuning and a one-standard-error rule | Shows what each addition buys and avoids overfitting the choice | Picking the lowest score | Final `stack_ensemble` 0.0728; naive 0.170 |
| 5.2 Ablation | Show where the accuracy comes from | Dropping a feature group and retraining measures its contribution, although other groups may partly stand in | Drop each feature group and retrain | Shows where the accuracy comes from | Assuming all features matter | Removing the LLM prior costs about 0.075 MAE |
| 6 Intervals | Give each prediction an 80% range that really covers about 80% of the time | Errors on held-out categories represent errors on the prediction rows; a typical sample size applies to future surveys | Conformal intervals in logit space on out-of-fold errors, width scaled by sampling, replicate and model uncertainty; chosen on subgroup coverage | The brief tests calibration; too wide is as bad as too narrow | Constant-width or normal-theory intervals | Coverage 80.1%; variance shares: sampling 1%, replicate 14%, model 85% |
| 7 Final fit | Produce the 110 predictions and prove the file is valid | The refit on all rows behaves like the cross-validated model; the LLM prior for the prediction rows is produced the same way as for training | Refit with the same nested procedure on all rows; enforce 0 <= lower < point < upper <= 1; assert the file format | Format errors would lose the deliverable | Fitting once with hand-picked settings | 46 rows flagged for manual review |
| 8 Write-up | Explain the method, results and limits honestly to technical and non-technical readers | No new assumptions: every number is read from the saved outputs of Steps 1 to 9 | Expected error, validation logic, model comparison, what the interval means, limitations | Part of the brief | A results-only note | See METHOD.md |
| 9 Application | Estimate the US incidence for Air Conditioners | The typical Australia to US difference seen in paired categories, which depends on the Australian level, applies to Air Conditioners; no change over time | Anchor on the Australian 34.6%, add a shift learned from 75 categories seen in both countries, cross-check against a wording-only model | The category is measured in a neighbouring market, which is more informative than wording alone | Model-only prediction (57.6%) | Estimate 35.0%, interval 26.6% to 50.0% |
| 10 Reproducibility | Let anyone rerun the work and get the same numbers | The same Python and package versions, and the cached LLM answers, are used; other machines may differ in the last digits | Pinned versions, one seed, cached LLM answers, a run script, a checker | The brief requires a reproducible solution | Notebooks run by hand | `python run_pipeline.py` |

# Flow Chart - Overview of the steps

<img width="1700" height="1963" alt="flowchart_overview" src="https://github.com/user-attachments/assets/23077457-2dc6-43b3-bca3-88b564868dc8" />

# Flow Chart - Detailed

<img width="2245" height="2089" alt="flowchart_detailed" src="https://github.com/user-attachments/assets/a981c5c3-65a7-4a4b-93d0-05dfa7966e75" />
