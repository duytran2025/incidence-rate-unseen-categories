# 2. Step-by-step guide

The chart shows every step as a card (objective, question, input, process, output). Arrows between neighbouring cards are the main hand-over. Several steps also pass material to steps further on; those are listed in the connection table below the chart.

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

## Connections between steps
| From to | What is handed over | File(s) |
|---|---|---|
| 1 to 2 | clean tables | train_clean.csv |
| 2 to 3 | row weights | train_noise_weights.csv |
| 2 to 4 | noise floor (the best possible error) | noise_budget.csv |
| 2 to 6 | replicate variance tau^2 and typical n (two of the three variance terms) | replicate_noise_summary.csv, sampling_noise_summary.csv |
| 3 to 4 | feature table and name-neighbour lookup (used to build folds and clusters) | features_train.csv, neighbour_lookup.csv |
| 3 to 5 | features for model training | features_train.csv |
| 3 to 7 | features of the 110 prediction rows | features_pred.csv |
| 4 to 5 | fold assignments (every model is scored on the same folds) | fold_assignments.csv |
| 4 to 6 | fold assignments (conformal calibration uses the same folds) | fold_assignments.csv |
| 4 to 7 | family clusters for prediction rows | neighbour_lookup.csv |
| 5 to 6 | out-of-fold predictions and model disagreement | cv_predictions_models.csv |
| 5 to 7 | chosen model and tuning recipe | model_selection.csv |
| 6 to 7 | interval function (the exact recipe turning a prediction into an interval) | interval_function.py |
| 7 to 8 | predictions, checks, review flags | predictions.csv, validation_checks.csv, sanity_review.csv |

Read the table as a dependency rule: a step may only use outputs of earlier steps. In particular, Step 5 and Step 6 never see the prediction rows' outcomes (there are none), and Step 7 reuses Step 5's tuning recipe and Step 6's interval function unchanged.

## The ten steps
### Step 1: Data audit & cleaning
* **Objective:** A trustworthy modelling table: correct target, parsed options, known quirks.
* **Question it answers:** Is the data right, and what is odd in it?
* **Input:** incidence_dataset.csv (833 rows), prediction_set.csv (110 rows)
* **Process:** Recompute incidence = weight_3 / base_weight_3; parse qualifier options; flag duplicates, wording differences and typos; confirm no category overlap; define the logit target.
* **Output:** train_clean.csv, pred_clean.csv, data_quality_log.csv, wording_diff_audit.csv

### Step 2: Noise characterisation
* **Objective:** Measure how much of the variation is unpredictable noise.
* **Question it answers:** What is the best accuracy anyone could achieve?
* **Input:** train_clean.csv
* **Process:** Binomial sampling SD by sample size; replicate variance tau^2 from same-wording groups (random effects); noise budget; row weights.
* **Output:** noise_budget.csv (noise floor), replicate_noise_summary.csv (tau^2), train_noise_weights.csv

### Step 3: Feature engineering
* **Objective:** Turn wording and category meaning into model inputs, with no leakage.
* **Question it answers:** What do we know about an unseen category from its text alone?
* **Input:** train_clean, pred_clean, noise weights, LLM prior answers
* **Process:** Wording features (recall window, multi-option, gender, price); geography; text-embedding columns; name-neighbour similarity; LLM prior. No feature uses the outcome.
* **Output:** features_train.csv, features_pred.csv, feature_dictionary.csv, neighbour_lookup.csv

### Step 4: Validation design
* **Objective:** An honest estimate of out-of-sample error, and an argument that it is honest.
* **Question it answers:** How do we test the model the way it will be used, and what error should we expect?
* **Input:** features_train.csv, neighbour_lookup.csv
* **Process:** Folds that hold out whole categories (5x5); family-cluster stress test; geography hold-out; leaky random split as a demonstration; leakage asserts; expected error written down first; baselines.
* **Output:** fold_assignments.csv, leakage_check.csv, pre_registration.csv, cv_scorecard.csv

### Step 5: Model development & selection
* **Objective:** The most accurate point estimate for unseen categories, with interpretable structure.
* **Question it answers:** Which model and which features predict unseen categories best?
* **Input:** features_train.csv, fold_assignments.csv
* **Process:** Ladder of 11 models (means, ridge, elastic net, forest, boosting, kNN, hierarchical, stack); nested tuning; neighbour target encoding inside folds; paired bootstrap; calibration; ablation.
* **Output:** model_scorecard.csv, model_selection.csv, cv_predictions_models.csv, ablation_table.csv

### Step 6: Uncertainty & interval calibration
* **Objective:** 80% intervals that contain the truth about 80% of the time, explained by source.
* **Question it answers:** How wrong could a prediction be, and from which sources of uncertainty?
* **Input:** Out-of-fold predictions (5), folds (4), tau^2 and typical n (2)
* **Process:** Out-of-fold residuals on the logit scale; model-uncertainty term; split conformal; cross-conformal test of three methods; coverage by subgroup; decomposition and what-if scenarios.
* **Output:** interval_function.py, method_comparison.csv, coverage tables, uncertainty_decomposition.csv, charts

### Step 7: Final fit, prediction & file checks
* **Objective:** A correctly formatted, sane predictions.csv.
* **Question it answers:** What are the 110 predictions, and is the file valid?
* **Input:** Features (3), clusters (4), chosen model (5), interval function (6), original prediction_set.csv
* **Process:** Refit with the same nested tuning on all 833 rows; predict 110 rows; apply intervals; enforce lower < point < upper in [0,1]; assert checks; manual-review flags; geography consistency.
* **Output:** predictions.csv, validation_checks.csv, sanity_review.csv, geography_consistency.csv

### Step 8: Method write-up
* **Objective:** Make the reasoning auditable and show judgement.
* **Question it answers:** Why should anyone trust these predictions and intervals?
* **Input:** All outputs of Steps 2 to 7
* **Process:** Narrative backed by tables and figures: expected error, validation logic, model comparison, interval meaning, limitations.
* **Output:** METHOD.md and the three reports

### Step 9: Application: Air Conditioners, AU to US (planned)
* **Objective:** Estimate US incidence for Air Conditioners from the Australian 34.6%.
* **Question it answers:** What would the US incidence be, and how far can we trust it?
* **Input:** Categories present in both AU and US, features, Step 5 model
* **Process:** Anchor on the Australian value, apply the AU to US shift learned from paired categories, compare with the model-only estimate, widen the interval.
* **Output:** Estimate, 80% interval and a trust statement

### Step 10: Reproducible repo & submission (planned)
* **Objective:** Anyone can rerun the work and reach the same numbers.
* **Question it answers:** Can the result be reproduced?
* **Input:** All scripts and outputs
* **Process:** Repo from the template, pinned dependencies, fixed seeds, cached LLM outputs, access for reviewers.
* **Output:** Submitted repository

