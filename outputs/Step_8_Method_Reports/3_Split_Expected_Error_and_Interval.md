# 3. The validation split, the error we expect, and what the interval means

## 3.1 Constructing the training/validation split from incidence_dataset.csv

**Why the split matters.** The prediction set contains no category present in training. A validation split is only honest if it makes the same demand of the model: every validation row must be a category the model has not trained on.

**What leaks in a random split.** The training data holds 833 rows but only 524 categories, so the same category appears in several geographies and, within a geography, as repeat surveys. A random row split puts a sibling of each validation row in training. The model then partly looks up the answer. We measured it: the same model scores MAE 0.070 on a random split and 0.075 on the grouped split, an optimistic gap of 0.005 that is purely leakage.

**The construction.**
1. **Group key = category.** All rows of one category (all geographies, all repeat surveys) go to the same fold.
2. **Repeated 5-fold.** The categories are shuffled into 5 folds, 5 times with different seeds (seed 42), giving 25 train/validation splits. Each row is scored 5 times, so the result does not depend on one lucky shuffle.
3. **Leakage is asserted, not assumed.** In every split the number of categories present on both sides is **0** (the script stops if it is not zero).
4. **Stress tests that are harder than the primary scheme.** (a) *Family clusters*: categories joined when they share a family label or have very similar names, so near-siblings are never split; (b) *geography hold-out*: leave one country out (Canada has only 12 rows and always stays in training).
5. **Same folds for every model and for the interval calibration.** Differences between models therefore reflect the models, not the split.

**What the primary split still lets through, on purpose.** Some validation categories have a similar-named neighbour in training (64-70 such families per split). That is realistic: 35.5% of prediction rows also have a close name-neighbour in training, against 45.0% of training rows. The prediction set is therefore slightly **less** favourable than our validation, which is why we expect real error to be a little higher than the cross-validation number.

## 3.2 The error we expected before seeing results, and why

This was written to `pre_registration.csv` (with a data fingerprint) before any model was scored.

| Quantity | Expected before | Why | Observed |
|---|---|---|---|
| Naive (predict the overall mean) MAE | about 0.17 | Incidence spreads widely across categories (roughly 0 to 1), so a constant guesses badly | 0.170 |
| Final model MAE | 0.08 to 0.10 | Reasoning at the time: wording and an LLM prior should explain part, but not all, of the spread between categories; the noise floor is about 0.030, so an honest model should land well above the floor and well below the naive error | 0.0723 (SE 0.0023) |
| Noise floor MAE | about 0.03 | Sampling noise plus replicate noise at typical n (about 1633 respondents) | 0.0296 |
| 80% interval coverage | about 80% | Calibrated by construction on out-of-fold errors | 79.7% |
| Error on the prediction set | a little above cross-validation | Fewer close name-neighbours in training for prediction rows (36% vs 45% for training rows) | cannot be observed until true values exist; expect somewhat above 0.072 |

**What actually happened, honestly.** The final model came in at 0.0723, which is *better* than the pre-registered range. We did not move the range afterwards. Two reasons we do not simply celebrate it: (i) it is driven almost entirely by one feature group, the LLM prior, whose removal raises MAE by about 0.079 (ridge) and 0.070 (boosting), while no other group changes MAE by more than 0.003; (ii) the prior must be produced for the prediction rows in exactly the same way and without access to any training outcome. If that holds, the number is believable; if the prior leaks, it is not. This is the single largest assumption in the project.

## 3.3 What the 80% interval represents

> For a category-geography the model has not seen, the interval is the range within which we expect the incidence that **a new, real survey of that category and geography would return, at a typical sample size**, to fall about 80% of the time.

Three things that sentence does and does not say:
* It is a **prediction interval for one future survey result**, not a confidence interval for the long-run population rate. Because it includes the survey's own noise, it is wider than an interval for the underlying rate would be.
* It is **averaged over rows**, with width that varies by row: wider where models disagree, where the category has no close neighbour and where predicted incidence is near the middle. Coverage is checked by subgroup, not only overall (worst subgroup gap 0.038 for the chosen method against 0.089 for a constant-width interval).
* It is **conditional on the process staying the same**: one survey wave, the same question design and the same kind of unseen category. It does not cover a shift in time, a change of survey provider, or a category that is unlike anything in training.

## 3.4 Which sources of uncertainty the interval captures, and how each behaves with more data

| Source | What it is | Share of interval variance | Typical size (percentage points) | Shrinks with more data? | In the interval? |
|---|---|---|---|---|---|
| Sampling noise | A finite number of respondents in the test | 1.4% | 1.1 | **Yes**, as 1/n. More respondents per test remove it | Yes, scaled by each row's n |
| Replicate / wording noise (tau^2) | The same wording surveyed again differs (tau = 0.169 logit) | 13.8% | 3.7 | **No.** A floor; more respondents do not remove it | Yes, estimated from 55 repeat groups |
| Model (epistemic) uncertainty | How well wording predicts an unseen category | 84.8% | 8.6 | **Yes**, with more training categories and better features, not with more respondents | Yes, learned from out-of-fold errors and made larger where models disagree |
| Interval-calibration error | The finite size of the calibration set | small | n/a | Yes, with more categories | Corrected by the conformal finite-sample adjustment |
| Distribution shift (new wave, new market, a category unlike any seen) | The world changes or the prediction set differs structurally | not measured | n/a | Only with data from the new conditions | **No.** Partially probed by the family-cluster and geography stress tests (coverage 78.3% and 76.4%) |
| LLM-prior provenance risk | The prior is generated differently for prediction rows | not measured | n/a | No | **No.** A process risk, controlled by regenerating the prior identically |
| Upstream data errors | Mis-parsed wording, wrong weights | not measured | n/a | n/a | **No.** Logged in Step 1 and reviewed by hand |

**Reading the table.** Collecting more respondents per survey would barely change the interval: tenfold more respondents narrows it by only about 0.7%. Collecting more categories or better features is what pays, because model uncertainty is 85% of the total. Scenario widths from Step 6:

| Scenario | Mean interval width (probability scale) | Change vs today |
|---|---|---|
| Today: typical n, current model | 0.231 | +0.0% |
| Twice as many respondents per test | 0.230 | -0.4% |
| Ten times as many respondents per test | 0.229 | -0.7% |
| Unlimited respondents (no sampling noise) | 0.229 | -0.7% |
| Model uncertainty halved (more categories / better features) | 0.177 | -23.0% |
| Model uncertainty quartered | 0.143 | -38.0% |
| Unlimited respondents AND no model uncertainty (replicate-noise floor) | 0.091 | -60.7% |

The replicate-noise floor is what remains if everything reducible is removed; no amount of data on these surveys goes below it.
