# METHOD

Predicting incidence for unseen categories from qualifier wording, with calibrated 80% intervals.

## 1. Expected error, written down first
Before any model was scored we recorded: naive MAE about 0.17; final model 0.08 to 0.10; noise floor about 0.03; interval coverage about 80%; real error slightly above cross-validation because the prediction set has fewer close name-neighbours (36% vs 45%). Observed: naive 0.170, final 0.0723 (below the range, not edited afterwards), floor 0.0296, coverage 79.7%. Why the range was missed on the good side, and the caveat that goes with it, is in Section 3.2 of report 3.

## 2. Validation design
Repeated 5x5 grouped K-fold by category, because the prediction set shares no category with training; 0 categories cross the train/validation boundary in any split. Family-cluster and leave-one-country-out splits are stress tests. A random row split is run only to show leakage: it scores 0.070 against 0.075 for the same model. Full construction in report 3, Section 3.1.

## 3. Model comparison and ablations
| Model | MAE (primary) | MAE (family cluster) | MAE (geography hold-out) | Chosen |
|---|---|---|---|---|
| enet_all_nbr | 0.0723 | 0.0758 | 0.0766 | yes |
| stack_ensemble | 0.0727 | 0.0753 | 0.0712 |  |
| hierarchical_EB | 0.0732 | 0.0768 | 0.0743 |  |
| ridge_all_nbr | 0.0735 | 0.0768 | 0.0753 |  |
| ridge_all | 0.0744 | 0.0776 | 0.0747 |  |
| gbm_all_nbr | 0.0758 | 0.0780 | 0.0736 |  |
| rf_all_nbr | 0.0780 | 0.0799 | 0.0732 |  |
| ridge_structured | 0.1519 | 0.1532 | 0.1502 |  |
| knn_embedding | 0.1541 | 0.1609 | 0.1050 |  |
| geography_mean | 0.1690 | 0.1685 | 0.1699 |  |
| global_mean | 0.1698 | 0.1694 | 0.1699 |  |

The stacked ensemble is best, but the simplest model within one standard error is ridge_all (MAE 0.0744); the gaps among the top five are inside bootstrap noise. Calibration slope of the chosen model 1.08 (slightly under-dispersed predictions), bias 0.0006.

**Ablation (drop one feature group, retrain):**
| Feature group | Ridge: MAE change when dropped | Boosting: MAE change when dropped | Verdict |
|---|---|---|---|
| llm_prior | 0.0791 | 0.0704 | helps |
| wording | 0.0033 | 0.0007 | helps |
| geography | 0.0024 | 0.0012 | helps |
| category_name | 0.0019 | -0.0000 | no clear effect |
| neighbour_target_encoding | 0.0010 | -0.0001 | no clear effect |
| neighbour | 0.0009 | 0.0008 | no clear effect |
| price | -0.0004 | 0.0000 | no clear effect |
| semantic | -0.0014 | 0.0005 | no clear effect |

The LLM prior accounts for nearly all the gain over the geography and wording baselines. Hand-built wording flags, embeddings, and neighbour similarity add little once the prior is present. We keep them because they cost almost nothing and make the model less dependent on one input.

## 4. What the interval does and does not capture
Method chosen: **C_full_decomposition**. Split-conformal on the logit scale with width = sqrt(sampling + replicate + model variance), cross-conformal evaluated on the same folds.

| Interval method | Coverage | Mean width | Worst subgroup gap |
|---|---|---|---|
| A_constant_width | 0.798 | 0.243 | 0.089 |
| B_noise_scaled | 0.799 | 0.242 | 0.088 |
| C_full_decomposition | 0.797 | 0.235 | 0.038 |

It is a prediction interval for the incidence a new survey of that category and geography would return, at typical n. It captures sampling noise, replicate (wording-repeat) noise and model uncertainty. It does not capture a time shift, a new survey design, or LLM-prior provenance failures. Variance shares: sampling 1.4%, replicate 13.8%, model 84.8%. Only sampling and model uncertainty shrink with more data, and only the model term shrinks materially. Details in report 3, Sections 3.3 and 3.4.

## 5. Limitations and next steps
* **Test sample size unknown at prediction time.** Intervals assume a typical n (about 1633). A smaller real test is noisier; the interval function accepts n as an input.
* **One wave only.** There is no time dimension, so we cannot test drift. Intervals describe the cross-section.
* **Noisy wording differences.** Categories differ in recall window, price thresholds and 'which apply' options. 45 of 110 predictions are flagged for review (11 high priority).
* **Thin Canada data.** Twelve training rows; Canadian predictions lean on information pooled from other geographies and should be read with extra caution.
* **Neighbour similarity differs.** Prediction rows have fewer close neighbours in training than training rows do; expect error somewhat above 0.072.
* **LLM prior is the key dependency.** It must be generated the same way for prediction rows, cached, and never shown training outcomes.
* **Next steps.** (1) more waves, to estimate drift and a time term; (2) richer, ensembled LLM priors, to cut the dominant error source; (3) active learning: run a real test only where the prediction interval straddles a decision threshold; (4) Air Conditioners AU to US application (Step 9); (5) reproducible repository (Step 10).

## 6. The delivered predictions
110 rows; point estimates 0.18 to 0.92 (median 0.49); median interval width 0.23; 22 of 23 file checks pass; 26 categories predicted in several geographies, the largest spread 27 points.
