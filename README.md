# Predicting category incidence for unseen categories

Given a category qualifier (the wording of a survey question) and a country, this repository predicts the incidence rate a real
incidence test would return, with an 80% prediction interval, and answers the Air Conditioners (Australia to
United States) question.

## Headline results

| Item | Result |
|---|---|
| Final model (held-out by category) | `enet_all_nbr`; mean absolute error **0.0723** (bootstrap SE 0.0023); the simplest model within one SE is `ridge_all` |
| Naive baseline (predict the overall mean) | 0.170 |
| Expected error written down before any model was scored | 0.08 to 0.10; observed error is better than the range, see METHOD.md |
| Noise floor (error nobody can beat) | about 0.030 |
| Interval coverage on held-out categories | 79.7% (target 80%), method `C_full_decomposition` |
| Interval variance by source | sampling 1%, replicate noise 14%, model 85% |
| Predictions | `predictions.csv`, 110 rows, median interval width 0.23 |
| Air Conditioners, United States | **36.2%** (80% interval 26.6% to 50.0%); see `APPLICATION.md` |

The write-up is `METHOD.md`; the process overview, step-by-step guide and the report on the validation split are in
`outputs/Step_8_Method_Reports/`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # exact versions used (Python 3.15.2)
# put incidence_dataset.csv, prediction_set.csv, predictions_example.csv in data/ (or use --data-dir)
python run_pipeline.py                                 # regenerates steps 1-9 into outputs/, roughly 10-15 minutes
python check_submission.py                             # validates predictions.csv and the other files
```

`make all` and `make check` do the same where `make` is available. `python run_pipeline.py --from-step 5` reruns only
the model steps. Logs of each step are written to `logs/`.

## What is where

| Path | Contents |
|---|---|
| `predictions.csv` | the deliverable: prediction_id, point_estimate, lower_80, upper_80 |
| `METHOD.md` | the method and validation write-up |
| `APPLICATION.md` | the Air Conditioners (Australia to US) answer and trust statement |
| `EXPLAIN_THE_WORK.md` | the decision behind each step |
| `src/` | one script per step (steps 1-9) plus the packaging script (step 10) |
| `outputs/` | everything the scripts produced, one folder per step |
| `llm_cache/` | the LLM prior prompts and the answers used; step 3 reads them, so no API call is needed |
| `data/` | raw data from the template (not modified) |
| `requirements.txt`, `.python-version`, `seeds.csv` | exact environment and every place a random seed is set |
| `run_pipeline.py`, `check_submission.py`, `Makefile` | regenerate and validate |
| `MANIFEST.csv` | SHA-256 fingerprint of every file shipped |

## The pipeline

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `src/` step 1 script | clean training and prediction tables, data-quality log | `outputs/Step_1_Cleaned_Data/` |
| 2 | `src/` step 2 script | sampling and replicate noise, noise budget, row weights | `outputs/Step_2_Noise_Analysis/` |
| 3 | `src/` step 3 script | feature tables, feature dictionary, LLM prior requests and answers | `outputs/Step_3_Feature_Engineering/` |
| 4 | `src/` step 4 script | folds, leakage checks, pre-registered expectations, baselines | `outputs/Step_4_Validation_Design/` |
| 5 | `src/` step 5 script | model ladder, selection, calibration, ablation | `outputs/Step_5_Model_Development_Selection/` |
| 6 | `src/` step 6 script | interval function, coverage checks, uncertainty decomposition | `outputs/Step_6_Uncertainty_Quatification_Interval_Calibration/` |
| 7 | `src/` step 7 script | predictions.csv and the checks on it | `outputs/Step_7_Fit_Prediction_Validation/` |
| 8 | `src/` step 8 script | METHOD.md, the three reports, flow charts | `outputs/Step_8_Method_Reports/` |
| 9 | `src/` step 9 script | Air Conditioners United States estimate and report | `outputs/Step_9_Prediction_AirCon_USA/` |

The overview flow chart and the detailed chart (input, process, output and question answered by each step) are in
`outputs/Step_8_Method_Reports/fig/`.

## Reproducibility

* **Determinism.** One master seed (42) drives folds, model fitting and conformal calibration; `seeds.csv` lists every
  place it is set. The number of CPU workers in step 5 does not change the results.
* **LLM prior.** The only external input beyond the raw data is the LLM prior estimate used as a feature. Its prompts and the
  answers used are in `llm_cache/`; step 3 reads them and never calls an API. To regenerate it, step 3 writes
  `llm_prior_requests.csv`; fill `llm_prior_responses.csv` with the answers and rerun from step 3.
  The prior must be produced for the prediction rows in the same way and without any access to training outcomes.
* **Versions.** `requirements.txt` pins the packages used; `.python-version` records the interpreter.
* **Checks.** Every step stops with a message if its inputs are inconsistent. Step 4 asserts that no category appears on both
  sides of a split; step 7 asserts the structure of `predictions.csv` before and after writing it.
* **Provenance.** `MANIFEST.csv` lists a fingerprint of every shipped file. Floating-point results can differ in the last digits
  across operating systems and package versions, so compare with a tolerance rather than byte for byte.

## Use of AI

This work was built with AI assistance (Claude and Gemini) for code and drafting. Every method choice, number and assumption is documented in
`EXPLAIN_THE_WORK.md` and can be traced to a file in `outputs/`.

## Known limitations

* **Test sample size unknown at prediction time.** Intervals assume a typical n (about 1633). A smaller real test is noisier; the interval function accepts n as an input.
* **One wave only.** There is no time dimension, so we cannot test drift. Intervals describe the cross-section.
* **Noisy wording differences.** Categories differ in recall window, price thresholds and 'which apply' options. 45 of 110 predictions are flagged for review (11 high priority).
* **Thin Canada data.** Twelve training rows; Canadian predictions lean on information pooled from other geographies and should be read with extra caution.
* **Neighbour similarity differs.** Prediction rows have fewer close neighbours in training than training rows do; expect error somewhat above 0.072.
* **LLM prior is the key dependency.** It must be generated the same way for prediction rows, cached, and never shown training outcomes.
* **Next steps.** (1) more waves, to estimate drift and a time term; (2) richer, ensembled LLM priors, to cut the dominant error source; (3) active learning: run a real test only where the prediction interval straddles a decision threshold; (4) Air Conditioners AU to US application (Step 9); (5) reproducible repository (Step 10).
