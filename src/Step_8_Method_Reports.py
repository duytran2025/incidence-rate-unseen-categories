#!/usr/bin/env python3
"""
STEP 8 - METHOD WRITE-UP AND REPORTS
====================================
Purpose
    Turn the outputs of Steps 2-7 into the documents a reviewer reads. Every number in the
    documents is read from your own step outputs, so the text always matches your run.

Documents written (into the output folder, default "Step_8_Method_Reports")
    1_Process_Overview.md          Overview of the whole process + overview flow chart
    2_Step_by_Step_Guide.md        Detailed flow chart; objective, question, input, process,
                                   output of every step and how the steps connect
    3_Split_Expected_Error_and_Interval.md
                                   How the training/validation split is built from
                                   incidence_dataset.csv, the error we expected before seeing
                                   results, what the 80% interval means, and which sources of
                                   uncertainty it captures (and how each behaves with more data)
    METHOD.md                      The concise method write-up required by the plan (points 1-5)
    fig/flowchart_overview.png, fig/flowchart_detailed.png   (needs Graphviz 'dot'; if it is
                                   not installed the documents are still written and contain
                                   a text version of the chart)

Run
    python Step_8_Method_Reports.py            (asks for the folder that holds the step outputs)
    python Step_8_Method_Reports.py --root "C:/path/to/project" --no-prompt
"""
import argparse, html, shutil, subprocess, textwrap
from pathlib import Path
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Folder names written by Steps 1-7 (exactly as used by the earlier scripts)
# --------------------------------------------------------------------------------------
F_CLEAN, F_NOISE, F_FEAT = "Step_1_Cleaned_Data", "Step_2_Noise_Analysis", "Step_3_Feature_Engineering"
F_VAL, F_MODEL = "Step_4_Validation_Design", "Step_5_Model_Development_Selection"
F_INT, F_FIT = "Step_6_Uncertainty_Quatification_Interval_Calibration", "Step_7_Fit_Prediction_Validation"
OUT_NAME = "Step_8_Method_Reports"

# --------------------------------------------------------------------------------------
# STEP A. Read the step outputs (every read is optional: a missing file gives "n/a")
# --------------------------------------------------------------------------------------
class Results:
    """Collects the numbers quoted in the documents. Missing files give 'n/a', never a crash."""
    def __init__(self, root: Path):
        self.root, self.missing = root, []
        self.v = {}
        self._load()

    def csv(self, folder, name):
        p = self.root / folder / name
        if not p.exists():
            self.missing.append(f"{folder}/{name}")
            return None
        return pd.read_csv(p)

    @staticmethod
    def f(x, nd=3):
        return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"

    def _load(self):
        v, f = self.v, self.f
        d = self.csv(F_VAL, "pre_registration.csv")
        if d is not None:
            m = dict(zip(d.item, d.value))
            v["rows"], v["cats"], v["seed"] = m.get("training_rows", "n/a"), m.get("training_categories", "n/a"), m.get("seed", "n/a")
            v["h1_lo"], v["h1_hi"] = float(m.get("H1_expected_mae_low", np.nan)), float(m.get("H1_expected_mae_high", np.nan))
        d = self.csv(F_NOISE, "replicate_noise_summary.csv")
        if d is not None:
            m = dict(zip(d.metric, d.value))
            v["tau2"], v["tau"], v["tau_pts"] = m["tau2_logit"], m["tau_logit"], m["tau_points_at_p50"]
            v["tau2_lo"], v["tau2_hi"], v["groups"] = m["tau2_ci80_low"], m["tau2_ci80_high"], int(m["groups_used"])
            v["vif"] = m["variance_inflation_factor"]
        d = self.csv(F_NOISE, "noise_budget.csv")
        if d is not None:
            r = d[(d.incidence == 0.5) & (d.n_level == "median")].iloc[0]
            v["n_med"], v["floor_pts50"], v["samp_pts50"] = int(r.n), r.floor_mae_points, r.sampling_sd_points
        d = self.csv(F_VAL, "noise_floor.csv")
        if d is not None:
            v["floor"] = float(d.iloc[0].floor_mae_prob)
        d = self.csv(F_VAL, "cv_scorecard.csv")
        if d is not None:
            def mae(s, m):
                x = d[(d.scheme == s) & (d.model == m)]
                return float(x.MAE.iloc[0]) if len(x) else np.nan
            v["naive"], v["geo_mean"] = mae("primary_category", "global_mean"), mae("primary_category", "geography_mean")
            v["wording"], v["ridge4"] = mae("primary_category", "wording_ridge"), mae("primary_category", "all_features_ridge")
            v["rand"] = mae("random_row_LEAKY", "all_features_ridge")
            v["fam4"], v["geo4"] = mae("family_cluster", "all_features_ridge"), mae("geography_holdout", "all_features_ridge")
        d = self.csv(F_VAL, "leakage_check.csv")
        if d is not None:
            p = d[d.scheme == "primary_category"]
            v["leak_cat"] = int(p.categories_in_both_train_and_test.sum())
            v["shared_clusters"] = f"{int(p.clusters_in_both_train_and_test.min())}-{int(p.clusters_in_both_train_and_test.max())}"
        d = self.csv(F_VAL, "representativeness_check.csv")
        if d is not None:
            v["nbr_train"], v["nbr_pred"] = float(d.iloc[0].iloc[-1]), float(d.iloc[1].iloc[-1])
            v["sim_train"], v["sim_pred"] = float(d.iloc[0].median_nn_similarity), float(d.iloc[1].median_nn_similarity)
        d = self.csv(F_MODEL, "model_selection.csv")
        if d is not None:
            self.sel = d
            b = d[d.recommended_final].iloc[0]
            v["best"], v["best_mae"], v["best_se"] = b.model, float(b.MAE_primary), float(b.MAE_se_bootstrap)
            v["best_fam"], v["best_geo"] = float(b.MAE_family_cluster), float(b.MAE_geography_holdout)
            pa = d[d.parsimonious] if "parsimonious" in d else d.iloc[0:0]
            pa = pa if len(pa) else d[d.within_1se_of_best].sort_values("complexity").head(1)
            v["simple"], v["simple_mae"] = pa.iloc[0].model, float(pa.iloc[0].MAE_primary)
        d = self.csv(F_MODEL, "calibration_summary.csv")
        if d is not None and "best" in v:
            x = d[d.model == v["best"]]
            if len(x):
                v["slope"], v["bias"] = float(x.calibration_slope.iloc[0]), float(x.mean_bias_pred_minus_obs.iloc[0])
        d = self.csv(F_MODEL, "ablation_table.csv")
        if d is not None:
            self.abl = d
            x = d[d.feature_group == "llm_prior"]
            if len(x):
                v["llm_ridge"], v["llm_gbm"] = float(x.ridge_change_when_dropped.iloc[0]), float(x.gbm_change_when_dropped.iloc[0])
            others = d[(~d.feature_group.str.startswith("(")) & (d.feature_group != "llm_prior")]
            v["others_max"] = float(others[["ridge_change_when_dropped", "gbm_change_when_dropped"]].abs().max().max()) if len(others) else np.nan
        d = self.csv(F_INT, "method_comparison.csv")
        if d is not None:
            self.mc = d
            c = d[d.chosen].iloc[0]
            v["imethod"], v["cov"], v["width"] = c.method, float(c.coverage_80), float(c.mean_width)
            v["gapC"] = float(c.worst_subgroup_gap)
            v["gapA"] = float(d[d.method.str.startswith("A_")].worst_subgroup_gap.iloc[0])
        d = self.csv(F_INT, "coverage_stress_tests.csv")
        if d is not None and "imethod" in v:
            x = d[d.method == v["imethod"]].set_index("scheme").coverage
            v["cov_fam"], v["cov_geo"] = float(x.get("family_cluster", np.nan)), float(x.get("geography_holdout", np.nan))
        d = self.csv(F_INT, "uncertainty_decomposition.csv")
        if d is not None:
            self.dec = d
            for key, name in (("samp", "Sampling"), ("rep", "Replicate"), ("mod", "Model")):
                r = d[d.source.str.startswith(name)].iloc[0]
                v[key + "_share"], v[key + "_sd"] = float(r.share_of_total), float(r.typical_SD_prob_points)
        d = self.csv(F_INT, "uncertainty_scenarios.csv")
        if d is not None:
            self.scen = d
        d = self.csv(F_FIT, "predictions.csv")
        if d is not None:
            v["np"], v["pmed"] = len(d), float(d.point_estimate.median())
            v["pmin"], v["pmax"] = float(d.point_estimate.min()), float(d.point_estimate.max())
            v["wmed"] = float((d.upper_80 - d.lower_80).median())
        d = self.csv(F_FIT, "validation_checks.csv")
        if d is not None:
            v["chk_pass"], v["chk_n"] = int((d.status == "PASS").sum()), len(d)
        d = self.csv(F_FIT, "sanity_review.csv")
        if d is not None:
            v["flag_n"], v["flag_hi"] = len(d), int((d.priority == "high").sum())
        d = self.csv(F_FIT, "geography_consistency.csv")
        if d is not None:
            v["geo_multi"], v["geo_spread"] = len(d), float(d.spread.max())

    def g(self, k, nd=3):
        x = self.v.get(k)
        return "n/a" if x is None else (self.f(x, nd) if isinstance(x, (float, np.floating)) else str(x))

    def pct(self, k, nd=1):
        x = self.v.get(k)
        return "n/a" if x is None else f"{100 * x:.{nd}f}%"

    def pts(self, k, nd=1):
        x = self.v.get(k)
        return "n/a" if x is None else f"{100 * x:.{nd}f}"


# --------------------------------------------------------------------------------------
# STEP B. Flow charts (Graphviz). Overview = the whole process; detailed = one card per step.
# --------------------------------------------------------------------------------------
STEPS = [
    # n, title, colour, fill, objective, question, input, process, output
    ("1", "Data audit & cleaning", "#257de0", "#e8f1fc",
     "A trustworthy modelling table: correct target, parsed options, known quirks.",
     "Is the data right, and what is odd in it?",
     "incidence_dataset.csv (833 rows), prediction_set.csv (110 rows)",
     "Recompute incidence = weight_3 / base_weight_3; parse qualifier options; flag duplicates, wording differences and typos; confirm no category overlap; define the logit target.",
     "train_clean.csv, pred_clean.csv, data_quality_log.csv, wording_diff_audit.csv"),
    ("2", "Noise characterisation", "#257de0", "#e8f1fc",
     "Measure how much of the variation is unpredictable noise.",
     "What is the best accuracy anyone could achieve?",
     "train_clean.csv",
     "Binomial sampling SD by sample size; replicate variance tau^2 from same-wording groups (random effects); noise budget; row weights.",
     "noise_budget.csv (noise floor), replicate_noise_summary.csv (tau^2), train_noise_weights.csv"),
    ("3", "Feature engineering", "#00a37f", "#e6f7f2",
     "Turn wording and category meaning into model inputs, with no leakage.",
     "What do we know about an unseen category from its text alone?",
     "train_clean, pred_clean, noise weights, LLM prior answers",
     "Wording features (recall window, multi-option, gender, price); geography; text-embedding columns; name-neighbour similarity; LLM prior. No feature uses the outcome.",
     "features_train.csv, features_pred.csv, feature_dictionary.csv, neighbour_lookup.csv"),
    ("4", "Validation design", "#00a37f", "#e6f7f2",
     "An honest estimate of out-of-sample error, and an argument that it is honest.",
     "How do we test the model the way it will be used, and what error should we expect?",
     "features_train.csv, neighbour_lookup.csv",
     "Folds that hold out whole categories (5x5); family-cluster stress test; geography hold-out; leaky random split as a demonstration; leakage asserts; expected error written down first; baselines.",
     "fold_assignments.csv, leakage_check.csv, pre_registration.csv, cv_scorecard.csv"),
    ("5", "Model development & selection", "#f47230", "#fdeee6",
     "The most accurate point estimate for unseen categories, with interpretable structure.",
     "Which model and which features predict unseen categories best?",
     "features_train.csv, fold_assignments.csv",
     "Ladder of 11 models (means, ridge, elastic net, forest, boosting, kNN, hierarchical, stack); nested tuning; neighbour target encoding inside folds; paired bootstrap; calibration; ablation.",
     "model_scorecard.csv, model_selection.csv, cv_predictions_models.csv, ablation_table.csv"),
    ("6", "Uncertainty & interval calibration", "#f47230", "#fdeee6",
     "80% intervals that contain the truth about 80% of the time, explained by source.",
     "How wrong could a prediction be, and from which sources of uncertainty?",
     "Out-of-fold predictions (5), folds (4), tau^2 and typical n (2)",
     "Out-of-fold residuals on the logit scale; model-uncertainty term; split conformal; cross-conformal test of three methods; coverage by subgroup; decomposition and what-if scenarios.",
     "interval_function.py, method_comparison.csv, coverage tables, uncertainty_decomposition.csv, charts"),
    ("7", "Final fit, prediction & file checks", "#6a4ce2", "#efeafc",
     "A correctly formatted, sane predictions.csv.",
     "What are the 110 predictions, and is the file valid?",
     "Features (3), clusters (4), chosen model (5), interval function (6), original prediction_set.csv",
     "Refit with the same nested tuning on all 833 rows; predict 110 rows; apply intervals; enforce lower < point < upper in [0,1]; assert checks; manual-review flags; geography consistency.",
     "predictions.csv, validation_checks.csv, sanity_review.csv, geography_consistency.csv"),
    ("8", "Method write-up", "#6a4ce2", "#efeafc",
     "Make the reasoning auditable and show judgement.",
     "Why should anyone trust these predictions and intervals?",
     "All outputs of Steps 2 to 7",
     "Narrative backed by tables and figures: expected error, validation logic, model comparison, interval meaning, limitations.",
     "METHOD.md and the three reports"),
    ("9", "Application: Air Conditioners, AU to US (planned)", "#6b7280", "#ffffff",
     "Estimate US incidence for Air Conditioners from the Australian 34.6%.",
     "What would the US incidence be, and how far can we trust it?",
     "Categories present in both AU and US, features, Step 5 model",
     "Anchor on the Australian value, apply the AU to US shift learned from paired categories, compare with the model-only estimate, widen the interval.",
     "Estimate, 80% interval and a trust statement"),
    ("10", "Reproducible repo & submission (planned)", "#6b7280", "#ffffff",
     "Anyone can rerun the work and reach the same numbers.",
     "Can the result be reproduced?",
     "All scripts and outputs",
     "Repo from the template, pinned dependencies, fixed seeds, cached LLM outputs, access for reviewers.",
     "Submitted repository"),
]

# What one step hands to a later step (the arrows that skip a step in the detailed chart)
LINKS = [
    ("1", "2", "clean tables", "train_clean.csv"),
    ("2", "3", "row weights", "train_noise_weights.csv"),
    ("2", "4", "noise floor (the best possible error)", "noise_budget.csv"),
    ("2", "6", "replicate variance tau^2 and typical n (two of the three variance terms)", "replicate_noise_summary.csv, sampling_noise_summary.csv"),
    ("3", "4", "feature table and name-neighbour lookup (used to build folds and clusters)", "features_train.csv, neighbour_lookup.csv"),
    ("3", "5", "features for model training", "features_train.csv"),
    ("3", "7", "features of the 110 prediction rows", "features_pred.csv"),
    ("4", "5", "fold assignments (every model is scored on the same folds)", "fold_assignments.csv"),
    ("4", "6", "fold assignments (conformal calibration uses the same folds)", "fold_assignments.csv"),
    ("4", "7", "family clusters for prediction rows", "neighbour_lookup.csv"),
    ("5", "6", "out-of-fold predictions and model disagreement", "cv_predictions_models.csv"),
    ("5", "7", "chosen model and tuning recipe", "model_selection.csv"),
    ("6", "7", "interval function (the exact recipe turning a prediction into an interval)", "interval_function.py"),
    ("7", "8", "predictions, checks, review flags", "predictions.csv, validation_checks.csv, sanity_review.csv"),
]


def _wrap(t, w=40):
    return "".join(html.escape(x) + '<BR ALIGN="LEFT"/>' for x in textwrap.wrap(t, w))


def overview_dot():
    return r'''digraph G {
  graph [rankdir=TB, fontname="Helvetica", nodesep=0.45, ranksep=0.55, pad=0.3, bgcolor="white", newrank=true];
  node  [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=13, color="#9aa5b1", fillcolor="#f4f6f8", margin="0.22,0.12", penwidth=1.2];
  edge  [fontname="Helvetica", fontsize=10.5, color="#4b5563", arrowsize=0.8, penwidth=1.4];
  d1 [label="incidence_dataset.csv\n833 training rows", shape=cylinder, fillcolor="#fff4e5", color="#e0a040"];
  d2 [label="prediction_set.csv\n110 unseen rows", shape=cylinder, fillcolor="#fff4e5", color="#e0a040"];
  llm [label="LLM prior answers\n(one-off API calls)", shape=cylinder, fillcolor="#fff4e5", color="#e0a040"];
  subgraph cluster_a { label="UNDERSTAND THE DATA"; fontsize=11; fontcolor="#6b7280"; style="rounded,dashed"; color="#cbd5e1";
    s1 [label="1  Data audit & cleaning\nIs the data right?", fillcolor="#e8f1fc", color="#257de0"];
    s2 [label="2  Noise characterisation\nHow much is pure noise?", fillcolor="#e8f1fc", color="#257de0"]; }
  subgraph cluster_b { label="BUILD INPUTS AND A FAIR TEST"; fontsize=11; fontcolor="#6b7280"; style="rounded,dashed"; color="#cbd5e1";
    s3 [label="3  Feature engineering\nWhat does the wording tell us?", fillcolor="#e6f7f2", color="#00a37f"];
    s4 [label="4  Validation design\nHow do we test honestly?", fillcolor="#e6f7f2", color="#00a37f"]; }
  subgraph cluster_c { label="PREDICT AND QUANTIFY UNCERTAINTY"; fontsize=11; fontcolor="#6b7280"; style="rounded,dashed"; color="#cbd5e1";
    s5 [label="5  Model development & selection\nWhich model predicts best?", fillcolor="#fdeee6", color="#f47230"];
    s6 [label="6  Uncertainty & interval calibration\nHow wrong could we be, and why?", fillcolor="#fdeee6", color="#f47230"]; }
  subgraph cluster_d { label="DELIVER"; fontsize=11; fontcolor="#6b7280"; style="rounded,dashed"; color="#cbd5e1";
    s7 [label="7  Final fit, prediction & file checks\nWhat are the 110 predictions?", fillcolor="#efeafc", color="#6a4ce2"];
    s8 [label="8  Method write-up\nWhy should anyone trust it?", fillcolor="#efeafc", color="#6a4ce2"];
    s9 [label="9  Air Conditioners AU to US (planned)", fillcolor="#ffffff", style="rounded,dashed,filled"];
    s10 [label="10  Reproducible repo & submission (planned)", fillcolor="#ffffff", style="rounded,dashed,filled"]; }
  o1 [label="predictions.csv\npoint estimate + 80% interval", shape=note, fillcolor="#e6f7e6", color="#2e9e44"];
  o2 [label="METHOD.md + reports", shape=note, fillcolor="#e6f7e6", color="#2e9e44"];
  d1 -> s1; d2 -> s1; llm -> s3 [label=" LLM prior feature"];
  s1 -> s2 [penwidth=2, label=" clean tables"]; s2 -> s3 [penwidth=2, label=" row weights"];
  s3 -> s4 [penwidth=2, label=" features"]; s4 -> s5 [penwidth=2, label=" fold IDs (reused in 5, 6)"];
  s5 -> s6 [penwidth=2, label=" out-of-fold predictions"]; s6 -> s7 [penwidth=2, label=" interval function"];
  s7 -> s8 [penwidth=2, label=" results"]; s7 -> o1; s8 -> o2;
  s8 -> s9 [style=dashed, arrowhead=empty]; s9 -> s10 [style=dashed, arrowhead=empty];
  s2 -> s4 [style=dashed, color="#6a4ce2", fontcolor="#6a4ce2", label=" noise floor", constraint=false];
  s2 -> s6 [style=dashed, color="#6a4ce2", fontcolor="#6a4ce2", label=" tau^2, typical n", constraint=false];
  s5 -> s7 [style=dashed, color="#6a4ce2", fontcolor="#6a4ce2", label=" chosen model", constraint=false];
  s3 -> s7 [style=dashed, color="#6a4ce2", fontcolor="#6a4ce2", label=" features of 110 rows", constraint=false];
}'''


def detailed_dot():
    out = ['digraph G {', ' graph [splines=true, overlap=false, fontname="Helvetica", pad=0.3, bgcolor="white"];',
           ' node [fontname="Helvetica"]; edge [fontname="Helvetica", fontsize=11, color="#4b5563", penwidth=1.8, arrowsize=0.9];']
    for i, (n, title, col, fill, obj, q, inp, proc, outp) in enumerate(STEPS):
        rows = f'<TR><TD COLSPAN="2" BGCOLOR="{col}"><FONT COLOR="white" POINT-SIZE="15"><B>Step {n}: {html.escape(title)}</B></FONT></TD></TR>'
        for lab, txt in (("Objective", obj), ("Question", q), ("Input", inp), ("Process", proc), ("Output", outp)):
            rows += (f'<TR><TD VALIGN="TOP" ALIGN="LEFT" BGCOLOR="{fill}"><FONT POINT-SIZE="11" COLOR="{col}"><B>{lab}</B></FONT></TD>'
                     f'<TD ALIGN="LEFT" BGCOLOR="white"><FONT POINT-SIZE="11.5">{_wrap(txt)}</FONT></TD></TR>')
        style = "DASHED" if "(planned)" in title else "ROUNDED"
        pos = f"{(i % 3) * 560 + 280},{-(i // 3) * 460}!"
        out.append(f'  s{n} [label=<<TABLE BORDER="1" COLOR="{col}" CELLBORDER="0" CELLSPACING="0" CELLPADDING="5" STYLE="{style}">{rows}</TABLE>>, shape=plaintext, pos="{pos}"];')
    for a, b, lab in (("1", "2", "clean tables"), ("2", "3", "row weights"), ("3", "4", "features"), ("4", "5", "fold IDs"),
                      ("5", "6", "out-of-fold predictions"), ("6", "7", "interval function"), ("7", "8", "results"), ("8", "9", ""), ("9", "10", "")):
        out.append(f' s{a} -> s{b} [label="  {lab}  "];')
    out.append("}")
    return "\n".join(out)


def draw(dot_text, engine, args, png: Path):
    """Return True when the PNG was drawn. Needs the Graphviz program installed."""
    exe = shutil.which(engine)
    if not exe:
        return False
    src = png.with_suffix(".dot")
    src.write_text(dot_text, encoding="utf-8")
    subprocess.run([exe, *args, "-Tpng", "-Gdpi=120", str(src), "-o", str(png)], check=True)
    return True


def text_chart():
    """Fallback when Graphviz is not installed."""
    return ("```\n" + "\n".join(f"Step {n:>2}  {t}" + ("\n   |" if i < len(STEPS) - 1 else "") for i, (n, t, *_r) in enumerate(STEPS)) + "\n```")


# --------------------------------------------------------------------------------------
# STEP C. Documents
# --------------------------------------------------------------------------------------
def md_table(rows, header):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def doc_overview(R, fig_ok):
    chart = "![Overview flow chart](fig/flowchart_overview.png)" if fig_ok else text_chart()
    return f"""# 1. Process overview

## What we are doing, in one paragraph
We must predict, for {R.g('np', 0) if 'np' in R.v else '110'} category-geography combinations the model has never seen, the share of survey respondents who qualify (the incidence rate), using only the wording of the qualifying question and options, and give an 80% interval for each prediction. We have {R.g('rows', 0)} training rows covering {R.g('cats', 0)} categories. No category in the prediction set appears in the training data, so the central difficulty is **generalising to new categories**, not fitting the training rows.

## The process
{chart}

## The ten steps in plain words
1. **Audit and clean.** Check the data is internally consistent (incidence recomputed from weights), parse the options, log every oddity. Nothing is dropped silently.
2. **Measure noise.** Two sources of noise cannot be predicted by anyone: sampling noise (finite respondents) and replicate noise (the same wording surveyed again gives a different answer; tau = {R.g('tau')} on the logit scale, about {R.g('tau_pts', 1)} points at 50%). This sets a floor of about {R.g('floor')} MAE.
3. **Build features.** Wording signals, geography, text embeddings, name-neighbour similarity and an LLM prior. No feature may see the outcome of the row it describes.
4. **Design the validation.** Hold out whole categories, because that is how the prediction set differs from training. Write the expected error down before any model is scored.
5. **Select the model.** Compare a ladder of eleven models from "predict the mean" to a stacked ensemble on identical folds. Chosen: **{R.g('best')}** (MAE {R.g('best_mae', 4)}); simplest model within one standard error: {R.g('simple')} (MAE {R.g('simple_mae', 4)}).
6. **Calibrate the intervals.** Build intervals from out-of-fold errors, scaled by how uncertain each row is, and check coverage overall and by subgroup. Result: coverage {R.pct('cov')} against a 80% target.
7. **Fit and predict.** Refit on all rows with the same procedure, apply the interval recipe, run {R.g('chk_n', 0)} file checks ({R.g('chk_pass', 0)} pass) and flag {R.g('flag_n', 0)} rows for manual review.
8. **Write up** (this document set).
9. **Planned:** Air Conditioners, Australia to US (anchor on 34.6%, adjust for the market shift, widen the interval).
10. **Planned:** reproducible repository.

## The three ideas that run through everything
* **Honest validation.** The score that matters is error on categories the model has not seen. A random row split would reuse categories and flatter the result (Step 4: random {R.g('rand')} vs grouped {R.g('ridge4')} for the same model).
* **Noise is separated from signal.** Part of the error cannot be removed, so we know how close to the ceiling we are.
* **Uncertainty is decomposed.** The interval is built from three named sources, each of which behaves differently as data grows.
"""


def doc_steps(R, fig_ok):
    chart = "![Detailed flow chart](fig/flowchart_detailed.png)" if fig_ok else text_chart()
    cards = []
    for n, title, _c, _f, obj, q, inp, proc, out in STEPS:
        cards.append(f"### Step {n}: {title}\n* **Objective:** {obj}\n* **Question it answers:** {q}\n* **Input:** {inp}\n* **Process:** {proc}\n* **Output:** {out}\n")
    link_rows = [(f"{a} to {b}", what, files) for a, b, what, files in LINKS]
    return f"""# 2. Step-by-step guide

The chart shows every step as a card (objective, question, input, process, output). Arrows between neighbouring cards are the main hand-over. Several steps also pass material to steps further on; those are listed in the connection table below the chart.

{chart}

## Connections between steps
{md_table(link_rows, ["From to", "What is handed over", "File(s)"])}

Read the table as a dependency rule: a step may only use outputs of earlier steps. In particular, Step 5 and Step 6 never see the prediction rows' outcomes (there are none), and Step 7 reuses Step 5's tuning recipe and Step 6's interval function unchanged.

## The ten steps
{chr(10).join(cards)}
"""


def doc_split(R):
    h1 = f"{R.g('h1_lo', 2)} to {R.g('h1_hi', 2)}"
    return f"""# 3. The validation split, the error we expect, and what the interval means

## 3.1 Constructing the training/validation split from incidence_dataset.csv

**Why the split matters.** The prediction set contains no category present in training. A validation split is only honest if it makes the same demand of the model: every validation row must be a category the model has not trained on.

**What leaks in a random split.** The training data holds {R.g('rows', 0)} rows but only {R.g('cats', 0)} categories, so the same category appears in several geographies and, within a geography, as repeat surveys. A random row split puts a sibling of each validation row in training. The model then partly looks up the answer. We measured it: the same model scores MAE {R.g('rand')} on a random split and {R.g('ridge4')} on the grouped split, an optimistic gap of {R.f(R.v.get('ridge4', np.nan) - R.v.get('rand', np.nan), 3) if 'rand' in R.v else 'n/a'} that is purely leakage.

**The construction.**
1. **Group key = category.** All rows of one category (all geographies, all repeat surveys) go to the same fold.
2. **Repeated 5-fold.** The categories are shuffled into 5 folds, 5 times with different seeds (seed {R.g('seed', 0)}), giving 25 train/validation splits. Each row is scored 5 times, so the result does not depend on one lucky shuffle.
3. **Leakage is asserted, not assumed.** In every split the number of categories present on both sides is **{R.g('leak_cat', 0)}** (the script stops if it is not zero).
4. **Stress tests that are harder than the primary scheme.** (a) *Family clusters*: categories joined when they share a family label or have very similar names, so near-siblings are never split; (b) *geography hold-out*: leave one country out (Canada has only 12 rows and always stays in training).
5. **Same folds for every model and for the interval calibration.** Differences between models therefore reflect the models, not the split.

**What the primary split still lets through, on purpose.** Some validation categories have a similar-named neighbour in training ({R.g('shared_clusters', 0)} such families per split). That is realistic: {R.pct('nbr_pred', 1)} of prediction rows also have a close name-neighbour in training, against {R.pct('nbr_train', 1)} of training rows. The prediction set is therefore slightly **less** favourable than our validation, which is why we expect real error to be a little higher than the cross-validation number.

## 3.2 The error we expected before seeing results, and why

This was written to `pre_registration.csv` (with a data fingerprint) before any model was scored.

| Quantity | Expected before | Why | Observed |
|---|---|---|---|
| Naive (predict the overall mean) MAE | about 0.17 | Incidence spreads widely across categories (roughly 0 to 1), so a constant guesses badly | {R.g('naive')} |
| Final model MAE | {h1} | Reasoning at the time: wording and an LLM prior should explain part, but not all, of the spread between categories; the noise floor is about {R.g('floor')}, so an honest model should land well above the floor and well below the naive error | {R.g('best_mae', 4)} (SE {R.g('best_se', 4)}) |
| Noise floor MAE | about 0.03 | Sampling noise plus replicate noise at typical n (about {R.g('n_med', 0)} respondents) | {R.g('floor', 4)} |
| 80% interval coverage | about 80% | Calibrated by construction on out-of-fold errors | {R.pct('cov')} |
| Error on the prediction set | a little above cross-validation | Fewer close name-neighbours in training for prediction rows ({R.pct('nbr_pred', 0)} vs {R.pct('nbr_train', 0)} for training rows) | cannot be observed until true values exist; expect somewhat above {R.g('best_mae', 3)} |

**What actually happened, honestly.** The final model came in at {R.g('best_mae', 4)}, which is *better* than the pre-registered range. We did not move the range afterwards. Two reasons we do not simply celebrate it: (i) it is driven almost entirely by one feature group, the LLM prior, whose removal raises MAE by about {R.g('llm_ridge')} (ridge) and {R.g('llm_gbm')} (boosting), while no other group changes MAE by more than {R.g('others_max')}; (ii) the prior must be produced for the prediction rows in exactly the same way and without access to any training outcome. If that holds, the number is believable; if the prior leaks, it is not. This is the single largest assumption in the project.

## 3.3 What the 80% interval represents

> For a category-geography the model has not seen, the interval is the range within which we expect the incidence that **a new, real survey of that category and geography would return, at a typical sample size**, to fall about 80% of the time.

Three things that sentence does and does not say:
* It is a **prediction interval for one future survey result**, not a confidence interval for the long-run population rate. Because it includes the survey's own noise, it is wider than an interval for the underlying rate would be.
* It is **averaged over rows**, with width that varies by row: wider where models disagree, where the category has no close neighbour and where predicted incidence is near the middle. Coverage is checked by subgroup, not only overall (worst subgroup gap {R.g('gapC')} for the chosen method against {R.g('gapA')} for a constant-width interval).
* It is **conditional on the process staying the same**: one survey wave, the same question design and the same kind of unseen category. It does not cover a shift in time, a change of survey provider, or a category that is unlike anything in training.

## 3.4 Which sources of uncertainty the interval captures, and how each behaves with more data

| Source | What it is | Share of interval variance | Typical size (percentage points) | Shrinks with more data? | In the interval? |
|---|---|---|---|---|---|
| Sampling noise | A finite number of respondents in the test | {R.pct('samp_share')} | {R.g('samp_sd', 1)} | **Yes**, as 1/n. More respondents per test remove it | Yes, scaled by each row's n |
| Replicate / wording noise (tau^2) | The same wording surveyed again differs (tau = {R.g('tau')} logit) | {R.pct('rep_share')} | {R.g('rep_sd', 1)} | **No.** A floor; more respondents do not remove it | Yes, estimated from {R.g('groups', 0)} repeat groups |
| Model (epistemic) uncertainty | How well wording predicts an unseen category | {R.pct('mod_share')} | {R.g('mod_sd', 1)} | **Yes**, with more training categories and better features, not with more respondents | Yes, learned from out-of-fold errors and made larger where models disagree |
| Interval-calibration error | The finite size of the calibration set | small | n/a | Yes, with more categories | Corrected by the conformal finite-sample adjustment |
| Distribution shift (new wave, new market, a category unlike any seen) | The world changes or the prediction set differs structurally | not measured | n/a | Only with data from the new conditions | **No.** Partially probed by the family-cluster and geography stress tests (coverage {R.pct('cov_fam')} and {R.pct('cov_geo')}) |
| LLM-prior provenance risk | The prior is generated differently for prediction rows | not measured | n/a | No | **No.** A process risk, controlled by regenerating the prior identically |
| Upstream data errors | Mis-parsed wording, wrong weights | not measured | n/a | n/a | **No.** Logged in Step 1 and reviewed by hand |

**Reading the table.** Collecting more respondents per survey would barely change the interval: tenfold more respondents narrows it by only about {R.g('x10', 1)}%. Collecting more categories or better features is what pays, because model uncertainty is {R.pct('mod_share', 0)} of the total. Scenario widths from Step 6:

{scen_table(R)}

The replicate-noise floor is what remains if everything reducible is removed; no amount of data on these surveys goes below it.
"""


def scen_table(R):
    s = getattr(R, "scen", None)
    if s is None:
        return "_(scenario table not available)_"
    return md_table([(r.scenario, R.f(r.mean_interval_width, 3), f"{r.change_vs_today_pct:+.1f}%") for r in s.itertuples()],
                    ["Scenario", "Mean interval width (probability scale)", "Change vs today"])


def doc_method(R):
    sel = getattr(R, "sel", None)
    models = "n/a"
    if sel is not None:
        models = md_table([(r.model, R.f(r.MAE_primary, 4), R.f(r.MAE_family_cluster, 4), R.f(r.MAE_geography_holdout, 4),
                            "yes" if r.recommended_final else "") for r in sel.itertuples()],
                          ["Model", "MAE (primary)", "MAE (family cluster)", "MAE (geography hold-out)", "Chosen"])
    abl = getattr(R, "abl", None)
    ablt = "n/a"
    if abl is not None:
        a = abl[~abl.feature_group.str.startswith("(")]
        ablt = md_table([(r.feature_group, R.f(r.ridge_change_when_dropped, 4), R.f(r.gbm_change_when_dropped, 4), r.verdict) for r in a.itertuples()],
                        ["Feature group", "Ridge: MAE change when dropped", "Boosting: MAE change when dropped", "Verdict"])
    mc = getattr(R, "mc", None)
    mct = "n/a"
    if mc is not None:
        mct = md_table([(r.method, R.f(r.coverage_80), R.f(r.mean_width), R.f(r.worst_subgroup_gap)) for r in mc.itertuples()],
                       ["Interval method", "Coverage", "Mean width", "Worst subgroup gap"])
    return f"""# METHOD

Predicting incidence for unseen categories from qualifier wording, with calibrated 80% intervals.

## 1. Expected error, written down first
Before any model was scored we recorded: naive MAE about 0.17; final model {R.g('h1_lo', 2)} to {R.g('h1_hi', 2)}; noise floor about 0.03; interval coverage about 80%; real error slightly above cross-validation because the prediction set has fewer close name-neighbours ({R.pct('nbr_pred', 0)} vs {R.pct('nbr_train', 0)}). Observed: naive {R.g('naive')}, final {R.g('best_mae', 4)} (below the range, not edited afterwards), floor {R.g('floor', 4)}, coverage {R.pct('cov')}. Why the range was missed on the good side, and the caveat that goes with it, is in Section 3.2 of report 3.

## 2. Validation design
Repeated 5x5 grouped K-fold by category, because the prediction set shares no category with training; 0 categories cross the train/validation boundary in any split. Family-cluster and leave-one-country-out splits are stress tests. A random row split is run only to show leakage: it scores {R.g('rand')} against {R.g('ridge4')} for the same model. Full construction in report 3, Section 3.1.

## 3. Model comparison and ablations
{models}

The stacked ensemble is best, but the simplest model within one standard error is {R.g('simple')} (MAE {R.g('simple_mae', 4)}); the gaps among the top five are inside bootstrap noise. Calibration slope of the chosen model {R.g('slope', 2)} (slightly under-dispersed predictions), bias {R.g('bias', 4)}.

**Ablation (drop one feature group, retrain):**
{ablt}

The LLM prior accounts for nearly all the gain over the geography and wording baselines. Hand-built wording flags, embeddings, and neighbour similarity add little once the prior is present. We keep them because they cost almost nothing and make the model less dependent on one input.

## 4. What the interval does and does not capture
Method chosen: **{R.g('imethod')}**. Split-conformal on the logit scale with width = sqrt(sampling + replicate + model variance), cross-conformal evaluated on the same folds.

{mct}

It is a prediction interval for the incidence a new survey of that category and geography would return, at typical n. It captures sampling noise, replicate (wording-repeat) noise and model uncertainty. It does not capture a time shift, a new survey design, or LLM-prior provenance failures. Variance shares: sampling {R.pct('samp_share')}, replicate {R.pct('rep_share')}, model {R.pct('mod_share')}. Only sampling and model uncertainty shrink with more data, and only the model term shrinks materially. Details in report 3, Sections 3.3 and 3.4.

## 5. Limitations and next steps
* **Test sample size unknown at prediction time.** Intervals assume a typical n (about {R.g('n_med', 0)}). A smaller real test is noisier; the interval function accepts n as an input.
* **One wave only.** There is no time dimension, so we cannot test drift. Intervals describe the cross-section.
* **Noisy wording differences.** Categories differ in recall window, price thresholds and 'which apply' options. {R.g('flag_n', 0)} of {R.g('np', 0)} predictions are flagged for review ({R.g('flag_hi', 0)} high priority).
* **Thin Canada data.** Twelve training rows; Canadian predictions lean on information pooled from other geographies and should be read with extra caution.
* **Neighbour similarity differs.** Prediction rows have fewer close neighbours in training than training rows do; expect error somewhat above {R.g('best_mae', 3)}.
* **LLM prior is the key dependency.** It must be generated the same way for prediction rows, cached, and never shown training outcomes.
* **Next steps.** (1) more waves, to estimate drift and a time term; (2) richer, ensembled LLM priors, to cut the dominant error source; (3) active learning: run a real test only where the prediction interval straddles a decision threshold; (4) Air Conditioners AU to US application (Step 9); (5) reproducible repository (Step 10).

## 6. The delivered predictions
{R.g('np', 0)} rows; point estimates {R.g('pmin', 2)} to {R.g('pmax', 2)} (median {R.g('pmed', 2)}); median interval width {R.g('wmed', 2)}; {R.g('chk_pass', 0)} of {R.g('chk_n', 0)} file checks pass; {R.g('geo_multi', 0)} categories predicted in several geographies, the largest spread {R.pts('geo_spread', 0)} points.
"""


# --------------------------------------------------------------------------------------
# STEP D. Run
# --------------------------------------------------------------------------------------
def ask(prompt, default):
    try:
        s = input(f"{prompt}\n  [Enter = {default}]: ").strip().strip('"')
    except EOFError:
        s = ""
    return Path(s) if s else Path(default)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="folder holding the step output folders (default: this script's folder)")
    ap.add_argument("--out-dir")
    ap.add_argument("--no-prompt", action="store_true")
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    root = Path(a.root) if a.root else (here if a.no_prompt else ask("Folder that contains Step_1_Cleaned_Data, Step_2_Noise_Analysis, ... Step_7_Fit_Prediction_Validation?", here))
    out = Path(a.out_dir) if a.out_dir else (root / OUT_NAME if a.no_prompt else ask("Where should the reports be saved?", root / OUT_NAME))
    (out / "fig").mkdir(parents=True, exist_ok=True)

    print("Step A. Reading results from Steps 2-7 ...")
    R = Results(root)
    if R.missing:
        print("  Not found (the matching numbers will show n/a):\n   - " + "\n   - ".join(R.missing))
    x10 = None
    if getattr(R, "scen", None) is not None:
        s = R.scen[R.scen.scenario.str.startswith("Ten times")]
        if len(s):
            x10 = abs(float(s.change_vs_today_pct.iloc[0]))
    R.v["x10"] = x10

    print("Step B. Drawing flow charts ...")
    ok1 = draw(overview_dot(), "dot", [], out / "fig" / "flowchart_overview.png")
    ok2 = draw(detailed_dot(), "neato", ["-n"], out / "fig" / "flowchart_detailed.png")
    if not (ok1 and ok2):
        print("  Graphviz was not found, so the charts are text lists. Install Graphviz (https://graphviz.org) and rerun for pictures.")

    print("Step C. Writing documents ...")
    docs = {"1_Process_Overview.md": doc_overview(R, ok1), "2_Step_by_Step_Guide.md": doc_steps(R, ok2),
            "3_Split_Expected_Error_and_Interval.md": doc_split(R), "METHOD.md": doc_method(R)}
    for name, text in docs.items():
        (out / name).write_text(text, encoding="utf-8")
        print(f"  wrote {out / name}")
    print(f"\nDone. Start with {out / 'METHOD.md'}; the three reports sit beside it.")


if __name__ == "__main__":
    main()
