#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
==============================================================================================
STEP 6 - UNCERTAINTY QUANTIFICATION AND INTERVAL CALIBRATION
Tracksuit Senior Data Scientist take-home: predict incidence for unseen category-geographies
==============================================================================================

WHY THIS STEP EXISTS
--------------------
Every prediction needs an 80% interval, and the brief checks whether it is CALIBRATED: about 80% of the
true values must fall inside, and an interval that is too wide is as bad as one that is too narrow. The
brief also asks which sources of uncertainty the interval captures and how they behave as more data
arrives. This step builds the intervals, proves they are calibrated, and explains what is inside them.

THE THREE SOURCES OF UNCERTAINTY (all on the logit scale, so variances add)
---------------------------------------------------------------------------
  1. SAMPLING noise    binomial noise from surveying a finite number of people: 1 / (n p (1-p)).
                       Shrinks with more respondents. The sample size of a new test is unknown, so a
                       TYPICAL n (the training median) is used.
  2. REPLICATE noise   extra variation between surveys of the SAME category and wording (tau^2, Step 2).
                       Does NOT shrink with more respondents. Every row gets it, so repeated
                       category-geographies in the prediction set carry it too.
  3. MODEL uncertainty how well we can predict an unseen category from its wording. Estimated from the
                       out-of-fold errors of Step 5 and made larger where the models disagree with each
                       other or the category has no close name-neighbour. Shrinks with more training
                       categories and better features.

HOW THE INTERVAL IS BUILT (split conformal on out-of-fold residuals, in logit space)
  residual         = observed logit - predicted logit (out of fold, so the model never saw the row)
  sigma(x)         = sqrt( sampling + replicate + model variance )   the "predicted difficulty" of a row
  z                = residual / sigma(x)
  lower / upper    = prediction + q_lo * sigma(x),  prediction + q_hi * sigma(x), where q_lo / q_hi are the
                     10th / 90th percentiles of z (with the standard conformal finite-sample correction)
  Bounds are then back-transformed with the inverse logit, so they always stay inside (0, 1).

THREE METHODS ARE COMPARED, then the best is chosen on a fair test
  A_constant_width      one logit half-width for every row (the simplest conformal interval)
  B_noise_scaled        width scales with sampling + replicate noise only
  C_full_decomposition  width scales with sampling + replicate + model uncertainty (model disagreement,
                        neighbour similarity, high predicted incidence, geography)

THE FAIR TEST (cross-conformal)
  For every held-out fold of the Step 4 primary scheme, the scale and quantiles are fitted on the OTHER
  folds' residuals only and then applied to the held-out categories. Coverage is therefore measured on
  categories the calibration never saw.

WHAT THE SCRIPT DOES (8 steps; each prints its purpose and what it saved)
  1. LOAD          out-of-fold predictions (Step 5), features and noise values (Steps 2-3), folds (Step 4)
  2. RESIDUALS     build one table per repeat: residual, model disagreement, neighbour similarity ...
  3. DIFFICULTY    fit the model-uncertainty term that makes the width adapt to the row
  4. CALIBRATE     compare the three methods with cross-conformal coverage; choose one
  5. CHECK         coverage overall and by geography, incidence level, recall window, sample size ...
  6. DECOMPOSE     split the interval into its three sources and show what more data would change
  7. DELIVER       calibrate on all rows; write the reusable interval function and the calibration charts
  8. REPORT        plain-English statement of what the interval represents

INPUTS
  Step_3_Feature_Engineering/features_train.csv                                              (Steps 2-3)
  Step_4_Validation_Design/fold_assignments.csv                                              (Step 4)
  Step_5_Model_Development_Selection/cv_predictions_models.csv, model_selection.csv          (Step 5)

OUTPUTS (folder "Step_6_Uncertainty_Quatification_Interval_Calibration")
  interval_function.py           the calibrated interval function (constants embedded) for Step 7
  interval_parameters.csv        the same constants as a table
  method_comparison.csv          the three methods: coverage, width, interval score at 80%
  coverage_vs_width.csv          coverage and width at nominal levels 50%-95% for every method
  coverage_by_subgroup.csv       coverage by geography, incidence level, recall window, sample size, ...
  coverage_stress_tests.csv      calibration applied to the family-cluster and geography hold-out results
  uncertainty_decomposition.csv  the three sources of uncertainty and how each behaves with more data
  uncertainty_scenarios.csv      typical interval width if n grows, or if model uncertainty falls
  oof_intervals.csv              out-of-fold intervals for every training row (chosen method)
  reliability_curve.png, coverage_vs_width.png, coverage_by_subgroup.png   calibration charts
  interval_report.txt            plain-English summary and statement of what the interval represents

HOW TO RUN
  python Step_6_Uncertainty_Interval_Calibration.py
  (asks for the paths and the output folder; Enter accepts each default)
==============================================================================================
"""
from __future__ import annotations

import argparse
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

# ----------------------------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------------------------
OUT_FOLDER_NAME = "Step_6_Uncertainty_Quatification_Interval_Calibration"   # as requested; change here if needed
LEVEL = 0.80                       # the brief asks for 80% intervals
CHECK_LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]      # nominal levels for the reliability curve
COMPETENT_TOLERANCE = 1.15         # a model counts as "competent" if its MAE <= 1.15 x the best model's
P_CLIP = 0.01                      # predictions are clipped to [0.01, 0.99] when computing binomial variance
COVERAGE_TOLERANCE = 0.03          # a method is acceptable if its coverage is within 3 points of the level
MIN_GROUP_ROWS = 30                # smaller subgroups are shown but never flagged
SCHEME_PRIMARY, SCHEME_FAMILY, SCHEME_GEO = "primary_category", "family_cluster", "geography_holdout"
NO_FOLD = "(always in training)"
METHODS = {"A_constant_width": "same logit half-width for every row",
           "B_noise_scaled": "width scales with sampling + replicate noise",
           "C_full_decomposition": "width scales with sampling + replicate + model uncertainty (disagreement, incidence level, geography)"}
STATS = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "text": "#191919", "muted": "#666666", "grid": "#efefef"}


# ----------------------------------------------------------------------------------------------
# SMALL HELPERS
# ----------------------------------------------------------------------------------------------
def banner(num: int, title: str, purpose: str) -> None:
    print("\n" + "=" * 94)
    print(f"STEP {num}: {title}\n  Purpose: {purpose}")
    print("=" * 94)


def expit(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def clean_path(raw: str) -> Path:
    return Path(raw.strip().strip('"').strip("'")).expanduser()


def ask_for_file(prompt: str, default: Path) -> Path:
    while True:
        raw = input(prompt).strip()
        path = clean_path(raw) if raw else default
        if path.is_file():
            return path
        print(f"    File not found: {path}\n    Please try again.")


def save(df: pd.DataFrame, out_dir: Path, name: str, note: str) -> None:
    df.to_csv(out_dir / name, index=False)
    print(f"    saved {name:<30} {len(df):>6} rows  - {note}")


# ==============================================================================================
# STEP 1 - LOAD
# ==============================================================================================
def load_inputs(feat_path: Path, cv_path: Path, fold_path: Path, model_arg: str | None):
    banner(1, "LOAD", "read the out-of-fold predictions, the features and noise values, and the Step 4 folds")
    feats = pd.read_csv(feat_path)
    cv = pd.read_csv(cv_path)
    folds = pd.read_csv(fold_path)
    sel_path = cv_path.parent / "model_selection.csv"
    sel = pd.read_csv(sel_path) if sel_path.is_file() else None

    if model_arg:
        rec = model_arg
    elif sel is not None and sel["recommended_final"].any():
        rec = sel.loc[sel["recommended_final"], "model"].iloc[0]
    else:
        prim = cv[cv.scheme == SCHEME_PRIMARY].assign(e=lambda d: (d.pred - d.y).abs())
        rec = prim.groupby("model")["e"].mean().idxmin()
    # "competent" models = the ones whose disagreement is informative (not the weak baselines)
    prim = cv[cv.scheme == SCHEME_PRIMARY].assign(e=lambda d: (d.pred - d.y).abs())
    mae = prim.groupby("model")["e"].mean()
    competent = [m for m in mae.index if mae[m] <= COMPETENT_TOLERANCE * mae.min() and m != "stack_ensemble"]
    tau2 = float(feats["tau2_used"].iloc[0])
    n_typ = float(feats["n"].median())
    print(f"    features_train.csv        : {len(feats)} rows")
    print(f"    cv_predictions_models.csv : {len(cv)} out-of-fold predictions, {cv['model'].nunique()} models, "
          f"schemes {sorted(cv['scheme'].unique())}")
    print(f"    recommended model (Step 5): {rec}")
    print(f"    models used to measure disagreement ({len(competent)}): {', '.join(competent)}")
    print(f"    replicate variance tau^2 (Step 2): {tau2:.4f} logit^2 (SD {math.sqrt(tau2):.3f})")
    print(f"    typical sample size n (training median): {n_typ:,.0f}")
    print("  Output of this step: the tables in memory (nothing saved yet).")
    return feats, cv, folds, rec, competent, tau2, n_typ


# ==============================================================================================
# STEP 2 - RESIDUALS
# ==============================================================================================
def build_frame(cv_s: pd.DataFrame, rec: str, competent: list[str], feats: pd.DataFrame,
                repeat: int | None) -> pd.DataFrame:
    """
    One row per training row for one scheme (and one repeat, or the average over repeats):
      pred_logit  the recommended model's out-of-fold prediction
      dis         disagreement = standard deviation of the competent models' predictions (logit)
      residual    observed logit - predicted logit
    """
    d = cv_s if repeat is None else cv_s[cv_s.repeat == repeat]
    wide = d.pivot_table(index="row_id", columns="model", values="pred_logit", aggfunc="mean")
    fr = pd.DataFrame({"pred_logit": wide[rec], "dis": wide[competent].std(axis=1, ddof=0)})
    yy = d.groupby("row_id")[["y", "y_logit"]].first()
    fr = fr.join(yy).reset_index()
    cols = ["row_id", "geography_name", "nn_top1_similarity", "sampling_var_logit", "n", "recall_months",
            "dup_group_size"]
    fr = fr.merge(feats[cols], on="row_id", how="left")
    fr["residual"] = fr["y_logit"] - fr["pred_logit"]
    fr["pred"] = expit(fr["pred_logit"])
    return fr


def make_frames(cv, folds, feats, rec, competent):
    banner(2, "RESIDUALS", "build the out-of-fold residual tables (one per repeat, and an average over repeats)")
    prim = cv[cv.scheme == SCHEME_PRIMARY]
    fold_cols = sorted([c for c in folds.columns if c.startswith("primary_r")], key=lambda c: int(c.split("_r")[-1]))
    fmap = folds.set_index("row_id")
    reps = {}
    for r, col in enumerate(fold_cols, start=1):
        fr = build_frame(prim, rec, competent, feats, r)
        fr["fold"] = fr["row_id"].map(fmap[col]).astype(int)
        reps[r] = fr
    avg = build_frame(prim, rec, competent, feats, None)
    stress = {}
    for scheme in (SCHEME_FAMILY, SCHEME_GEO):
        sub = cv[cv.scheme == scheme]
        if len(sub):
            stress[scheme] = build_frame(sub, rec, competent, feats, None)
    r0 = reps[1]["residual"]
    print(f"    primary repeats: {len(reps)} tables of {len(r0)} rows; one averaged table of {len(avg)} rows")
    print(f"    out-of-fold residuals (logit): mean {avg.residual.mean():+.3f}, SD {avg.residual.std():.3f}, "
          f"median |residual| {avg.residual.abs().median():.3f}")
    print(f"    model disagreement (logit SD): median {avg.dis.median():.3f}, 90th percentile {avg.dis.quantile(.9):.3f}")
    print("  Output of this step: residual tables in memory.")
    return reps, avg, stress


# ==============================================================================================
# STEP 3 - DIFFICULTY (the width model)
# ==============================================================================================
def variance_design(fr: pd.DataFrame, geos: list[str]) -> np.ndarray:
    """Columns of the model-variance regression: constant, disagreement^2, (1 - neighbour similarity),
    squared excess of the predicted incidence above 50%, and one 0/1 column per non-reference geography."""
    cols = [np.ones(len(fr)), fr["dis"].to_numpy() ** 2, 1.0 - fr["nn_top1_similarity"].to_numpy(),
            np.clip(fr["pred"].to_numpy() - 0.5, 0, None) ** 2]
    cols += [(fr["geography_name"].to_numpy() == g).astype(float) for g in geos]
    return np.column_stack(cols)


def fit_model_variance(calib: pd.DataFrame, tau2: float) -> dict:
    """
    Model (epistemic) variance, on the logit scale:
        V_model(x) = g0 + g1 * disagreement^2 + g2 * (1 - nearest-neighbour similarity)
                        + g3 * (max(predicted incidence - 0.5, 0))^2 + geography effect
    Why these terms: errors are larger where the competent models disagree, where a category has no close
    name-neighbour, for high predicted incidence (the logit stretches near 100%), and in some countries
    (the reference country, the one with most rows, has effect 0).
    Each residual^2 holds the model error PLUS the noise already known from Step 2:
        residual^2  ~  V_model + sampling_variance(actual n) + tau^2
    so the fitting target is  residual^2 - sampling_variance - tau^2, fitted with non-negative least squares
    (a variance can never be negative) and capped at its 99th percentile so a few extreme rows cannot dominate.
    """
    counts = calib["geography_name"].value_counts()
    geos = [g for g in counts.index[1:] if counts[g] >= MIN_GROUP_ROWS // 3]          # skip the reference and tiny groups
    t = calib["residual"] ** 2 - calib["sampling_var_logit"] - tau2
    t = np.minimum(t, np.quantile(calib["residual"] ** 2, 0.99))
    g, _ = nnls(variance_design(calib, geos), t.to_numpy())
    return {"gamma": g[:4], "geo": dict(zip(geos, g[4:])), "reference_geography": counts.index[0]}


def components(method: str, fr: pd.DataFrame, state: dict, n_typ: float, tau2: float, n=None,
               model_scale: float = 1.0):
    """The three variance components and sigma for each row, for a given method (all on the logit scale)."""
    p = np.clip(fr["pred"].to_numpy(), P_CLIP, 1 - P_CLIP)
    n_use = n_typ if n is None else n
    v_samp = np.zeros(len(fr)) if np.isinf(n_use) else 1.0 / (n_use * p * (1 - p))
    v_rep = np.full(len(fr), tau2)
    g = state.get("gamma", np.zeros(4))
    geo_eff = np.array([state.get("geo", {}).get(x, 0.0) for x in fr["geography_name"]])
    v_mod = model_scale * (g[0] + g[1] * fr["dis"].to_numpy() ** 2 + g[2] * (1 - fr["nn_top1_similarity"].to_numpy())
                           + g[3] * np.clip(fr["pred"].to_numpy() - 0.5, 0, None) ** 2 + geo_eff)
    if method == "A_constant_width":
        return np.zeros(len(fr)), np.zeros(len(fr)), np.zeros(len(fr)), np.ones(len(fr))
    if method == "B_noise_scaled":
        v_mod = np.zeros(len(fr))
    return v_samp, v_rep, v_mod, np.sqrt(v_samp + v_rep + v_mod)


def fit_state(method: str, calib: pd.DataFrame, tau2: float) -> dict:
    if method == "C_full_decomposition":
        return {"method": method, **fit_model_variance(calib, tau2)}
    return {"method": method, "gamma": np.zeros(4), "geo": {}}


# ==============================================================================================
# STEP 4 - CALIBRATE  (split conformal, then cross-conformal evaluation)
# ==============================================================================================
def conformal_quantiles(z: np.ndarray, level: float) -> tuple[float, float]:
    """
    Split-conformal quantiles of the scaled residuals z, with the finite-sample correction:
    the k-th smallest value with k = ceil((n+1) * (1 - alpha/2)) for the upper bound and
    k = floor((n+1) * alpha/2) for the lower bound, alpha = 1 - level.
    """
    alpha, n = 1 - level, len(z)
    zs = np.sort(z)
    k_hi = min(math.ceil((n + 1) * (1 - alpha / 2)), n)
    k_lo = max(math.floor((n + 1) * alpha / 2), 1)
    return float(zs[k_lo - 1]), float(zs[k_hi - 1])


def make_interval(method, state, q, fr, n_typ, tau2, n=None, model_scale=1.0):
    v_s, v_r, v_m, sig = components(method, fr, state, n_typ, tau2, n, model_scale)
    lo, hi = fr["pred_logit"].to_numpy() + q[0] * sig, fr["pred_logit"].to_numpy() + q[1] * sig
    return expit(lo), expit(hi), sig, v_s, v_r, v_m


def interval_metrics(y, lo, hi, level) -> dict:
    alpha = 1 - level
    width = hi - lo
    winkler = width + (2 / alpha) * np.clip(lo - y, 0, None) + (2 / alpha) * np.clip(y - hi, 0, None)
    return {"coverage": float(np.mean((y >= lo) & (y <= hi))), "mean_width": float(np.mean(width)),
            "interval_score": float(np.mean(winkler))}


def cross_conformal(method, reps, level, n_typ, tau2) -> pd.DataFrame:
    """
    For each repeat and each held-out fold: fit the scale and quantiles on the OTHER folds, apply to this fold.
    The calibration therefore never sees the categories it is scored on.
    """
    out = []
    for r, fr in reps.items():
        for f in sorted(fr["fold"].unique()):
            calib, test = fr[fr.fold != f], fr[fr.fold == f]
            state = fit_state(method, calib, tau2)
            sig = components(method, calib, state, n_typ, tau2)[3]
            q = conformal_quantiles(calib["residual"].to_numpy() / sig, level)
            lo, hi, sg, vs, vr, vm = make_interval(method, state, q, test, n_typ, tau2)
            t = test.copy()
            t["repeat"], t["method"], t["lower_80"], t["upper_80"] = r, method, lo, hi
            t["sigma"], t["v_sampling"], t["v_replicate"], t["v_model"] = sg, vs, vr, vm
            out.append(t)
    return pd.concat(out, ignore_index=True)


def calibrate_and_compare(reps, n_typ, tau2):
    banner(4, "CALIBRATE", "compare the three interval methods with cross-conformal coverage and pick one")
    oos = {m: cross_conformal(m, reps, LEVEL, n_typ, tau2) for m in METHODS}
    rows = []
    for m, d in oos.items():
        per = [interval_metrics(g["y"].to_numpy(), g["lower_80"].to_numpy(), g["upper_80"].to_numpy(), LEVEL)
               for _, g in d.groupby("repeat")]
        per = pd.DataFrame(per)
        rows.append({"method": m, "description": METHODS[m], "coverage_80": per["coverage"].mean(),
                     "coverage_sd_across_repeats": per["coverage"].std(), "mean_width": per["mean_width"].mean(),
                     "interval_score": per["interval_score"].mean()})
    comp = pd.DataFrame(rows)
    # CONDITIONAL calibration: how far does coverage stray from 80% in the worst large subgroup?
    sub = subgroup_coverage(oos)
    big = sub[sub["n_rows"] >= MIN_GROUP_ROWS].assign(gap=lambda d: (d["coverage_80"] - LEVEL).abs())
    gaps = big.groupby("method")["gap"].agg(["max", "mean"])
    comp["worst_subgroup_gap"] = comp["method"].map(gaps["max"])
    comp["mean_subgroup_gap"] = comp["method"].map(gaps["mean"])
    # SELECTION RULE: (1) overall coverage within tolerance; (2) among those, interval scores within 1% of the
    # best count as a tie; (3) break the tie with the smaller worst-subgroup gap (better conditional calibration).
    ok = comp[(comp["coverage_80"] - LEVEL).abs() <= COVERAGE_TOLERANCE]
    pool = ok if len(ok) else comp
    near = pool[pool["interval_score"] <= 1.01 * pool["interval_score"].min()]
    chosen = near.sort_values("worst_subgroup_gap").iloc[0]["method"]
    comp["chosen"] = comp["method"] == chosen
    comp = comp.round(4)
    print(comp[["method", "coverage_80", "mean_width", "interval_score", "worst_subgroup_gap", "chosen"]].to_string(index=False))
    print(f"  Chosen: {chosen}")
    print(f"  Rule: overall coverage within {COVERAGE_TOLERANCE:.0%} of {LEVEL:.0%}; interval scores within 1% count as a tie;")
    print("  the tie goes to the method whose worst large subgroup is closest to 80% (best conditional calibration).")
    print("  Interval score punishes width AND misses, so it prefers intervals that are narrow but still calibrated.")
    return oos, comp, chosen


# ==============================================================================================
# STEP 5 - CHECK COVERAGE
# ==============================================================================================
def subgroup_labels(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["geography"] = d["geography_name"]
    d["predicted_incidence"] = pd.cut(d["pred"], [0, 0.35, 0.65, 1.0], labels=["low (<35%)", "mid (35-65%)", "high (>65%)"])
    rm = d["recall_months"]
    d["recall_window"] = np.select([rm.isna(), rm <= 3, rm <= 12], ["not stated", "up to 3 months", "4-12 months"], "over 12 months")
    d["sample_size"] = pd.qcut(d["n"], 3, labels=["small n", "mid n", "large n"])
    d["neighbour_similarity"] = pd.qcut(d["nn_top1_similarity"], 3, labels=["low", "mid", "high"])
    d["model_disagreement"] = pd.qcut(d["dis"], 3, labels=["low", "mid", "high"])
    d["measured_more_than_once"] = np.where(d["dup_group_size"] > 1, "yes", "no")
    return d


def subgroup_coverage(oos) -> pd.DataFrame:
    dims = ["geography", "predicted_incidence", "recall_window", "sample_size", "neighbour_similarity",
            "model_disagreement", "measured_more_than_once"]
    rows = []
    for m, d in oos.items():
        d = subgroup_labels(d)
        d["inside"] = ((d["y"] >= d["lower_80"]) & (d["y"] <= d["upper_80"])).astype(float)
        d["width"] = d["upper_80"] - d["lower_80"]
        for dim in dims:
            for lev, g in d.groupby(dim, observed=True):
                n_rows = g["row_id"].nunique()
                cov = g["inside"].mean()
                se = math.sqrt(LEVEL * (1 - LEVEL) / max(n_rows, 1))
                flag = "ok" if (n_rows < MIN_GROUP_ROWS or abs(cov - LEVEL) <= 2 * se) else \
                    ("under-covers" if cov < LEVEL else "over-covers")
                rows.append({"method": m, "dimension": dim, "level": str(lev), "n_rows": n_rows, "coverage_80": cov,
                             "mean_width": g["width"].mean(), "approx_se": se, "flag": flag})
    return pd.DataFrame(rows).round(4)


def reliability(reps, n_typ, tau2) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        for lv in CHECK_LEVELS:
            d = cross_conformal(m, reps, lv, n_typ, tau2)
            rows.append({"method": m, "nominal_level": lv, **interval_metrics(d["y"].to_numpy(), d["lower_80"].to_numpy(),
                                                                              d["upper_80"].to_numpy(), lv)})
    return pd.DataFrame(rows).round(4)


def stress_tests(avg, stress, chosen, n_typ, tau2) -> pd.DataFrame:
    """Calibrate on the primary residuals, then apply to the family-cluster and geography hold-out results."""
    rows = []
    for m in METHODS:
        state = fit_state(m, avg, tau2)
        sig = components(m, avg, state, n_typ, tau2)[3]
        q = conformal_quantiles(avg["residual"].to_numpy() / sig, LEVEL)
        for scheme, fr in stress.items():
            lo, hi = make_interval(m, state, q, fr, n_typ, tau2)[:2]
            rows.append({"scheme": scheme, "method": m, "n_rows": len(fr),
                         **interval_metrics(fr["y"].to_numpy(), lo, hi, LEVEL), "chosen": m == chosen})
    return pd.DataFrame(rows).round(4)


# ==============================================================================================
# STEP 6 - DECOMPOSE
# ==============================================================================================
def decompose(avg, chosen, state, q, n_typ, tau2, feats):
    banner(6, "DECOMPOSE", "split the interval into sampling, replicate and model uncertainty; show what more data would change")
    v_s, v_r, v_m, sig = components("C_full_decomposition", avg, state, n_typ, tau2)
    p = np.clip(avg["pred"].to_numpy(), P_CLIP, 1 - P_CLIP)
    tot = v_s + v_r + v_m

    def pts(v):                      # a logit SD converted to percentage points on the probability scale
        return float(np.mean(100 * p * (1 - p) * np.sqrt(v)))
    n_lo, n_hi = feats["n"].quantile(0.1), feats["n"].quantile(0.9)
    rows = [
        {"source": "Sampling noise (binomial)", "mean_variance_logit": v_s.mean(), "share_of_total": v_s.mean() / tot.mean(),
         "typical_SD_prob_points": pts(v_s), "shrinks_with": "more respondents per test (n)",
         "note": f"at typical n = {n_typ:,.0f}; at n = {n_lo:,.0f} (small) it is {np.sqrt(n_typ / n_lo):.1f}x larger, "
                 f"at n = {n_hi:,.0f} (large) {np.sqrt(n_typ / n_hi):.1f}x of the typical SD"},
        {"source": "Replicate / wording noise (tau^2)", "mean_variance_logit": v_r.mean(), "share_of_total": v_r.mean() / tot.mean(),
         "typical_SD_prob_points": pts(v_r), "shrinks_with": "nothing (a floor)",
         "note": "differences between repeat surveys of the same category and wording (Step 2); more respondents do not remove it"},
        {"source": "Model (epistemic) uncertainty", "mean_variance_logit": v_m.mean(), "share_of_total": v_m.mean() / tot.mean(),
         "typical_SD_prob_points": pts(v_m), "shrinks_with": "more training categories and better features",
         "note": "how well wording predicts an unseen category; larger where models disagree or no close neighbour exists"},
        {"source": "TOTAL (before conformal scaling)", "mean_variance_logit": tot.mean(), "share_of_total": 1.0,
         "typical_SD_prob_points": pts(tot), "shrinks_with": "", "note": "variances add on the logit scale"}]
    dec = pd.DataFrame(rows).round(4)

    def width(n=None, ms=1.0):
        lo, hi = make_interval("C_full_decomposition", state, q, avg, n_typ, tau2, n=n, model_scale=ms)[:2]
        return float(np.mean(hi - lo))
    base = width()
    scen = [("Today: typical n, current model", width()),
            ("Twice as many respondents per test", width(n=2 * n_typ)),
            ("Ten times as many respondents per test", width(n=10 * n_typ)),
            ("Unlimited respondents (no sampling noise)", width(n=np.inf)),
            ("Model uncertainty halved (more categories / better features)", width(ms=0.5)),
            ("Model uncertainty quartered", width(ms=0.25)),
            ("Unlimited respondents AND no model uncertainty (replicate-noise floor)", width(n=np.inf, ms=0.0))]
    sc = pd.DataFrame([{"scenario": s, "mean_interval_width": w, "change_vs_today_pct": 100 * (w / base - 1)} for s, w in scen]).round(4)
    print(dec[["source", "share_of_total", "typical_SD_prob_points", "shrinks_with"]].to_string(index=False))
    print()
    print(sc.to_string(index=False))
    print("  Scenarios keep the calibration multipliers fixed, so they show direction and rough size, not exact intervals.")
    return dec, sc


# ==============================================================================================
# STEP 7 - DELIVER  (final calibration, interval function file, charts)
# ==============================================================================================
FUNCTION_TEMPLATE = '''# -*- coding: utf-8 -*-
"""
Calibrated 80% interval function (generated by Step 6 on __DATE__).  Use it in Step 7 after the final model's point
predictions exist.  Method: __METHOD__.

    from interval_function import predict_interval
    lower, upper = predict_interval(pred_logit, nn_top1_similarity, model_disagreement_sd, geography)

Inputs (arrays, one value per prediction row)
  pred_logit             the final model's prediction on the LOGIT scale
  nn_top1_similarity     the Step 3 feature of that name for the prediction rows
  model_disagreement_sd  standard deviation (logit scale) of the predictions of these models, fitted on all data:
                         __COMPETENT__
  geography              country name of each row (a country not listed in GEO_EFFECT gets effect 0)
  n                      optional respondent count; default is the typical n used in calibration
The bounds are probabilities in (0, 1).
"""
import numpy as np

METHOD = "__METHOD__"
LEVEL = __LEVEL__
N_TYPICAL = __NTYP__              # training median of base_weight_3
TAU2 = __TAU2__                   # replicate variance from Step 2 (logit^2)
GAMMA = (__G0__, __G1__, __G2__, __G3__)   # model variance: g0 + g1*disagreement^2 + g2*(1-similarity) + g3*relu(p-0.5)^2
GEO_EFFECT = __GEO__              # extra model variance for some countries (reference country = 0)
Q_LO, Q_HI = __QLO__, __QHI__     # conformal quantiles of the scaled residuals
P_CLIP = __PCLIP__


def _expit(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def predict_interval(pred_logit, nn_top1_similarity, model_disagreement_sd, geography=None, n=None):
    pred_logit = np.asarray(pred_logit, dtype=float)
    p = np.clip(_expit(pred_logit), P_CLIP, 1 - P_CLIP)
    n_use = N_TYPICAL if n is None else np.asarray(n, dtype=float)
    v_samp = 1.0 / (n_use * p * (1 - p))                                     # sampling (binomial) noise
    v_rep = TAU2                                                             # replicate noise, every row
    geo_eff = np.zeros_like(pred_logit) if geography is None else \\
        np.array([GEO_EFFECT.get(g, 0.0) for g in np.asarray(geography)], dtype=float)
    v_mod = GAMMA[0] + GAMMA[1] * np.asarray(model_disagreement_sd, dtype=float) ** 2 \\
        + GAMMA[2] * (1 - np.asarray(nn_top1_similarity, dtype=float)) \\
        + GAMMA[3] * np.clip(p - 0.5, 0, None) ** 2 + geo_eff                # model uncertainty
    if METHOD == "A_constant_width":
        sigma = np.ones_like(pred_logit)
    elif METHOD == "B_noise_scaled":
        sigma = np.sqrt(v_samp + v_rep)
    else:
        sigma = np.sqrt(v_samp + v_rep + v_mod)
    return _expit(pred_logit + Q_LO * sigma), _expit(pred_logit + Q_HI * sigma)
'''


def write_interval_function(out_dir, method, state, q, n_typ, tau2, competent) -> pd.DataFrame:
    g = state["gamma"]
    text = (FUNCTION_TEMPLATE.replace("__DATE__", datetime.now().strftime("%Y-%m-%d")).replace("__METHOD__", method)
            .replace("__COMPETENT__", ", ".join(competent)).replace("__LEVEL__", repr(LEVEL))
            .replace("__NTYP__", repr(round(n_typ, 3))).replace("__TAU2__", repr(round(tau2, 6)))
            .replace("__G0__", repr(round(float(g[0]), 6))).replace("__G1__", repr(round(float(g[1]), 6)))
            .replace("__G2__", repr(round(float(g[2]), 6))).replace("__G3__", repr(round(float(g[3]), 6)))
            .replace("__GEO__", repr({k: round(float(v), 6) for k, v in state["geo"].items()})).replace("__QLO__", repr(round(q[0], 6)))
            .replace("__QHI__", repr(round(q[1], 6))).replace("__PCLIP__", repr(P_CLIP)))
    (out_dir / "interval_function.py").write_text(text, encoding="utf-8")
    params = pd.DataFrame([
        ("method", method, "chosen interval method"), ("level", LEVEL, "nominal coverage"),
        ("n_typical", round(n_typ, 3), "typical respondent count used for the sampling variance"),
        ("tau2_replicate", round(tau2, 6), "replicate variance from Step 2 (logit^2)"),
        ("gamma0_intercept", round(float(g[0]), 6), "model variance: constant"),
        ("gamma1_disagreement_sq", round(float(g[1]), 6), "model variance: per unit of disagreement^2"),
        ("gamma2_one_minus_similarity", round(float(g[2]), 6), "model variance: per unit of (1 - nn similarity)"),
        ("gamma3_high_predicted_incidence", round(float(g[3]), 6), "model variance: per unit of max(p - 0.5, 0)^2"),
        *[(f"geography_effect_{k}", round(float(v), 6), f"extra model variance for {k} (reference: {state.get('reference_geography', '')})")
          for k, v in state["geo"].items()],
        ("q_lo", round(q[0], 6), "10th percentile of scaled residuals (conformal)"),
        ("q_hi", round(q[1], 6), "90th percentile of scaled residuals (conformal)"),
        ("competent_models", ";".join(competent), "models whose spread is the disagreement measure")],
        columns=["parameter", "value", "meaning"])
    # self-test: the generated file must reproduce the in-memory intervals
    ns: dict = {}
    exec(compile(text, "interval_function.py", "exec"), ns)
    return params, ns["predict_interval"]


def make_charts(out_dir, rel, sub, chosen) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("    matplotlib not available - charts skipped")
        return []
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": STATS["muted"], "axes.labelcolor": STATS["text"],
                         "xtick.color": STATS["muted"], "ytick.color": STATS["muted"], "text.color": STATS["text"],
                         "axes.spines.top": False, "axes.spines.right": False})
    col = {"A_constant_width": STATS["orange"], "B_noise_scaled": STATS["aqua"], "C_full_decomposition": STATS["blue"]}
    mark = {"A_constant_width": "s", "B_noise_scaled": "^", "C_full_decomposition": "o"}
    names = []

    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.plot([0.45, 1], [0.45, 1], color=STATS["muted"], lw=1, ls="--")
    for m, g in rel.groupby("method"):
        ax.plot(g["nominal_level"], g["coverage"], marker=mark[m], color=col[m], lw=2, ms=6, label=m)
    ax.set(xlabel="Nominal level (what the interval claims)", ylabel="Observed coverage on held-out categories",
           title="Reliability: do the intervals cover as often as they claim?")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(color=STATS["grid"], lw=0.8)
    fig.tight_layout(); fig.savefig(out_dir / "reliability_curve.png", dpi=150); plt.close(fig); names.append("reliability_curve.png")

    fig, ax = plt.subplots(figsize=(6.4, 5))
    for m, g in rel.groupby("method"):
        ax.plot(g["coverage"], g["mean_width"], marker=mark[m], color=col[m], lw=2, ms=6, label=m)
    ax.set(xlabel="Observed coverage", ylabel="Mean interval width (probability scale)",
           title="Coverage vs width: lower is better at the same coverage")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(color=STATS["grid"], lw=0.8)
    fig.tight_layout(); fig.savefig(out_dir / "coverage_vs_width.png", dpi=150); plt.close(fig); names.append("coverage_vs_width.png")

    s = sub[sub.method == chosen].copy()
    s["label"] = s["dimension"].str.replace("_", " ") + ": " + s["level"]
    s = s.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, max(4.5, 0.26 * len(s) + 1.2)))
    ax.axvline(LEVEL, color=STATS["muted"], lw=1, ls="--")
    ax.errorbar(s["coverage_80"], range(len(s)), xerr=2 * s["approx_se"], fmt="o", color=STATS["blue"], ecolor=STATS["blue"],
                elinewidth=1, ms=5, alpha=0.9)
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels([f"{l} (n={n})" for l, n in zip(s["label"], s["n_rows"])], fontsize=8)
    ax.set(xlabel=f"Coverage of the {int(LEVEL * 100)}% interval (bars = about 2 standard errors)",
           title=f"Coverage by subgroup ({chosen})")
    ax.set_xlim(0.5, 1.0)
    ax.grid(axis="x", color=STATS["grid"], lw=0.8)
    fig.tight_layout(); fig.savefig(out_dir / "coverage_by_subgroup.png", dpi=150); plt.close(fig); names.append("coverage_by_subgroup.png")
    return names


# ==============================================================================================
# STEP 8 - REPORT
# ==============================================================================================
def write_report(out_dir, comp, chosen, rel, sub, stress, dec, scen, n_typ, tau2, rec, state, q):
    c = comp[comp.method == chosen].iloc[0]
    a = comp[comp.method == "A_constant_width"].iloc[0]
    under = sub[(sub.method == chosen) & (sub.flag != "ok")]
    L = ["STEP 6 - UNCERTAINTY AND INTERVAL CALIBRATION: REPORT", "=" * 64,
         f"Generated {datetime.now():%Y-%m-%d %H:%M}.  Point model: {rec}.", "",
         "1. WHAT THE INTERVAL REPRESENTS",
         "   It is an 80% prediction interval for the incidence a NEW real survey of this category-geography would",
         "   return, at a typical sample size. It combines three sources of uncertainty:",
         f"     - sampling noise  (shrinks with more respondents; at typical n = {n_typ:,.0f}),",
         f"     - replicate / wording noise (tau^2 = {tau2:.3f} on the logit scale; does NOT shrink with more respondents),",
         "     - model uncertainty (how well wording predicts an unseen category; shrinks with more categories and better features).",
         "   It does NOT describe uncertainty about the long-run true population rate of the category.",
         "   Repeated category-geographies each carry the replicate noise, so their intervals are appropriately wide.", "",
         "2. HOW IT WAS CALIBRATED",
         "   Split conformal on out-of-fold residuals in logit space, scaled by a predicted-difficulty term, then",
         "   back-transformed so the bounds stay inside (0, 1). Coverage was measured with cross-conformal folds from",
         "   Step 4: the calibration never saw the categories it was scored on.", "",
         "3. RESULT (primary scheme)",
         f"   Chosen method: {chosen}",
         f"   Coverage {c.coverage_80:.3f} (target {LEVEL:.2f}); mean width {c.mean_width:.3f}; interval score {c.interval_score:.3f}.",
         f"   Simplest alternative (one constant width): coverage {a.coverage_80:.3f}, width {a.mean_width:.3f}, score {a.interval_score:.3f}.",
         "   H6 from Step 4 (coverage about 80%): " + ("SUPPORTED" if abs(c.coverage_80 - LEVEL) <= 0.03 else "NOT MET"), ""]
    st = stress[(stress.method == chosen)]
    L.append("4. STRESS TESTS (calibration fitted on the primary residuals, applied to other schemes)")
    for _, r in st.iterrows():
        L.append(f"   {r.scheme:<18} coverage {r.coverage:.3f}   width {r.mean_width:.3f}   ({int(r.n_rows)} rows)")
    L += ["", "5. WHERE COVERAGE IS OFF (subgroups with 30+ rows and coverage more than about 2 standard errors from 80%)"]
    if len(under):
        for _, r in under.iterrows():
            L.append(f"   {r.dimension} = {r.level}: coverage {r.coverage_80:.3f} on {int(r.n_rows)} rows  ({r.flag})")
        L.append("   Sample size is a known weak spot: a new test's n is unknown, so the interval uses a typical n.")
    else:
        L.append("   None flagged.")
    L += ["", "6. WHAT MORE DATA WOULD CHANGE (mean interval width)"]
    for _, r in scen.iterrows():
        L.append(f"   {r.scenario:<70} {r.mean_interval_width:.3f}  ({r.change_vs_today_pct:+.0f}%)")
    L += ["", "7. NEXT STEP",
          "   Step 7 refits the chosen model on all rows, computes each prediction row's model disagreement and calls",
          "   predict_interval() from interval_function.py (constants embedded) to get lower_80 and upper_80.",
          "   Reliability, coverage-vs-width and subgroup charts are saved as PNG files."]
    (out_dir / "interval_report.txt").write_text("\n".join(L), encoding="utf-8")
    print("    saved interval_report.txt           - plain-English summary")


# ==============================================================================================
# MAIN
# ==============================================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Step 6 - uncertainty quantification and interval calibration")
    ap.add_argument("--features-train", type=Path, default=None)
    ap.add_argument("--cv-predictions", type=Path, default=None)
    ap.add_argument("--fold-assignments", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--model", type=str, default=None, help="point model to calibrate (default: Step 5's recommendation)")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    print("STEP 6 - UNCERTAINTY QUANTIFICATION AND INTERVAL CALIBRATION")
    default_feat = here / "Step_3_Feature_Engineering" / "features_train.csv"
    feat_path = args.features_train or ask_for_file(f"Path to features_train.csv from Step 3 (Enter = {default_feat}): ", default_feat)
    base_dir = feat_path.resolve().parent.parent
    default_cv = base_dir / "Step_5_Model_Development_Selection" / "cv_predictions_models.csv"
    cv_path = args.cv_predictions or ask_for_file(f"Path to cv_predictions_models.csv from Step 5 (Enter = {default_cv}): ", default_cv)
    default_fold = base_dir / "Step_4_Validation_Design" / "fold_assignments.csv"
    fold_path = args.fold_assignments or ask_for_file(f"Path to fold_assignments.csv from Step 4 (Enter = {default_fold}): ", default_fold)
    default_out = base_dir / OUT_FOLDER_NAME
    if args.out_dir:
        out_dir = args.out_dir
    else:
        raw = input(f"Folder to save the output files (Enter = {default_out}): ").strip()
        out_dir = clean_path(raw) if raw else default_out
    out_dir.mkdir(parents=True, exist_ok=True)

    feats, cv, folds, rec, competent, tau2, n_typ = load_inputs(feat_path, cv_path, fold_path, args.model)   # Step 1
    reps, avg, stress = make_frames(cv, folds, feats, rec, competent)                                        # Step 2

    banner(3, "DIFFICULTY", "fit the model-uncertainty term so the interval is wider where the models are less reliable")
    fv = fit_model_variance(avg, tau2)
    g = fv["gamma"]
    print(f"    V_model(x) = {g[0]:.4f} + {g[1]:.4f} x disagreement^2 + {g[2]:.4f} x (1 - neighbour similarity)"
          f" + {g[3]:.4f} x max(p - 0.5, 0)^2 + geography effect")
    print("    geography effects (extra logit variance vs " + fv["reference_geography"] + "): "
          + ", ".join(f"{k} {v:.3f}" for k, v in fv["geo"].items()))
    resid_var = float((avg["residual"] ** 2).mean())
    noise_var = float((avg["sampling_var_logit"] + tau2).mean())
    print(f"    mean residual^2 = {resid_var:.4f}; of which known noise (sampling + tau^2) = {noise_var:.4f}; "
          f"remainder available to the model term = {max(resid_var - noise_var, 0):.4f}")
    print("  Output of this step: the three coefficients (saved at Step 7 in interval_parameters.csv).")

    oos, comp, chosen = calibrate_and_compare(reps, n_typ, tau2)                                             # Step 4
    save(comp, out_dir, "method_comparison.csv", "three methods: coverage, width, interval score")
    oof = oos[chosen][["repeat", "fold", "row_id", "geography_name", "y", "pred", "lower_80", "upper_80", "sigma",
                       "v_sampling", "v_replicate", "v_model", "dis", "nn_top1_similarity"]].round(5)
    save(oof, out_dir, "oof_intervals.csv", f"out-of-fold intervals ({chosen})")

    banner(5, "CHECK", "coverage overall, by subgroup, at other nominal levels, and on the stress-test schemes")
    sub = subgroup_coverage(oos)
    save(sub, out_dir, "coverage_by_subgroup.csv", "geography, incidence level, recall window, sample size ...")
    rel = reliability(reps, n_typ, tau2)
    save(rel, out_dir, "coverage_vs_width.csv", "coverage and width at 50%-95% nominal levels")
    stt = stress_tests(avg, stress, chosen, n_typ, tau2)
    save(stt, out_dir, "coverage_stress_tests.csv", "calibration applied to family-cluster and geography results")
    print(sub[(sub.method == chosen) & (sub.flag != "ok")][["dimension", "level", "n_rows", "coverage_80", "flag"]]
          .to_string(index=False) or "    (no subgroup flagged)")
    print("  Reading this: 'under-covers' = the 80% interval caught fewer than 80% in that subgroup (beyond chance).")
    print("  Stress tests (chosen method):")
    print(stt[stt.chosen][["scheme", "n_rows", "coverage", "mean_width"]].to_string(index=False))

    # final calibration on ALL rows (needed by Steps 6 and 7)
    state = fit_state(chosen, avg, tau2)
    sig = components(chosen, avg, state, n_typ, tau2)[3]
    q = conformal_quantiles(avg["residual"].to_numpy() / sig, LEVEL)
    # the decomposition always uses the full three-part model (it is the one that has all three sources)
    state_c = fit_state("C_full_decomposition", avg, tau2)
    sig_c = components("C_full_decomposition", avg, state_c, n_typ, tau2)[3]
    q_c = conformal_quantiles(avg["residual"].to_numpy() / sig_c, LEVEL)
    dec, scen = decompose(avg, chosen, state_c, q_c, n_typ, tau2, feats)
    save(dec, out_dir, "uncertainty_decomposition.csv", "three sources and how each behaves with more data")
    save(scen, out_dir, "uncertainty_scenarios.csv", "interval width under what-if scenarios")

    banner(7, "DELIVER", "calibrate on all rows, write the reusable interval function, draw the calibration charts")
    params, fn = write_interval_function(out_dir, chosen, state, q, n_typ, tau2, competent)
    lo_chk, hi_chk = fn(avg["pred_logit"].to_numpy(), avg["nn_top1_similarity"].to_numpy(), avg["dis"].to_numpy(),
                        avg["geography_name"].to_numpy())
    lo_ref, hi_ref = make_interval(chosen, state, q, avg, n_typ, tau2)[:2]
    ok = np.allclose(lo_chk, lo_ref) and np.allclose(hi_chk, hi_ref)
    print(f"    interval_function.py written; self-test against the in-memory intervals: {'PASSED' if ok else 'FAILED'}")
    assert ok, "generated interval function does not reproduce the calibrated intervals"
    save(params, out_dir, "interval_parameters.csv", "constants of the interval function")
    m_in = interval_metrics(avg["y"].to_numpy(), lo_ref, hi_ref, LEVEL)
    print(f"    in-sample coverage with the final constants: {m_in['coverage']:.3f} (an optimistic check; the honest figure is "
          f"the cross-conformal coverage above)")
    for name in make_charts(out_dir, rel, sub, chosen):
        print(f"    saved {name}")

    banner(8, "REPORT", "plain-English statement of what the interval represents and how well it is calibrated")
    write_report(out_dir, comp, chosen, rel, sub, stt, dec, scen, n_typ, tau2, rec, state, q)

    print("\n" + "=" * 94)
    print(f"DONE. Files written to: {out_dir}")
    print(f"  Chosen interval method: {chosen}. Start with interval_report.txt, then method_comparison.csv and the PNG charts.")
    print("  Step 7 applies interval_function.py to the final model's predictions to produce predictions.csv.")
    print("=" * 94)


if __name__ == "__main__":
    main()
