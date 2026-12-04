#!/usr/bin/env python3
r"""
Step 2: Noise characterisation and descriptive analysis (Tracksuit incidence take-home)
=======================================================================================

What this step answers
    A. How much of the variation in a measured incidence rate is plain sampling noise?
    B. How much extra variation is there between repeat runs of the SAME question (replicate noise)?
    C. What is the resulting noise floor, i.e. the best error any model could reach?
    D. What row weights should Step 5 use?
    E. Which wording / geography differences are associated with incidence (hints for Step 3)?

Input
    train_clean.csv   written by Step 1 (Step_1_Data_Audit_Cleaning.py)

Outputs (all CSV, plus optional PNG charts, written to the chosen output folder)
    # Sampling noise
    sampling_noise_summary.csv    respondent counts (n) and sampling error, overall and by geography
    n_vs_incidence.csv            how n relates to incidence (used to guess n for unseen categories)

    # Replicate noise
    replicate_groups.csv          one line per category-geography that was asked more than once
    replicate_noise_summary.csv   pooled replicate variance (tau^2), inflation factor, confidence range

    # Noise budget: Sampling + replicate noise, the noise floor and the floor MAE
    noise_budget.csv              sampling + replicate noise and the resulting noise floor

    # Row weights	
    train_noise_weights.csv       per-row sampling variance and inverse-variance weights for Step 5

    
    signal_by_factor.csv          mean incidence by geography, recall window, question type, ...
    signal_effects.csv            two-group contrasts with bootstrap confidence intervals
    fig_*.png                     charts (only if matplotlib is installed)

Processing steps (each one is a function below)
    1  Load the Step 1 table and keep valid rows
    2  Sampling noise
    3  Replicate noise (random-effects variance, DerSimonian-Laird)
    4  Noise budget and noise floor
    5  Row weights
    6  Descriptive analysis: signal by factor
    7  Charts
    8  Save outputs

Usage
    python Step_2_Noise_Characterisation.py
        Asks for the path of train_clean.csv, then the output folder
        (Enter = a 'Step_2_Noise_Analysis' folder next to this script).
    python Step_2_Noise_Characterisation.py --train-clean path/to/train_clean.csv --out-dir path/to/folder

Requires: pandas, numpy. Optional: scipy (p-values), matplotlib (charts).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:                                   # optional: p-values for the heterogeneity test
    from scipy.stats import chi2
except Exception:                      # pragma: no cover
    chi2 = None

# ----------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------
REQUIRED_COLS = [
    "row_id", "category_name", "geography_name", "question_text", "q_opts_clean", "n_q",
    "includes_open_likely", "n", "incidence", "logit_incidence", "sampling_var_logit",
]
DEFAULT_TRAIN_NAME = "train_clean.csv"
DEFAULT_OUT_SUBFOLDER = "Step_2_Noise_Analysis"

SEED = 42
N_BOOT = 1000                          # bootstrap repeats (resampling whole categories / groups)
MIN_TAU2 = 0.005                       # floor for tau^2 when used in weights (logit scale, SD ~0.07)
P_GRID = [0.1, 0.3, 0.5, 0.7, 0.9]     # incidence levels used in the noise budget
MAE_FACTOR = np.sqrt(2 / np.pi)        # for normal noise: MAE = 0.798 * SD | Mean Absolute Error (MAE) for zero-mean normal (Gaussian) noise 
Z80 = 1.2816                           # 80% two-sided normal multiplier
MIN_ROWS_CONTRAST = 5                  # skip contrasts with fewer rows than this in either group

WORD_TO_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
               "eight": 8, "nine": 9, "ten": 10, "twelve": 12}
WINDOW_RE = re.compile(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve)\s*(month|year)s?\b(?![- ]old)")
LAST_RE = re.compile(r"\b(?:past|last)\s+(month|year)\b")
BUCKET_ORDER = ["1 month", "2-3 months", "6 months", "12 months", "2-3 years", "5+ years", "unknown"]


# ----------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------
def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def ask_for_file(prompt: str, default: Path) -> Path:
    """Ask for a file path; blank answer uses the default if it exists."""
    while True:
        raw = input(prompt).strip().strip('"').strip("'")
        path = Path(raw).expanduser() if raw else default
        if path.is_file():
            return path
        print(f"  File not found: {path}\n  Please enter the full path to train_clean.csv (written by Step 1).")


def ask_for_output_dir() -> Path:
    default = Path(__file__).resolve().parent / DEFAULT_OUT_SUBFOLDER
    raw = input(f"Folder to save the output files (Enter = {default}): ").strip().strip('"').strip("'")
    return Path(raw).expanduser() if raw else default


def parse_window_months(question: str, options: str) -> float:
    """Recall window in months from the question (or, if absent, the options). NaN if none found."""
    for text in (question, options):
        t = str(text).lower().replace("’", "'")
        if "typical month" in t:
            return 1.0
        m = WINDOW_RE.search(t)
        if m:
            num = m.group(1)
            value = float(WORD_TO_NUM.get(num, num))
            return value * (12.0 if m.group(2) == "year" else 1.0)
        m = LAST_RE.search(t)
        if m:
            return 12.0 if m.group(1) == "year" else 1.0
    return np.nan


def window_bucket(months: float) -> str:
    if pd.isna(months):
        return "unknown"
    if months <= 1:
        return "1 month"
    if months <= 3:
        return "2-3 months"
    if months <= 6:
        return "6 months"
    if months <= 12:
        return "12 months"
    if months <= 36:
        return "2-3 years"
    return "5+ years"


# ----------------------------------------------------------------------------------------
# STEP 1: load the Step 1 table and keep valid rows
# ----------------------------------------------------------------------------------------
def load_and_prepare(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns {missing}. Run Step 1 first.")

    n_all = len(df)
    for c in ["n", "incidence", "logit_incidence", "sampling_var_logit"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    valid = df["logit_incidence"].notna() & np.isfinite(df["sampling_var_logit"]) & (df["n"] > 0)
    if (~valid).any():
        print(f"    excluded {int((~valid).sum())} rows with an invalid target or weights "
              f"(see data_quality_log.csv from Step 1)")
    df = df[valid].copy().reset_index(drop=True)

    df["includes_open_likely"] = df["includes_open_likely"].astype(str).str.lower().isin(["true", "1"])
    df["sampling_se_prob"] = np.sqrt(df["incidence"] * (1 - df["incidence"]) / df["n"])
    df["_cat"] = df["category_name"].astype(str).str.casefold().str.strip()
    df["_geo"] = df["geography_name"].astype(str).str.strip()
    print(f"    {len(df)} valid rows of {n_all}, {df['_cat'].nunique()} categories")
    return df


# ----------------------------------------------------------------------------------------
# STEP 2: sampling noise
# ----------------------------------------------------------------------------------------
def sampling_noise(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Sampling noise comes from asking a finite sample. Under simple random sampling the SD of a rate
    is sqrt(p(1-p)/n). Summarise n and that SD, and see how n relates to incidence.
    """
    def summarise(g: pd.DataFrame, label: str) -> dict:
        return {
            "group": label, "rows": len(g), "n_min": g["n"].min(), "n_p10": g["n"].quantile(0.10),
            "n_median": g["n"].median(), "n_mean": g["n"].mean(), "n_p90": g["n"].quantile(0.90),
            "n_max": g["n"].max(),
            "median_sampling_se_points": 100 * g["sampling_se_prob"].median(),
            "p90_sampling_se_points": 100 * g["sampling_se_prob"].quantile(0.90),
        }

    rows = [summarise(df, "ALL")] + [summarise(g, geo) for geo, g in df.groupby("_geo")]
    summary = pd.DataFrame(rows).round(2)

    # Relationship between n and incidence: log(n) = a + b * log(incidence).
    # Tracksuit needs about 200 qualifiers, so n tends to be larger when incidence is low.
    fits = []
    for label, g in [("ALL", df)] + [(geo, d) for geo, d in df.groupby("_geo")]:
        if len(g) < 10:
            continue
        x, y = np.log(g["incidence"]), np.log(g["n"])
        b, a = np.polyfit(x, y, 1)
        r2 = np.corrcoef(x, y)[0, 1] ** 2
        spear = g[["n", "incidence"]].corr(method="spearman").iloc[0, 1]
        fits.append({"group": label, "rows": len(g), "intercept": a, "slope": b, "r_squared": r2,
                     "spearman_n_vs_incidence": spear})
    relation = pd.DataFrame(fits).round(3)

    typical = {"n_p10": df["n"].quantile(0.10), "n_median": df["n"].median(), "n_p90": df["n"].quantile(0.90)}
    print(f"    typical n: p10 {typical['n_p10']:.0f}, median {typical['n_median']:.0f}, p90 {typical['n_p90']:.0f}")
    return summary, relation, typical


# ----------------------------------------------------------------------------------------
# STEP 3: replicate noise
# ----------------------------------------------------------------------------------------
def _components(y: np.ndarray, v: np.ndarray) -> tuple[float, int, float]:
    """Cochran Q, degrees of freedom and the scaling constant C used by DerSimonian-Laird."""
    w = 1.0 / v
    sw = w.sum()
    ybar = (w * y).sum() / sw
    q = (w * (y - ybar) ** 2).sum()
    c = sw - (w ** 2).sum() / sw
    return float(q), len(y) - 1, float(c)


def _pooled_tau2(q: np.ndarray, dof: np.ndarray, c: np.ndarray) -> float:
    return max(0.0, (q.sum() - dof.sum()) / c.sum())


def replicate_noise(df: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Replicates = the same category in the same geography asked more than once. If the wording is
    identical, differences between them beyond sampling noise are 'replicate' (survey-instance) noise:
    weighting, sample composition, field period. They do not shrink with more respondents.

    Method: random-effects model on the logit scale, y_i = mu_g + u_i + e_i, with Var(e_i) known
    (sampling variance) and Var(u_i) = tau^2 to be estimated. Pooled over groups with the
    DerSimonian-Laird moment estimator. The inflation factor is (observed spread) / (expected spread).
    """
    recs = []
    for (cat, geo), g in df.groupby(["_cat", "_geo"]):
        if len(g) < 2:
            continue
        same_text = g["question_text"].astype(str).str.strip().nunique() == 1
        same_opts = g["q_opts_clean"].astype(str).map(
            lambda s: frozenset(o.strip().lower() for o in s.split("|") if o.strip())).nunique() == 1
        y, v = g["logit_incidence"].to_numpy(), g["sampling_var_logit"].to_numpy()
        q, dof, c = _components(y, v)
        p = g["incidence"]
        recs.append({
            "category_name": g["category_name"].iloc[0], "geography_name": geo, "rows": len(g),
            "mean_incidence": p.mean(), "min_incidence": p.min(), "max_incidence": p.max(),
            "range_points": 100 * (p.max() - p.min()),
            "expected_range_points_from_sampling": 100 * Z80 * np.sqrt((g["sampling_se_prob"] ** 2).mean() * 2),
            "Q": q, "df": dof, "C": c,
            "p_value_heterogeneity": float(chi2.sf(q, dof)) if chi2 is not None else np.nan,
            "identical_wording": bool(same_text and same_opts),
        })
    groups = pd.DataFrame(recs)
    if groups.empty:
        print("    no replicate groups found: using the tau^2 floor")
        return groups, pd.DataFrame(), {"tau2": 0.0, "vif": np.nan, "n_groups": 0}

    used = groups[groups["identical_wording"]]
    groups["used_in_pooled_estimate"] = groups["identical_wording"]
    q, dof, c = used["Q"].to_numpy(), used["df"].to_numpy(), used["C"].to_numpy()
    tau2 = _pooled_tau2(q, dof, c)
    vif = q.sum() / dof.sum()                                   # observed / expected spread
    boot = np.array([_pooled_tau2(q[i], dof[i], c[i])
                     for i in (rng.integers(0, len(used), len(used)) for _ in range(N_BOOT))])
    lo80, hi80 = np.percentile(boot, [10, 90])
    lo95, hi95 = np.percentile(boot, [2.5, 97.5])
    p_het = float(chi2.sf(q.sum(), dof.sum())) if chi2 is not None else np.nan

    summary = pd.DataFrame([
        ("groups_used", len(used), "category-geography groups with identical wording and 2+ rows"),
        ("groups_excluded_wording_differs", int((~groups["identical_wording"]).sum()), "see replicate_groups.csv"),
        ("total_degrees_of_freedom", int(dof.sum()), "number of independent replicate comparisons"),
        ("Q_total", q.sum(), "Cochran Q summed over groups"),
        ("variance_inflation_factor", vif, "observed / expected variance; 1 means pure sampling noise"),
        ("heterogeneity_p_value", p_het, "small = more spread than sampling alone explains"),
        ("tau2_logit", tau2, "replicate variance on the logit scale (does not shrink with n)"),
        ("tau_logit", np.sqrt(tau2), "replicate SD on the logit scale"),
        ("tau_points_at_p50", 100 * np.sqrt(tau2) * 0.25, "approx replicate SD in percentage points at p = 0.5"),
        ("tau2_ci80_low", lo80, "bootstrap over groups"), ("tau2_ci80_high", hi80, "bootstrap over groups"),
        ("tau2_ci95_low", lo95, "bootstrap over groups"), ("tau2_ci95_high", hi95, "bootstrap over groups"),
    ], columns=["metric", "value", "note"])
    summary["value"] = summary["value"].astype(float).round(4)

    print(f"    {len(used)} groups used ({int(dof.sum())} df): tau^2 = {tau2:.4f} "
          f"(tau = {np.sqrt(tau2):.3f} logit, ~{100 * np.sqrt(tau2) * 0.25:.1f} points at p=0.5), "
          f"inflation factor = {vif:.2f}")
    if len(used) < 15:
        print("    WARNING: few replicate groups, so tau^2 is uncertain. See the bootstrap range.")
    return groups.round(4), summary, {"tau2": tau2, "vif": vif, "n_groups": len(used),
                                      "ci80": (lo80, hi80)}


# ----------------------------------------------------------------------------------------
# STEP 4: noise budget and noise floor
# ----------------------------------------------------------------------------------------
def noise_budget(tau2_used: float, typical: dict) -> pd.DataFrame:
    """
    Total noise SD = sqrt(sampling^2 + replicate^2); variances add when the sources are independent.
    Shown in percentage points for a grid of incidence levels and respondent counts.
    Floor MAE = 0.798 * total SD: the smallest average error a model could reach on a single
    new survey result even if it knew the true category rate exactly.
    """
    rows = []
    for p in P_GRID:
        for label, n in [("p10", typical["n_p10"]), ("median", typical["n_median"]), ("p90", typical["n_p90"])]:
            s_pts = 100 * np.sqrt(p * (1 - p) / n)                  # sampling SD, points
            r_pts = 100 * np.sqrt(tau2_used) * p * (1 - p)          # replicate SD, points (delta method)
            t_pts = np.hypot(s_pts, r_pts)
            rows.append({"incidence": p, "n_level": label, "n": round(n),
                         "sampling_sd_points": s_pts, "replicate_sd_points": r_pts,
                         "total_noise_sd_points": t_pts, "floor_mae_points": MAE_FACTOR * t_pts,
                         "sampling_share_of_variance": s_pts ** 2 / t_pts ** 2})
    out = pd.DataFrame(rows).round(3)
    mid = out[(out["incidence"] == 0.5) & (out["n_level"] == "median")].iloc[0]
    print(f"    at p = 0.5 and median n: sampling {mid['sampling_sd_points']:.2f} pts, replicate "
          f"{mid['replicate_sd_points']:.2f} pts, floor MAE about {mid['floor_mae_points']:.2f} pts")
    return out


# ----------------------------------------------------------------------------------------
# STEP 5: row weights for Step 5 (model fitting)
# ----------------------------------------------------------------------------------------
def row_weights(df: pd.DataFrame, tau2_used: float) -> pd.DataFrame:
    """
    weight = 1 / (sampling variance + tau^2). The non-shrinking tau^2 stops huge samples from
    dominating. 'weight_category_equal' divides by the number of rows of the category so categories
    with many rows (e.g. Charities) do not outweigh categories with one row.
    """
    out = df[["row_id", "category_name", "geography_name", "n", "incidence",
              "logit_incidence", "sampling_var_logit"]].copy()
    out["tau2_used"] = tau2_used
    out["total_var_logit"] = out["sampling_var_logit"] + tau2_used
    out["weight_inv_var"] = 1.0 / out["total_var_logit"]
    out["weight_category_equal"] = out["weight_inv_var"] / df.groupby("_cat")["_cat"].transform("size")
    ratio = out["weight_inv_var"].max() / out["weight_inv_var"].min()
    print(f"    weights range over a factor of {ratio:.1f} (plain inverse sampling variance would be "
          f"{(1 / out['sampling_var_logit']).max() / (1 / out['sampling_var_logit']).min():.0f})")
    return out.round(5)


# ----------------------------------------------------------------------------------------
# STEP 6: descriptive analysis (signal, not noise)
# ----------------------------------------------------------------------------------------
def add_factors(df: pd.DataFrame) -> pd.DataFrame:
    """Simple descriptive factors. Step 3 will rebuild and refine these as model features."""
    df = df.copy()
    df["recall_months"] = [parse_window_months(q, o) for q, o in zip(df["question_text"], df["q_opts_clean"])]
    df["recall_bucket"] = df["recall_months"].map(window_bucket)
    grocery = df["q_opts_clean"].astype(str).str.lower().str.contains("grocery shopping")
    df["question_type"] = np.where(grocery, "grocery_conditional", np.where(df["n_q"] >= 3, "multi_option", "simple"))
    name = df["category_name"].astype(str).str.lower().str.replace("’", "'")
    df["premium_luxury"] = name.str.contains(r"premium|luxury|designer")
    df["gendered"] = name.str.contains(r"\((?:female|male) only\)|\bfemale\b|\bmale\b|\bwomen'?s?\b|\bmen'?s\b")
    return df


def cluster_contrast(df: pd.DataFrame, mask_a: pd.Series, mask_b: pd.Series,
                     rng: np.random.Generator) -> dict | None:
    """
    Difference in mean logit incidence between two groups of rows, with a bootstrap interval that
    resamples whole categories (rows of one category are not independent: sibling geographies, replicates).
    """
    d = df[mask_a | mask_b]
    a, b = mask_a[d.index].to_numpy(), mask_b[d.index].to_numpy()
    if a.sum() < MIN_ROWS_CONTRAST or b.sum() < MIN_ROWS_CONTRAST:
        return None
    codes, uniq = pd.factorize(d["_cat"])
    k, y = len(uniq), d["logit_incidence"].to_numpy()
    sa = np.bincount(codes, weights=y * a, minlength=k); na = np.bincount(codes, weights=a.astype(float), minlength=k)
    sb = np.bincount(codes, weights=y * b, minlength=k); nb = np.bincount(codes, weights=b.astype(float), minlength=k)
    point = sa.sum() / na.sum() - sb.sum() / nb.sum()
    boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, k, k)
        if na[i].sum() > 0 and nb[i].sum() > 0:
            boots.append(sa[i].sum() / na[i].sum() - sb[i].sum() / nb[i].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"rows_a": int(a.sum()), "rows_b": int(b.sum()),
            "categories_a": int(((na > 0)).sum()), "categories_b": int(((nb > 0)).sum()),
            "mean_logit_a": sa.sum() / na.sum(), "mean_logit_b": sb.sum() / nb.sum(),
            "mean_incidence_a": d.loc[mask_a[d.index], "incidence"].mean(),
            "mean_incidence_b": d.loc[mask_b[d.index], "incidence"].mean(),
            "diff_logit": point, "ci95_low": lo, "ci95_high": hi,
            "diff_points": 100 * (d.loc[mask_a[d.index], "incidence"].mean() - d.loc[mask_b[d.index], "incidence"].mean()),
            "ci_excludes_zero": bool(lo > 0 or hi < 0)}


def descriptive_signal(df: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = add_factors(df)

    # 6a. Mean incidence by factor level. SE clusters on category (category means first).
    rows = []
    for factor in ["geography_name", "recall_bucket", "includes_open_likely", "question_type",
                   "premium_luxury", "gendered"]:
        for level, g in df.groupby(factor):
            cat_means = g.groupby("_cat")["logit_incidence"].mean()
            rows.append({"factor": factor, "level": level, "rows": len(g), "categories": g["_cat"].nunique(),
                         "mean_incidence": g["incidence"].mean(), "median_incidence": g["incidence"].median(),
                         "mean_logit": g["logit_incidence"].mean(), "sd_logit": g["logit_incidence"].std(),
                         "se_mean_logit_cluster": cat_means.std(ddof=1) / np.sqrt(len(cat_means)) if len(cat_means) > 1 else np.nan})
    by_factor = pd.DataFrame(rows)
    order = {b: i for i, b in enumerate(BUCKET_ORDER)}
    by_factor["_o"] = np.where(by_factor["factor"] == "recall_bucket", by_factor["level"].map(order), 0)
    by_factor = by_factor.sort_values(["factor", "_o", "level"]).drop(columns="_o").round(4)

    # 6b. Two-group contrasts (unadjusted: Step 3 tests them while controlling for the other features)
    contrasts = [
        ("includes_open_likely", "open-or-likely counts", "Yes only", df["includes_open_likely"], ~df["includes_open_likely"]),
        ("premium_luxury", "premium / luxury", "other", df["premium_luxury"], ~df["premium_luxury"]),
        ("gendered", "gender-restricted", "other", df["gendered"], ~df["gendered"]),
        ("question_type", "grocery conditional", "simple", df["question_type"] == "grocery_conditional", df["question_type"] == "simple"),
        ("question_type", "multi option", "simple", df["question_type"] == "multi_option", df["question_type"] == "simple"),
        ("recall_window", "12+ months", "3 months or less", df["recall_months"] >= 12, df["recall_months"] <= 3),
    ]
    for geo, g in df.groupby("_geo"):
        contrasts.append(("geography_name", f"{geo}", "all other geographies", df["_geo"] == geo, df["_geo"] != geo))
    rec = []
    for factor, name_a, name_b, ma, mb in contrasts:
        res = cluster_contrast(df, ma.fillna(False), mb.fillna(False), rng)
        if res:
            rec.append({"factor": factor, "group_a": name_a, "group_b": name_b, **res})
    effects = pd.DataFrame(rec).round(4)

    # 6c. Rank correlations (row level; rows are not independent, so treat as descriptive only)
    corr = []
    known = df.dropna(subset=["recall_months"])
    corr.append({"pair": "log(recall months) vs logit incidence", "rows": len(known),
                 "spearman": np.log(known["recall_months"]).corr(known["logit_incidence"], method="spearman")})
    corr.append({"pair": "log(n) vs logit incidence", "rows": len(df),
                 "spearman": np.log(df["n"]).corr(df["logit_incidence"], method="spearman")})
    corr.append({"pair": "number of qualifying options vs logit incidence", "rows": len(df),
                 "spearman": df["n_q"].corr(df["logit_incidence"], method="spearman")})
    corr = pd.DataFrame(corr).round(3)

    n_unknown = int((df["recall_bucket"] == "unknown").sum())
    print(f"    recall window parsed for {len(df) - n_unknown} of {len(df)} rows (check the 'unknown' ones by hand)")
    sig = effects[effects["ci_excludes_zero"]] if len(effects) else effects
    print(f"    {len(sig)} of {len(effects)} contrasts have a 95% interval that excludes zero (unadjusted)")
    return by_factor, effects, corr


# ----------------------------------------------------------------------------------------
# STEP 7: charts (optional)
# ----------------------------------------------------------------------------------------
def make_charts(df: pd.DataFrame, groups: pd.DataFrame, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("    matplotlib not installed: charts skipped")
        return

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(df["incidence"], bins=30, color="#7F77DD")
    ax[0].set(title="Distribution of incidence", xlabel="incidence", ylabel="rows")
    ax[1].scatter(df["n"], df["incidence"], s=10, alpha=0.5, color="#1D9E75")
    ax[1].set(xscale="log", title="Incidence vs respondents (n)", xlabel="n (log scale)", ylabel="incidence")
    fig.tight_layout(); fig.savefig(out_dir / "fig_incidence_distribution.png", dpi=150); plt.close(fig)

    if len(groups):
        used = groups[groups["identical_wording"]].sort_values("range_points", ascending=False)
        fig, ax = plt.subplots(figsize=(8, max(3, 0.28 * len(used))))
        for i, (_, g) in enumerate(used.iterrows()):
            ax.plot([g["min_incidence"], g["max_incidence"]], [i, i], color="#BA7517", lw=3, label="observed range" if i == 0 else None)
            half = g["expected_range_points_from_sampling"] / 200
            ax.plot([g["mean_incidence"] - half, g["mean_incidence"] + half], [i, i], color="#444441", lw=1, label="expected from sampling alone" if i == 0 else None)
        ax.set_yticks(range(len(used)))
        ax.set_yticklabels([f"{c} ({geo[:2]})" for c, geo in zip(used["category_name"], used["geography_name"])], fontsize=7)
        ax.set(title="Replicate groups: observed spread vs sampling-only spread", xlabel="incidence")
        ax.legend(fontsize=7); fig.tight_layout()
        fig.savefig(out_dir / "fig_replicate_spread.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Step 2: noise characterisation")
    ap.add_argument("--train-clean", type=Path, default=None, help="path to train_clean.csv from Step 1")
    ap.add_argument("--out-dir", type=Path, default=None, help="folder for the outputs (default: ask)")
    ap.add_argument("--tau2", type=float, default=None,
                    help="override the replicate variance used in the weights and noise budget")
    args = ap.parse_args(argv)

    default_in = Path(__file__).resolve().parent / "Step_1_Cleaned_Data" / DEFAULT_TRAIN_NAME
    train_path = args.train_clean or ask_for_file(
        f"Path to train_clean.csv from Step 1 (Enter = {default_in}): ", default_in)
    out_dir = args.out_dir or ask_for_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("[1] load and prepare"); df = load_and_prepare(train_path)
    print("[2] sampling noise"); samp_summary, n_relation, typical = sampling_noise(df)
    print("[3] replicate noise"); groups, rep_summary, rep = replicate_noise(df, rng)

    est = rep["tau2"]
    if args.tau2 is not None:
        tau2_used, source = args.tau2, "user override (--tau2)"
    elif est < MIN_TAU2:
        tau2_used, source = MIN_TAU2, f"floor (estimate {est:.4f} was below MIN_TAU2)"
    else:
        tau2_used, source = est, "replicate estimate"
    print(f"    tau^2 used downstream: {tau2_used:.4f} ({source})")
    used_row = pd.DataFrame([("tau2_used", round(tau2_used, 4), source)], columns=["metric", "value", "note"])
    rep_summary = pd.concat([rep_summary, used_row], ignore_index=True)

    print("[4] noise budget"); budget = noise_budget(tau2_used, typical)
    print("[5] row weights"); weights = row_weights(df, tau2_used)
    print("[6] descriptive analysis"); by_factor, effects, corr = descriptive_signal(df, rng)
    print("[7] charts"); make_charts(df, groups, out_dir)

    print("[8] save")
    samp_summary.to_csv(out_dir / "sampling_noise_summary.csv", index=False)
    n_relation.to_csv(out_dir / "n_vs_incidence.csv", index=False)
    groups.to_csv(out_dir / "replicate_groups.csv", index=False)
    rep_summary.to_csv(out_dir / "replicate_noise_summary.csv", index=False)
    budget.to_csv(out_dir / "noise_budget.csv", index=False)
    weights.to_csv(out_dir / "train_noise_weights.csv", index=False)
    by_factor.to_csv(out_dir / "signal_by_factor.csv", index=False)
    effects.to_csv(out_dir / "signal_effects.csv", index=False)
    corr.to_csv(out_dir / "signal_correlations.csv", index=False)
    print(f"    wrote outputs to {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
