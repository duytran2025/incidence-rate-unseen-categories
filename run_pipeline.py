#!/usr/bin/env python3
"""
run_pipeline.py - regenerate every result from the raw data, in order, without any prompt.

    python run_pipeline.py                       # runs steps 1-9 (roughly 10-15 minutes; step 5 is most of it)
    python run_pipeline.py --from-step 4         # rerun from step 4 onwards (earlier outputs must exist)
    python run_pipeline.py --data-dir path/to/data --work-dir path/to/new_outputs

Every step is a script in src/. Their outputs go into <work-dir>/<step folder>. The LLM prior is read from
llm_cache/llm_prior_responses.csv, so no API call is made. A log of each step is kept in logs/.
At the end predictions.csv is copied to the top level of the repository.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
F = {1: "Step_1_Cleaned_Data", 2: "Step_2_Noise_Analysis", 3: "Step_3_Feature_Engineering", 4: "Step_4_Validation_Design", 5: "Step_5_Model_Development_Selection",
     6: "Step_6_Uncertainty_Quatification_Interval_Calibration", 7: "Step_7_Fit_Prediction_Validation", 8: "Step_8_Method_Reports", 9: "Step_9_Prediction_AirCon_USA"}
TITLES = {1: "Data audit and cleaning", 2: "Noise characterisation", 3: "Feature engineering", 4: "Validation design",
          5: "Model development and selection", 6: "Uncertainty and interval calibration", 7: "Final fit and predictions",
          8: "Method write-up", 9: "Air Conditioners, Australia to United States"}


def script(n):
    for pat in (f"Step_{n}_*.py", f"step_{n}_*.py", f"step{n}_*.py"):
        hits = sorted(SRC.glob(pat))
        if hits:
            return hits[0]
    raise SystemExit(f"No script for step {n} in {SRC}")


def commands(n, W, D, a):
    t = lambda k: str(W / F[k])
    if n == 1:
        return ["--train", str(D / "incidence_dataset.csv"), "--pred", str(D / "prediction_set.csv"), "--out-dir", t(1)]
    if n == 2:
        return ["--train-clean", t(1) + "/train_clean.csv", "--out-dir", t(2)]
    if n == 3:
        return ["--train-clean", t(1) + "/train_clean.csv", "--pred-clean", t(1) + "/pred_clean.csv",
                "--weights", t(2) + "/train_noise_weights.csv", "--out-dir", t(3),
                "--llm-responses", str(ROOT / "llm_cache" / "llm_prior_responses.csv")]
    if n == 4:
        return ["--features-train", t(3) + "/features_train.csv", "--out-dir", t(4)]
    if n == 5:
        extra = ["--skip-ablation"] if a.skip_ablation else []
        return ["--features-train", t(3) + "/features_train.csv", "--fold-assignments", t(4) + "/fold_assignments.csv",
                "--out-dir", t(5), "--n-jobs", str(a.n_jobs)] + extra
    if n == 6:
        return ["--features-train", t(3) + "/features_train.csv", "--cv-predictions", t(5) + "/cv_predictions_models.csv",
                "--fold-assignments", t(4) + "/fold_assignments.csv", "--out-dir", t(6)]
    if n == 7:
        ex = D / "predictions_example.csv"
        return (["--features-train", t(3) + "/features_train.csv", "--prediction-set", str(D / "prediction_set.csv"), "--out-dir", t(7), "--no-prompt"]
                + (["--predictions-example", str(ex)] if ex.is_file() else []))
    if n == 8:
        return ["--root", str(W), "--no-prompt"]
    if n == 9:
        return ["--features-train", t(3) + "/features_train.csv", "--out-dir", t(9), "--no-prompt"]


def main():
    ap = argparse.ArgumentParser(description="Regenerate all results from the raw data")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data", help="folder with incidence_dataset.csv, prediction_set.csv, predictions_example.csv")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "outputs", help="where the step folders are written (default: outputs/)")
    ap.add_argument("--from-step", type=int, default=1)
    ap.add_argument("--to-step", type=int, default=9)
    ap.add_argument("--n-jobs", type=int, default=2, help="CPU workers for step 5 (the shipped results used 2; results do not depend on it)")
    ap.add_argument("--skip-ablation", action="store_true", help="faster step 5, but the ablation table is not regenerated")
    a = ap.parse_args()
    W, D = a.work_dir.resolve(), a.data_dir.resolve()
    for f in ("incidence_dataset.csv", "prediction_set.csv"):
        if not (D / f).is_file():
            raise SystemExit(f"Missing {D / f}. Put the template's data files in data/ or pass --data-dir.")
    if not (ROOT / "llm_cache" / "llm_prior_responses.csv").is_file():
        raise SystemExit("llm_cache/llm_prior_responses.csv is missing: the LLM prior cannot be regenerated without it.")
    (ROOT / "logs").mkdir(exist_ok=True)
    W.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for n in range(a.from_step, a.to_step + 1):
        s = script(n)
        cmd = [sys.executable, str(s)] + commands(n, W, D, a)
        print(f"[step {n}] {TITLES[n]} ...", flush=True)
        t1 = time.time()
        log = ROOT / "logs" / f"step_{n}.log"
        with open(log, "w", encoding="utf-8") as fh:
            r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, cwd=str(ROOT))
        if r.returncode != 0:
            tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
            print("\n".join("    " + l for l in tail))
            raise SystemExit(f"Step {n} failed (see {log}).")
        print(f"[step {n}] done in {time.time() - t1:.0f}s", flush=True)
    p = W / F[7] / "predictions.csv"
    if a.from_step <= 7 <= a.to_step and p.is_file():
        shutil.copy2(p, ROOT / "predictions.csv")
        print("predictions.csv copied to the top level of the repository")
    print(f"All requested steps finished in {(time.time() - t0) / 60:.1f} minutes. Outputs: {W}")


if __name__ == "__main__":
    main()
