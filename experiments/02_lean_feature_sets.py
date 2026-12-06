"""Experiment 2: do smaller feature sets score as well as the full set?

Same protocol as experiment 1: walk-forward CV 2017-2022, then one look at 2023+.
``d`` is the mean CV log-loss change against the full set, ± its standard error.

Usage: python experiments/02_lean_feature_sets.py
"""

import importlib

import numpy as np

from common import load_feature_matrix, scores
from tennis_predictor.features import FEATURE_COLUMNS
from tennis_predictor.model import fit

ablation = importlib.import_module("01_feature_ablation")
GROUPS, CV_YEARS, cv_scores = ablation.GROUPS, ablation.CV_YEARS, ablation.cv_scores

CORE = GROUPS["elo"] + GROUPS["ranking"] + GROUPS["context"] + GROUPS["age"] + GROUPS["fatigue"]
CONFIGS = {
    f"full ({len(FEATURE_COLUMNS)})": FEATURE_COLUMNS,
    "core (11)": CORE,
    "core + form_52w + serve won + return won (15)": CORE + ["diff_form_52w", "diff_first_serve_won_pct",
                                                            "diff_second_serve_won_pct", "diff_return_pts_won_pct"],
}


def main() -> None:
    features = load_feature_matrix()
    train, test = features[features["year"] <= 2022], features[features["year"] >= 2023]
    full_ll = None
    for name, columns in CONFIGS.items():
        cv_ll = np.array([s["log_loss"] for s in cv_scores(features, columns)])
        full_ll = cv_ll if full_ll is None else full_ll
        d = cv_ll - full_ll
        final = scores(test["target"].to_numpy(), fit(train, columns).predict_proba(test[columns])[:, 1])
        print(f"{name:48s} CV log loss {cv_ll.mean():.4f}  d {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f}"
              f" | 2023+ log loss {final['log_loss']:.4f} accuracy {final['accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
