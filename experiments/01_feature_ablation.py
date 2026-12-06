"""Experiment 1: which feature groups matter? (drop-one-group ablation)

For each configuration, walk-forward CV over test years 2017-2022 (each year trained on all
earlier years), then one confirmation look at 2023+ for the main candidates.
``d_ll`` is the change in CV log loss against the full model (positive = worse).

Note: the numbers in FINDINGS.md section 1 came from the earlier 30-feature version, which
also had home-advantage and Elo-momentum groups; those features were removed as a result.

Usage: python experiments/01_feature_ablation.py [output.csv]
"""

import sys

import numpy as np
import pandas as pd

from common import load_feature_matrix, scores
from tennis_predictor.features import FEATURE_COLUMNS
from tennis_predictor.model import fit

GROUPS = {
    "elo": ["diff_elo_overall", "diff_elo_surface"],
    "ranking": ["diff_ranking", "diff_ranking_points"],
    "serve": ["diff_ace_rate", "diff_df_rate", "diff_first_serve_pct",
              "diff_first_serve_won_pct", "diff_second_serve_won_pct"],
    "return": ["diff_return_pts_won_pct", "diff_bp_conversion_pct"],
    "form": ["diff_form_10w", "diff_form_20w", "diff_form_52w"],
    "win_rates": ["diff_career_win_rate", "diff_surface_win_rate"],
    "h2h": ["h2h_win_rate", "h2h_surface_win_rate", "h2h_level_win_rate"],
    "context": ["tourney_level_value", "best_of", "round_value"],
    "age": ["diff_age"],
    "fatigue": ["diff_days_since_last_match", "diff_matches_7d", "diff_matches_14d"],
}
assert sorted(sum(GROUPS.values(), [])) == sorted(FEATURE_COLUMNS), "GROUPS is out of sync with FEATURE_COLUMNS"
CV_YEARS = range(2017, 2023)


def cv_scores(features: pd.DataFrame, columns: list[str]) -> list[dict]:
    """Per-year scores for a column set."""
    out = []
    for year in CV_YEARS:
        train, test = features[features["year"] < year], features[features["year"] == year]
        model = fit(train, columns)
        out.append(scores(test["target"].to_numpy(), model.predict_proba(test[columns])[:, 1]))
    return out


def main() -> None:
    features = load_feature_matrix()
    full = f"full ({len(FEATURE_COLUMNS)})"
    configs = {full: FEATURE_COLUMNS}
    configs.update({f"- {g}": [c for c in FEATURE_COLUMNS if c not in cols] for g, cols in GROUPS.items()})
    configs["elo only (2)"] = GROUPS["elo"]
    configs["elo + ranking (4)"] = GROUPS["elo"] + GROUPS["ranking"]

    rows = []
    for name, columns in configs.items():
        per_year = cv_scores(features, columns)
        rows.append({"config": name, "n_features": len(columns),
                     **{f"ll_{y}": s["log_loss"] for y, s in zip(CV_YEARS, per_year)},
                     "log_loss": np.mean([s["log_loss"] for s in per_year]),
                     "accuracy": np.mean([s["accuracy"] for s in per_year])})
        print(f"{name:22s} log loss {rows[-1]['log_loss']:.4f}  accuracy {rows[-1]['accuracy']:.4f}", flush=True)

    result = pd.DataFrame(rows).set_index("config")
    year_cols = [f"ll_{y}" for y in CV_YEARS]
    deltas = result[year_cols].to_numpy() - result.loc[full, year_cols].to_numpy()
    result["d_ll"] = deltas.mean(axis=1)
    result["d_ll_se"] = deltas.std(axis=1, ddof=1) / np.sqrt(len(CV_YEARS))
    result["years_better"] = (deltas < 0).sum(axis=1)
    result.to_csv(sys.argv[1] if len(sys.argv) > 1 else "experiments/ablation.csv")
    print("\n=== Walk-forward 2017-2022 (positive d_ll = worse than the full model) ===")
    print(result[["n_features", "log_loss", "accuracy", "d_ll", "d_ll_se", "years_better"]]
          .sort_values("log_loss").round(4).to_string())

    print("\n=== Confirmation: train <= 2022, test 2023+ ===")
    train, test = features[features["year"] <= 2022], features[features["year"] >= 2023]
    for name in [full, "elo + ranking (4)", "elo only (2)"]:
        p = fit(train, configs[name]).predict_proba(test[configs[name]])[:, 1]
        s = scores(test["target"].to_numpy(), p)
        print(f"{name:22s} n={s['n']} log loss {s['log_loss']:.4f} accuracy {s['accuracy']:.4f} AUC {s['auc']:.4f}")


if __name__ == "__main__":
    main()
