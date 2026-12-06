"""Train, evaluate, tune and save the XGBoost match model.

Every training run in the project goes through ``fit``:

1. the most recent VALIDATION_FRACTION of the training rows is held back for early stopping,
2. the remaining rows get recency weights (half-life SAMPLE_WEIGHT_HALF_LIFE_YEARS), and
3. an ``XGBClassifier`` is fitted with the tuned parameters from ``models/best_params.json``.

Splits are always by time, never random, so the model never sees the future it is tested on.
"""

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render plots to files; no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from tennis_predictor.config import (BEST_PARAMS_PATH, DEFAULT_XGB_PARAMS, FEATURE_IMPORTANCE_PATH,  # noqa: E402
                                     MODEL_PATH, RANDOM_SEED, SAMPLE_WEIGHT_HALF_LIFE_YEARS, TRAIN_END_YEAR,
                                     VALIDATION_FRACTION)
from tennis_predictor.features import FEATURE_COLUMNS  # noqa: E402
from tennis_predictor.utils import recency_weights  # noqa: E402

logger = logging.getLogger(__name__)


def load_params(path: Path = BEST_PARAMS_PATH) -> dict:
    """Tuned XGBoost parameters from ``path``, or DEFAULT_XGB_PARAMS if it does not exist."""
    if Path(path).exists():
        return json.loads(Path(path).read_text())
    logger.warning("%s not found; using default XGBoost parameters", path)
    return dict(DEFAULT_XGB_PARAMS)


def temporal_split(features: pd.DataFrame, train_end_year: int = TRAIN_END_YEAR
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into (train, test): matches up to the end of ``train_end_year``, and later ones."""
    is_train = features["match_date"] <= pd.Timestamp(f"{train_end_year}-12-31")
    return features.loc[is_train], features.loc[~is_train]


def fit(train: pd.DataFrame, columns: list[str] = FEATURE_COLUMNS, weighted: bool = True,
        half_life_years: float = SAMPLE_WEIGHT_HALF_LIFE_YEARS, params: dict | None = None) -> XGBClassifier:
    """Fit the model on chronologically sorted training rows.

    Args:
        train: Rows with ``columns``, ``target`` and ``match_date``, oldest first.
        columns: Feature columns to use.
        weighted: Apply recency weights (see utils.recency_weights).
        half_life_years: Half-life of the recency weights.
        params: XGBoost parameters; defaults to ``load_params()``.

    Returns:
        The fitted classifier, early-stopped on the newest VALIDATION_FRACTION of ``train``.
    """
    n_val = max(1, int(len(train) * VALIDATION_FRACTION))
    fit_rows, val_rows = train.iloc[:-n_val], train.iloc[-n_val:]
    weights = recency_weights(fit_rows["match_date"], half_life_years) if weighted else None
    model = XGBClassifier(**(params or load_params()))
    model.fit(fit_rows[columns], fit_rows["target"], sample_weight=weights,
              eval_set=[(val_rows[columns], val_rows["target"])], verbose=False)
    logger.info("Fitted on %d rows (best iteration %s)", len(fit_rows), model.best_iteration)
    return model


def rank_baseline_accuracy(rows: pd.DataFrame) -> float:
    """Accuracy of "the better-ranked player wins", on rows where both rankings are known."""
    known = rows["diff_ranking"].notna()
    return float(((rows.loc[known, "diff_ranking"] < 0).astype(int) == rows.loc[known, "target"]).mean())


def evaluate(model: XGBClassifier, test: pd.DataFrame, columns: list[str] = FEATURE_COLUMNS) -> dict[str, float]:
    """Accuracy, log loss and AUC on ``test``, plus the ranking baseline for comparison."""
    proba = model.predict_proba(test[columns])[:, 1]
    return {
        "accuracy": accuracy_score(test["target"], proba >= 0.5),
        "log_loss": log_loss(test["target"], proba),
        "auc_roc": roc_auc_score(test["target"], proba),
        "rank_baseline_accuracy": rank_baseline_accuracy(test),
    }


def walk_forward_cv(features: pd.DataFrame, first_test_year: int, last_test_year: int,
                    half_life_years: float = SAMPLE_WEIGHT_HALF_LIFE_YEARS) -> list[dict[str, float]]:
    """For each test year, train on all earlier years and evaluate on that year.

    Returns:
        One dict per year: the ``evaluate`` metrics plus year, n_train and n_test.
    """
    results = []
    years = features["match_date"].dt.year
    for year in range(first_test_year, last_test_year + 1):
        train, test = features.loc[years < year], features.loc[years == year]
        if len(train) < 1000 or len(test) < 50:
            logger.warning("Skipping %d: %d train / %d test rows", year, len(train), len(test))
            continue
        metrics = evaluate(fit(train, half_life_years=half_life_years), test)
        results.append({"year": year, "n_train": len(train), "n_test": len(test), **metrics})
        logger.info("%d: accuracy %.4f, log loss %.4f", year, metrics["accuracy"], metrics["log_loss"])
    return results


def tune(features: pd.DataFrame, n_trials: int = 100, path: Path = BEST_PARAMS_PATH) -> dict:
    """Search XGBoost parameters with Optuna, minimising validation log loss on the training years.

    Only training-period rows (<= TRAIN_END_YEAR) are used, so the test set stays untouched.
    The best parameters are written to ``path`` and picked up by later ``fit`` calls.

    Returns:
        The best parameter set.
    """
    import optuna  # optional dependency, only needed here

    train, _ = temporal_split(features)
    n_val = max(1, int(len(train) * VALIDATION_FRACTION))
    validation = train.iloc[-n_val:]
    fixed = {"n_estimators": 1000, "eval_metric": "logloss", "early_stopping_rounds": 50,
             "random_state": RANDOM_SEED, "n_jobs": -1}

    def objective(trial: optuna.Trial) -> float:
        params = {**fixed,
                  "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                  "max_depth": trial.suggest_int("max_depth", 3, 8),
                  "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                  "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                  "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                  "gamma": trial.suggest_float("gamma", 0.0, 1.0),
                  "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
                  "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 2.0)}
        model = fit(train, params=params)
        return log_loss(validation["target"], model.predict_proba(validation[FEATURE_COLUMNS])[:, 1])

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    best = {**study.best_params, **fixed}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(best, indent=2))
    logger.info("Best validation log loss %.4f; parameters saved to %s", study.best_value, path)
    return best


def save_model(model: XGBClassifier, path: Path = MODEL_PATH) -> None:
    """Save the model in XGBoost's JSON format."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    model.save_model(path)
    logger.info("Model saved to %s", path)


def load_model(path: Path = MODEL_PATH) -> XGBClassifier:
    """Load a model saved by ``save_model``.

    Raises:
        FileNotFoundError: If there is no model at ``path``.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"No model at '{path}'. Run `python -m tennis_predictor --train` first.")
    model = XGBClassifier()
    model.load_model(path)
    return model


def save_feature_importance(model: XGBClassifier, path: Path = FEATURE_IMPORTANCE_PATH) -> None:
    """Save a horizontal bar chart of the model's feature importances."""
    importance = pd.Series(model.feature_importances_, index=model.get_booster().feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(9, max(6, 0.35 * len(importance))))
    ax.barh(importance.index, importance.to_numpy(), color="steelblue")
    ax.set_xlabel("Importance (gain)")
    ax.set_title("Feature importance")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def predict_proba(model: XGBClassifier, rows: pd.DataFrame) -> np.ndarray:
    """Player 1's win probability for each row."""
    return model.predict_proba(rows[FEATURE_COLUMNS])[:, 1]
