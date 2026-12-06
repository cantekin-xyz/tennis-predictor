"""ATP tour and Challenger match predictor (XGBoost) with market-comparison tooling.

Module map, in the order data flows through it:

    data           download and load TennisMyLife match results
    elo            dynamic Elo ratings
    features       pre-match features (shared by training and prediction)
    feature_cache  SQLite cache of the feature matrix
    model          training, evaluation, cross-validation, tuning
    predict        predictions for future matches
    odds           bookmaker odds for the market experiments
    polymarket     read-only Polymarket client, storage, recorder and quoting simulator
    cli            command-line interface (``python -m tennis_predictor``)
"""

__version__ = "1.0.0"
