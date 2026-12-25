"""Tabular ML models: Logistic Regression baseline and XGBoost."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_logreg_pipeline(random_seed: int = 42, c: float = 1.0):
    """Build a standardized, class-weighted Logistic Regression baseline."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_seed,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def fit_xgboost_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    random_seed: int = 42,
):
    """Train XGBoost classifier with imbalance weighting and validation PR-AUC early stopping."""
    from xgboost import XGBClassifier

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    scale_pos_weight = float(n_neg / max(1, n_pos))

    model = XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.5,
        reg_lambda=2.0,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=40,
        random_state=random_seed,
        n_jobs=4,
        tree_method="hist",
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model
