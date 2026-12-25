"""Model explainability via SHAP (XGBoost) and linear contributions (LogReg)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_shap_global_importance(
    model: Any,
    X_sample: pd.DataFrame,
    *,
    top_k: int = 15,
) -> list[dict[str, float | str]]:
    """Return top-k features ranked by mean absolute SHAP value."""
    import shap

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]
    return [
        {"feature": str(X_sample.columns[idx]), "mean_abs_shap": round(float(mean_abs[idx]), 5)}
        for idx in order
    ]


def explain_single_prediction(
    model: Any,
    x_row: pd.DataFrame,
    *,
    top_k: int = 5,
) -> list[dict[str, float | str]]:
    """Generate top-k local reason codes for a single transaction."""
    feature_names = list(x_row.columns)

    # Fast path for linear pipeline (StandardScaler + LogisticRegression)
    if hasattr(model, "named_steps") and "clf" in model.named_steps:
        scaler = model.named_steps["scaler"]
        clf = model.named_steps["clf"]
        x_scaled = scaler.transform(x_row)[0]
        contrib = x_scaled * clf.coef_[0]
        order = np.argsort(np.abs(contrib))[::-1][:top_k]
        return [
            {
                "feature": feature_names[i],
                "value": round(float(x_row.iloc[0, i]), 4),
                "contribution": round(float(contrib[i]), 5),
                "direction": "increases_risk" if contrib[i] >= 0 else "decreases_risk",
            }
            for i in order
        ]

    # Tree models: SHAP TreeExplainer
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(x_row)
        if isinstance(sv, list):
            sv = sv[-1]
        contrib = np.asarray(sv[0], dtype=np.float64)
        order = np.argsort(np.abs(contrib))[::-1][:top_k]
        return [
            {
                "feature": feature_names[i],
                "value": round(float(x_row.iloc[0, i]), 4),
                "contribution": round(float(contrib[i]), 5),
                "direction": "increases_risk" if contrib[i] >= 0 else "decreases_risk",
            }
            for i in order
        ]
    except Exception:
        # Lightweight fallback if shap is unavailable in a minimal serving container
        if hasattr(model, "feature_importances_"):
            imp = np.asarray(model.feature_importances_, dtype=np.float64)
            order = np.argsort(imp)[::-1][:top_k]
            return [
                {
                    "feature": feature_names[i],
                    "value": round(float(x_row.iloc[0, i]), 4),
                    "contribution": round(float(imp[i]), 5),
                    "direction": "model_importance",
                }
                for i in order
            ]
        return []
