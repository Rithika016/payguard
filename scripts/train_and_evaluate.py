"""End-to-end reproducible PayGuard training, ablation, evaluation, and reporting script.

Runs:
1. Deterministic synthetic transaction generation (with coordinated fraud rings + hard negatives)
2. Strict chronological temporal split with embargo gap (no random K-fold leakage)
3. Online causal feature extraction (base -> tabular+velocity -> tabular+velocity+graph)
4. Model comparison & ablation matrix:
   - Logistic Regression (base)
   - Logistic Regression (tabular + velocity)
   - Logistic Regression (tabular + velocity + graph)
   - XGBoost (tabular + velocity)
   - XGBoost (tabular + velocity + graph)
   - XGBoost (tabular + velocity + graph, isotonic calibrated on val)
   - GraphSAGE GNN (PyTorch Geometric, executed when torch + torch_geometric are installed)
5. Slice evaluation on coordinated fraud vs isolated ATO
6. Global SHAP feature importance + structured error analysis
7. Artifact registration into LocalModelRegistry + optional MLflow logging
8. Writes reproducible `reports/evaluation_report.json` and `reports/REPORT.md`
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Allow running directly via `python scripts/train_and_evaluate.py`
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np

from payguard.config import get_settings
from payguard.data.generator import GeneratorConfig, generate_transactions
from payguard.data.split import assert_no_temporal_leakage, temporal_split
from payguard.evaluation.error_analysis import run_error_analysis
from payguard.evaluation.explainability import compute_shap_global_importance
from payguard.evaluation.metrics import (
    benchmark_latency_ms,
    calibrate_isotonic,
    compute_classification_metrics,
    select_best_f1_threshold,
)
from payguard.evaluation.tracking import log_experiment_run
from payguard.features.pipeline import CausalFeatureExtractor, get_feature_columns
from payguard.models.registry import LocalModelRegistry
from payguard.models.tabular import build_logreg_pipeline, fit_xgboost_model


def _require_package(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except Exception:
        return False


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# PayGuard Evaluation Report",
        "",
        f"Generated at: `{report['generated_at']}`  ",
        f"Seed: `{report['config']['seed']}` | Total transactions: `{report['dataset']['total_rows']}` | Fraud rate: `{report['dataset']['fraud_rate_pct']:.3f}%`",
        "",
        "## Temporal Split (Zero Leakage)",
        "",
        "| Partition | Rows | Fraud Count | Fraud Rate |",
        "|---|---:|---:|---:|",
    ]
    for name in ("train", "val", "test"):
        p = report["dataset"]["splits"][name]
        lines.append(f"| `{name}` | {p['rows']} | {p['fraud_count']} | {p['fraud_rate_pct']:.3f}% |")

    lines.extend(
        [
            "",
            "## Model Comparison & Ablation Matrix (Test Set)",
            "",
            "| Model | Feature Set | PR-AUC | ROC-AUC | Precision | Recall | Coord. Fraud Recall | FPs | Recall@1%FPR | ECE | Single p95 (ms) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for m in report["models"]:
        tm = m["test_metrics"]
        coord = tm.get("slice_recalls", {}).get("coordinated_fraud_recall", "n/a")
        coord_str = f"{coord:.4f}" if isinstance(coord, float) else str(coord)
        lat = m["latency"].get("single_p95_ms", "n/a")
        lat_str = f"{lat:.3f}" if isinstance(lat, float) else str(lat)
        lines.append(
            f"| `{m['name']}` | `{m['feature_set']}` | {tm['pr_auc']:.4f} | {tm['roc_auc']:.4f} | "
            f"{tm['precision']:.4f} | {tm['recall']:.4f} | {coord_str} | {tm['false_positives']} | "
            f"{tm['recall_at_1pct_fpr']:.4f} | {tm['ece']:.4f} | {lat_str} |"
        )

    if report.get("skipped_models"):
        lines.extend(["", "## Skipped Models", ""])
        for item in report["skipped_models"]:
            lines.append(f"- `{item['name']}`: {item['reason']}")

    if report.get("top_shap_features"):
        lines.extend(["", "## Top Global SHAP Features (XGBoost + Graph)", "", "| Rank | Feature | Mean |SHAP| |", "|---:|---|---:|"])
        for idx, feat in enumerate(report["top_shap_features"], start=1):
            lines.append(f"| {idx} | `{feat['feature']}` | {feat['mean_abs_shap']:.5f} |")

    if report.get("error_analysis"):
        ea = report["error_analysis"]
        fp = ea["false_positives"]
        fn = ea["false_negatives"]
        lines.extend(
            [
                "",
                "## Error Analysis (Best Registered Model)",
                "",
                f"- **False Positives**: `{fp['count']}` (high amount >500: `{fp['high_amount_gt_500']}`, shared device: `{fp['shared_device_prior']}`, cold-start sender: `{fp['cold_start_sender']}`)",
                f"- **False Negatives**: `{fn['count']}` | By pattern: `{fn['by_fraud_pattern']}` | Mean prob: `{fn['mean_predicted_prob']}`",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate PayGuard models.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--version", type=str, default="v1.0.0")
    parser.add_argument("--skip-gnn", action="store_true")
    parser.add_argument("--skip-shap", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    artifacts_dir = settings.artifacts_dir
    reports_dir = settings.reports_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data generation & temporal split
    gen_cfg = GeneratorConfig(seed=args.seed, n_days=args.days)
    df = generate_transactions(gen_cfg)
    split = temporal_split(df, train_frac=0.65, val_frac=0.15, gap_hours=2.0)
    assert_no_temporal_leakage(split)

    # 2. Causal online feature extraction (single forward stream — zero leakage)
    extractor = CausalFeatureExtractor()
    X_train_all = extractor.transform_stream(split.train, commit_state=True)
    X_val_all = extractor.transform_stream(split.val, commit_state=True)
    X_test_all = extractor.transform_stream(split.test, commit_state=True)

    y_train = split.train["is_fraud"].to_numpy(dtype=np.int64)
    y_val = split.val["is_fraud"].to_numpy(dtype=np.int64)
    y_test = split.test["is_fraud"].to_numpy(dtype=np.int64)

    dataset_summary = {
        "total_rows": int(len(df)),
        "fraud_count": int(df["is_fraud"].sum()),
        "fraud_rate_pct": float(df["is_fraud"].mean() * 100.0),
        "pattern_counts": df["fraud_pattern"].value_counts().to_dict(),
        "splits": {
            "train": {
                "rows": int(len(split.train)),
                "fraud_count": int(y_train.sum()),
                "fraud_rate_pct": float(y_train.mean() * 100.0),
            },
            "val": {
                "rows": int(len(split.val)),
                "fraud_count": int(y_val.sum()),
                "fraud_rate_pct": float(y_val.mean() * 100.0),
            },
            "test": {
                "rows": int(len(split.test)),
                "fraud_count": int(y_test.sum()),
                "fraud_rate_pct": float(y_test.mean() * 100.0),
            },
        },
    }

    has_sklearn = _require_package("sklearn")
    has_xgb = _require_package("xgboost")
    has_torch = _require_package("torch")
    has_pyg = has_torch and _require_package("torch_geometric")
    has_shap = _require_package("shap")

    if not has_sklearn:
        raise RuntimeError(
            "scikit-learn is required to run training. Install dependencies with `pip install -r requirements.txt`."
        )

    registry = LocalModelRegistry(artifacts_dir)
    model_results: list[dict[str, Any]] = []
    skipped_models: list[dict[str, str]] = []

    best_xgb_model = None
    best_xgb_cols: list[str] = []
    best_xgb_probs = None
    best_xgb_thr = 0.5

    def evaluate_and_record(
        name: str,
        feature_set: str,
        val_probs: np.ndarray,
        test_probs: np.ndarray,
        latency: dict[str, float],
        *,
        model_obj: Any | None = None,
        cols: list[str] | None = None,
    ) -> dict[str, Any]:
        thr = select_best_f1_threshold(y_val, val_probs)
        val_m = compute_classification_metrics(y_val, val_probs, threshold=thr, fraud_patterns=split.val["fraud_pattern"])
        test_m = compute_classification_metrics(y_test, test_probs, threshold=thr, fraud_patterns=split.test["fraud_pattern"])

        log_experiment_run(
            settings.mlflow_tracking_uri,
            "payguard-fraud-detection",
            run_name=f"{name}_{args.version}",
            params={"model": name, "feature_set": feature_set, "seed": args.seed, "version": args.version},
            metrics={
                "val_pr_auc": val_m["pr_auc"],
                "test_pr_auc": test_m["pr_auc"],
                "test_precision": test_m["precision"],
                "test_recall": test_m["recall"],
                "test_ece": test_m["ece"],
                "test_false_positives": test_m["false_positives"],
            },
        )

        if model_obj is not None and cols is not None:
            registry.save_model(
                model_obj,
                model_name=name,
                version=args.version,
                feature_set=feature_set,
                feature_columns=cols,
                decision_threshold=thr,
                val_pr_auc=val_m["pr_auc"],
                test_pr_auc=test_m["pr_auc"],
            )

        record = {
            "name": name,
            "feature_set": feature_set,
            "val_metrics": val_m,
            "test_metrics": test_m,
            "latency": latency,
        }
        model_results.append(record)
        return record

    # 3. Logistic Regression Ablations
    for fset in ("base", "tabular_velocity", "tabular_velocity_graph"):
        cols = get_feature_columns(fset)  # type: ignore[arg-type]
        lr_model = build_logreg_pipeline(random_seed=args.seed)
        lr_model.fit(X_train_all[cols], y_train)
        vp = lr_model.predict_proba(X_val_all[cols])[:, 1]
        tp = lr_model.predict_proba(X_test_all[cols])[:, 1]
        lat = benchmark_latency_ms(lambda X: lr_model.predict_proba(X)[:, 1], X_test_all[cols])
        evaluate_and_record(f"logreg_{fset}", fset, vp, tp, lat, model_obj=lr_model, cols=cols)

    # 4. XGBoost Ablations
    if has_xgb:
        for fset in ("tabular_velocity", "tabular_velocity_graph"):
            cols = get_feature_columns(fset)  # type: ignore[arg-type]
            xgb_model = fit_xgboost_model(X_train_all[cols], y_train, X_val_all[cols], y_val, random_seed=args.seed)
            vp = xgb_model.predict_proba(X_val_all[cols])[:, 1]
            tp = xgb_model.predict_proba(X_test_all[cols])[:, 1]
            lat = benchmark_latency_ms(lambda X: xgb_model.predict_proba(X)[:, 1], X_test_all[cols])
            rec = evaluate_and_record(f"xgb_{fset}", fset, vp, tp, lat, model_obj=xgb_model, cols=cols)

            if fset == "tabular_velocity_graph":
                best_xgb_model = xgb_model
                best_xgb_cols = cols
                best_xgb_probs = tp
                best_xgb_thr = rec["test_metrics"]["threshold"]

                # Isotonic calibration strictly fitted on validation split
                cal_vp, cal_tp = calibrate_isotonic(y_val, vp, tp)
                evaluate_and_record("xgb_tabular_velocity_graph_calibrated", fset, cal_vp, cal_tp, lat)
    else:
        skipped_models.append({"name": "xgboost", "reason": "xgboost package not installed"})

    # 5. GraphSAGE GNN (PyTorch Geometric, with pure-PyTorch fallback if PyG hits torch.jit incompat)
    if args.skip_gnn:
        skipped_models.append({"name": "graphsage_gnn", "reason": "skipped via --skip-gnn flag"})
    elif has_torch:
        from payguard.models.gnn import train_and_predict_graphsage

        cols = get_feature_columns("tabular_velocity_graph")
        gnn_vp, gnn_tp, gnn_per_tx_ms = train_and_predict_graphsage(
            split.train,
            split.val,
            split.test,
            X_train_all[cols],
            X_val_all[cols],
            X_test_all[cols],
            random_seed=args.seed,
            use_pyg=has_pyg,
        )
        evaluate_and_record(
            "graphsage_gnn",
            "tabular_velocity_graph+mp" if has_pyg else "tabular_velocity_graph+mp_torch",
            gnn_vp,
            gnn_tp,
            {"batch_per_tx_ms": round(gnn_per_tx_ms, 4)},
        )
    else:
        skipped_models.append(
            {"name": "graphsage_gnn", "reason": "torch not installed in this environment"}
        )

    # 6. SHAP Explainability & Error Analysis
    top_shap: list[dict[str, Any]] = []
    if best_xgb_model is not None and not args.skip_shap:
        if has_shap:
            sample = X_test_all[best_xgb_cols].iloc[: min(1000, len(X_test_all))]
            top_shap = compute_shap_global_importance(best_xgb_model, sample, top_k=15)
        else:
            skipped_models.append({"name": "shap_explainability", "reason": "shap package not installed"})

    error_report: dict[str, Any] = {}
    if best_xgb_model is not None and best_xgb_probs is not None:
        error_report = run_error_analysis(split.test, X_test_all[best_xgb_cols], best_xgb_probs, threshold=best_xgb_thr)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {"seed": args.seed, "days": args.days, "version": args.version},
        "dataset": dataset_summary,
        "models": model_results,
        "skipped_models": skipped_models,
        "top_shap_features": top_shap,
        "error_analysis": error_report,
    }

    json_path = reports_dir / "evaluation_report.json"
    md_path = reports_dir / "REPORT.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown_report(report), encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
