import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_METRIC_DROP_THRESHOLD = 0.10


def evaluate_performance(
    predictions_path: Path,
    labels_path: Path,
) -> dict:
    """Evaluate production predictions against actual ground-truth labels."""

    predictions_path = Path(predictions_path)
    labels_path = Path(labels_path)

    if not predictions_path.exists():
        raise FileNotFoundError(
            f"Prediction log not found: {predictions_path}"
        )

    if not labels_path.exists():
        raise FileNotFoundError(
            f"Ground-truth labels not found: {labels_path}"
        )

    predictions = []

    with open(predictions_path, encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                predictions.append(json.loads(line))

    labels_df = pd.read_csv(labels_path, dtype={"prediction_id": "string"}, keep_default_na=False)

    if "churn" not in labels_df.columns:
        raise ValueError("Ground-truth file must contain a 'churn' column.")

    if len(predictions) != len(labels_df):
        raise ValueError(
            "Prediction and ground-truth row counts must match."
        )

    if not predictions:
        raise ValueError("No predictions to evaluate.")

    scores = pd.DataFrame(predictions)
    version = None
    if "model_version" in scores:
        versions = scores["model_version"]
        if versions.isna().any() or versions.nunique() != 1:
            raise ValueError("Evaluate a single model_version at a time.")
        version = versions.iloc[0]

    for frame in (scores, labels_df):
        if "prediction_id" not in frame:
            raise ValueError("Both inputs require prediction_id.")
        ids = frame["prediction_id"]
        valid = ids.map(lambda x: isinstance(x, str) and bool(x.strip()))
        if not valid.all() or ids.duplicated().any():
            raise ValueError("Each prediction_id must be nonempty and unique.")

    # Align by identity even when labels arrive out of order.
    scores = scores.set_index("prediction_id")
    labels_df = labels_df.set_index("prediction_id")
    if not scores.index.difference(labels_df.index).empty:
        raise ValueError("Unmatched prediction_id values.")
    labels_df = labels_df.loc[scores.index]
    y_pred = scores["prediction"].tolist()
    y_prob = scores["churn_probability"].tolist()

    y_true = (
        labels_df["churn"]
        .astype(str)
        .str.strip()
        .map({"Yes": 1, "No": 0})
    )

    if y_true.isna().any():
        raise ValueError("Ground-truth churn values must be exactly Yes or No.")

    if y_true.nunique() < 2:
        raise ValueError("ROC-AUC requires both churn classes.")
    y_true = y_true.astype(int).tolist()

    metrics = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(
            precision_score(y_true, y_pred, zero_division=0), 4
        ),
        "recall": round(
            recall_score(y_true, y_pred, zero_division=0), 4
        ),
        "f1": round(
            f1_score(y_true, y_pred, zero_division=0), 4
        ),
        "roc_auc": round(
            roc_auc_score(y_true, y_prob), 4
        ),
    }

    return {
        "status": "completed",
        "rows_evaluated": len(y_true),
        "model_version": version,
        "metrics": metrics,
    }


def compare_to_baseline(
    current_metrics: dict,
    baseline_metrics: dict,
    drop_threshold: float = DEFAULT_METRIC_DROP_THRESHOLD,
) -> dict:
    """Detect performance degradation against the training baseline."""

    monitored_metrics = ["precision", "recall", "f1", "roc_auc"]

    degradation = {}

    for metric in monitored_metrics:
        baseline = float(baseline_metrics[metric])
        current = float(current_metrics[metric])
        drop = round(baseline - current, 12)

        degradation[metric] = {
            "baseline": round(baseline, 4),
            "current": round(current, 4),
            "drop": round(drop, 4),
            "degraded": drop >= drop_threshold,
        }

    degraded_metrics = [
        metric
        for metric, result in degradation.items()
        if result["degraded"]
    ]

    return {
        "status": "degraded" if degraded_metrics else "healthy",
        "drop_threshold": drop_threshold,
        "degraded_metrics": degraded_metrics,
        "metrics": degradation,
    }


def run_performance_monitoring(
    predictions_path: Path,
    labels_path: Path,
    baseline_path: Path,
    output_path: Path,
    drop_threshold: float = DEFAULT_METRIC_DROP_THRESHOLD,
) -> dict:
    """Evaluate production performance and save a monitoring report."""

    performance = evaluate_performance(
        predictions_path=predictions_path,
        labels_path=labels_path,
    )

    with open(baseline_path, encoding="utf-8") as file:
        training_metrics = json.load(file)

    if training_metrics.get("model_version") != performance["model_version"]:
        raise ValueError("Prediction and baseline model_version must match.")
    baseline = training_metrics["test_metrics"]

    comparison = compare_to_baseline(
        current_metrics=performance["metrics"],
        baseline_metrics=baseline,
        drop_threshold=drop_threshold,
    )

    report = {
        **performance,
        "baseline_comparison": comparison,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    return report
