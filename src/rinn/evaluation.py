"""Metrics, confusion matrices and cost-sensitive threshold selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score


def metrics_from_cm(tn: int, fp: int, fn: int, tp: int) -> dict[str, float]:
    """Accuracy, precision, recall, specificity and F1 from the four counts."""
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall,
            "specificity": specificity, "f1": f1}


def evaluate(y_true, y_pred, y_score) -> dict[str, float]:
    """Metrics from labels plus ROC-AUC from scores."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    row = metrics_from_cm(tn, fp, fn, tp)
    row["roc_auc"] = roc_auc_score(y_true, y_score)
    row.update(tn=tn, fp=fp, fn=fn, tp=tp)
    return row


def results_table(rows: dict[str, dict[str, float]]) -> pd.DataFrame:
    """One row per model, the six reported metrics in a stable order."""
    columns = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]
    return pd.DataFrame.from_dict(rows, orient="index")[columns]


def expected_cost(y_true, y_score, threshold: float,
                  fn_cost: float = 5.0, fp_cost: float = 1.0) -> float:
    """Average cost per loan of the decisions produced by ``threshold``."""
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    _tn, fp, fn, _tp = confusion_matrix(y_true, y_pred).ravel()
    return (fn_cost * fn + fp_cost * fp) / len(y_true)


def threshold_curve(y_true, y_score, thresholds=None,
                    fn_cost: float = 5.0, fp_cost: float = 1.0) -> pd.DataFrame:
    """Recall, precision, flag rate and expected cost over a threshold grid."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    rows = []
    for t in thresholds:
        y_pred = (np.asarray(y_score) >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        row = metrics_from_cm(tn, fp, fn, tp)
        row.update(threshold=float(t), flagged=int(fp + tp),
                   cost=expected_cost(y_true, y_score, t, fn_cost, fp_cost))
        rows.append(row)
    return pd.DataFrame(rows)


def choose_threshold(y_true, y_score, fn_cost: float = 5.0, fp_cost: float = 1.0,
                     thresholds=None) -> tuple[float, pd.DataFrame]:
    """Pick the threshold with the lowest expected cost on validation data."""
    curve = threshold_curve(y_true, y_score, thresholds, fn_cost, fp_cost)
    # If several thresholds tie on cost, take the highest one: it flags fewer
    # good borrowers while still catching the same number of defaulters.
    lowest = curve["cost"].min()
    best = curve.loc[curve["cost"] == lowest].iloc[-1]
    return float(best["threshold"]), curve
