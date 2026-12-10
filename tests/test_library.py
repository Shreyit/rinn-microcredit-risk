"""Checks for the rebuilt pipeline: data, leakage safety and metrics."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from rinn.config import ROOT
from rinn.data import EXPECTED_MASTER_CHECKSUM, load_assignment, make_master_dataset
from rinn.evaluation import evaluate, metrics_from_cm
from rinn.features import prepare_features


@pytest.fixture(scope="module")
def config():
    return json.loads((ROOT / "submission" / "assignment_config.json").read_text())


@pytest.fixture(scope="module")
def assignment(config):
    return load_assignment(config["roll_number"])


def test_master_checksum_matches_reference():
    master = make_master_dataset()
    from rinn.data import master_checksum
    assert master_checksum(master) == EXPECTED_MASTER_CHECKSUM


def test_assignment_matches_config(assignment, config):
    assert assignment.roll == config["roll_number"]
    assert assignment.version_id == config["version_id"]
    assert assignment.k == config["assigned_k"]
    assert assignment.depth == config["assigned_max_depth"]
    assert len(assignment.student_data) == config["n_total"]
    assert len(assignment.X_train) == config["n_train"]
    assert len(assignment.X_test) == config["n_test"]
    assert int(assignment.y_test.sum()) == config["test_positives"]
    assert int(assignment.y_train.sum()) + int(assignment.y_test.sum()) == 180


def test_prepare_features_learns_only_from_fit(assignment):
    X_fit, X_apply = assignment.X_fit, assignment.X_val
    fit_imp, apply_imp, fit_scaled, _apply_scaled = prepare_features(X_fit, X_apply)

    assert fit_imp.isna().sum().sum() == 0
    assert apply_imp.isna().sum().sum() == 0
    pd.testing.assert_frame_equal(fit_imp, X_fit.fillna(X_fit.median()))

    # The scaler is fitted on the fit part, so its columns are standardised there.
    assert np.allclose(fit_scaled.mean(), 0, atol=1e-10)
    assert np.allclose(fit_scaled.std(ddof=0), 1, atol=1e-10)

    # Changing the applied rows cannot change anything learned from the fit rows.
    _, _, fit_scaled_again, _ = prepare_features(X_fit, X_apply * 0 + 999)
    pd.testing.assert_frame_equal(fit_scaled, fit_scaled_again)


def test_metrics_from_cm_matches_sklearn():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 400)
    y_score = np.clip(0.25 + 0.5 * y_true + rng.normal(0, 0.2, 400), 0, 1)
    y_pred = (y_score >= 0.5).astype(int)

    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())

    row = metrics_from_cm(tn, fp, fn, tp)
    assert row["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred))
    assert row["precision"] == pytest.approx(precision_score(y_true, y_pred, zero_division=0))
    assert row["recall"] == pytest.approx(recall_score(y_true, y_pred, zero_division=0))
    assert row["f1"] == pytest.approx(f1_score(y_true, y_pred, zero_division=0))
    assert 0.0 <= row["specificity"] <= 1.0

    with_score = evaluate(y_true, y_pred, y_score)
    assert 0.5 <= with_score["roc_auc"] <= 1.0
    assert (with_score["tn"], with_score["fp"], with_score["fn"], with_score["tp"]) == (tn, fp, fn, tp)


def test_metrics_from_cm_handles_zero_denominators():
    row = metrics_from_cm(tn=10, fp=0, fn=0, tp=0)
    assert row["precision"] == 0.0
    assert row["recall"] == 0.0
    assert row["f1"] == 0.0
    assert row["specificity"] == 1.0
