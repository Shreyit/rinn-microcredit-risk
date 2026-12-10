"""The five classifiers and the majority-class baseline used throughout."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Human-readable names used in tables and figures.
MODEL_LABELS = {
    "baseline": "Majority baseline",
    "logistic": "Logistic regression",
    "knn": "KNN",
    "naive_bayes": "Gaussian NB",
    "decision_tree": "Decision tree",
    "svm": "Linear SVM",
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    estimator: object
    inputs: str  # "imputed" or "scaled"
    label: str


def build_model_specs(k: int, depth: int, seed: int) -> dict[str, ModelSpec]:
    """The exact settings specified in Task 4 of the brief."""
    return {
        "baseline": ModelSpec(
            "baseline", DummyClassifier(strategy="most_frequent"), "imputed",
            MODEL_LABELS["baseline"]),
        "logistic": ModelSpec(
            "logistic", LogisticRegression(max_iter=1000), "scaled",
            MODEL_LABELS["logistic"]),
        "knn": ModelSpec(
            "knn", KNeighborsClassifier(n_neighbors=k), "scaled",
            f"{MODEL_LABELS['knn']} (K = {k})"),
        "naive_bayes": ModelSpec(
            "naive_bayes", GaussianNB(), "imputed", MODEL_LABELS["naive_bayes"]),
        "decision_tree": ModelSpec(
            "decision_tree",
            DecisionTreeClassifier(criterion="entropy", max_depth=depth, random_state=seed),
            "imputed", f"{MODEL_LABELS['decision_tree']} (depth {depth})"),
        "svm": ModelSpec(
            "svm", SVC(kernel="linear", C=1.0), "scaled", MODEL_LABELS["svm"]),
    }


def fit_models(specs: dict[str, ModelSpec], X_imp: pd.DataFrame, X_scaled: pd.DataFrame,
               y: pd.Series) -> dict[str, object]:
    """Fit every estimator on its prescribed input table."""
    fitted = {}
    for key, spec in specs.items():
        X = X_scaled if spec.inputs == "scaled" else X_imp
        fitted[key] = clone(spec.estimator).fit(X, y)
    return fitted


def inputs_for(key: str, specs: dict[str, ModelSpec],
               X_imp: pd.DataFrame, X_scaled: pd.DataFrame) -> pd.DataFrame:
    return X_scaled if specs[key].inputs == "scaled" else X_imp


def predict_scores(model, X: pd.DataFrame):
    """Probability of default where available, otherwise the SVM decision value."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)
