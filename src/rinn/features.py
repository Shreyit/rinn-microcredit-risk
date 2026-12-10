"""Leakage-safe feature preparation (Task 2 of the brief)."""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import StandardScaler


def prepare_features(X_fit: pd.DataFrame, X_apply: pd.DataFrame):
    """Impute with fit-only medians, then scale with a fit-only StandardScaler.

    Returns ``(fit_imp, apply_imp, fit_scaled, apply_scaled)``. Nothing from
    ``X_apply`` ever informs the medians or the scaling parameters.
    """
    medians = X_fit.median()
    fit_imp = X_fit.fillna(medians)
    apply_imp = X_apply.fillna(medians)

    scaler = StandardScaler().set_output(transform="pandas")
    fit_scaled = scaler.fit_transform(fit_imp)
    apply_scaled = scaler.transform(apply_imp)

    return fit_imp, apply_imp, fit_scaled, apply_scaled
