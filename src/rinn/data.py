"""Synthetic microloan data and the individualisation rules from the brief.

The generator and the roll-number mapping are copied verbatim from the
``PROVIDED`` cells of ``notebooks/01_section_III_submission.ipynb`` so that the
library, the notebook and the written report all describe the same dataset.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

MASTER_SEED = 20260101
MASTER_N = 3000
TARGET_RATE = 0.20

COURSE_SALT = "TISS-BSA-IML-2026"
K_OPTIONS = [3, 5, 7, 9, 11]
DEPTH_OPTIONS = [4, 5, 6, 7]
N_SAMPLE, N_POS = 900, 180
TEST_SIZE = 0.20
EXPECTED_MASTER_CHECKSUM = "2AFAEA208FCBF28D"


def make_master_dataset(n: int = MASTER_N, seed: int = MASTER_SEED,
                        target_rate: float = TARGET_RATE) -> pd.DataFrame:
    """Simulated microloan portfolio. Same output for everyone (fixed seed)."""
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(38, 10, n), 21, 65).round()
    income = np.clip(rng.lognormal(np.log(15000), 0.45, n), 4000, 90000).round(-2)
    loan_amount = np.clip(income * rng.uniform(1.0, 4.0, n), 5000, 150000).round(-3)
    term_months = rng.choice([6, 12, 18, 24], size=n, p=[0.2, 0.4, 0.2, 0.2])
    prior_loans = np.clip(rng.poisson(1.5, n), 0, 8)
    agri_share = rng.beta(2, 2.5, n).round(2)
    distance_km = np.clip(rng.gamma(2.0, 4.0, n), 0.5, 40).round(1)
    savings_group = rng.binomial(1, 0.5, n)

    loan_to_income = loan_amount / income
    risk = (1.8 * (loan_to_income - 2.5)
            + 3.0 * (agri_share - 0.4)
            + 0.12 * (distance_km - 8)
            - 2.0 * savings_group
            - 0.60 * (prior_loans - 1.5)
            + 0.50 * (term_months - 12) / 6
            - 0.03 * (age - 38))

    # choose the intercept so that the average default probability equals target_rate
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(mid + risk)))).mean() > target_rate:
            hi = mid
        else:
            lo = mid
    p_default = 1 / (1 + np.exp(-(lo + risk)))
    default = (rng.random(n) < p_default).astype(int)

    df = pd.DataFrame({
        "age": age,
        "monthly_income": income,
        "loan_amount": loan_amount,
        "term_months": term_months,
        "prior_loans": prior_loans,
        "agri_income_share": agri_share,
        "branch_distance_km": distance_km,
        "savings_group": savings_group,
        "default": default,
    })
    # a few values are missing (realistic data entry gaps)
    df.loc[rng.random(n) < 0.03, "monthly_income"] = np.nan
    df.loc[rng.random(n) < 0.02, "branch_distance_km"] = np.nan
    return df


def master_checksum(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.round(4).to_csv(index=True).encode("utf-8")).hexdigest()[:16].upper()


def normalise_roll(raw: str) -> str:
    """Drop spaces/separators and upper-case, as the brief's provided cell does."""
    roll = re.sub(r"[^0-9A-Za-z]", "", str(raw)).upper()
    if len(roll) < 3:
        raise ValueError("Roll number looks too short. Please enter your official roll number.")
    if not re.fullmatch(r"M\d{4}[A-Z]+\d{3}", roll):
        print("NOTE: expected a roll number like M2024BSASS032; you entered", roll,
              "- please check it before continuing.")
    return roll


@dataclass
class Assignment:
    """Everything Task 0 derives from a roll number."""

    roll: str
    seed: int
    k: int
    depth: int
    version_id: str
    student_data: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_fit: pd.DataFrame
    X_val: pd.DataFrame
    y_fit: pd.Series
    y_val: pd.Series
    master_checksum: str


def make_assignment(roll: str, master: pd.DataFrame) -> Assignment:
    """Deterministic mapping: roll number -> seed, K, depth, sample, split."""
    from sklearn.model_selection import train_test_split

    roll = normalise_roll(roll)
    digest = hashlib.sha256((COURSE_SALT + "|" + roll).encode("utf-8")).digest()
    seed = int.from_bytes(digest[:4], "big")
    k = K_OPTIONS[digest[4] % len(K_OPTIONS)]
    depth = DEPTH_OPTIONS[digest[5] % len(DEPTH_OPTIONS)]

    rng = np.random.default_rng(seed)
    pos_ids = master.index[master["default"] == 1].to_numpy()
    neg_ids = master.index[master["default"] == 0].to_numpy()
    chosen = np.concatenate([rng.choice(pos_ids, N_POS, replace=False),
                             rng.choice(neg_ids, N_SAMPLE - N_POS, replace=False)])
    rng.shuffle(chosen)
    data = master.loc[chosen]  # the index keeps the master row id

    X = data.drop(columns="default")
    y = data["default"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)

    # inner validation split (taken from the TRAINING part only) for model choices
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.20, stratify=y_train,
        random_state=(seed + 1) % (2 ** 32))

    version_id = hashlib.sha256(
        (roll + "|" + ",".join(map(str, sorted(chosen)))).encode("utf-8")).hexdigest()[:10].upper()

    return Assignment(
        roll=roll, seed=seed, k=k, depth=depth, version_id=version_id,
        student_data=data, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
        X_fit=X_fit, X_val=X_val, y_fit=y_fit, y_val=y_val,
        master_checksum=master_checksum(master),
    )


def load_assignment(roll: str) -> Assignment:
    """Generate the master dataset and derive one student's assignment."""
    return make_assignment(roll, make_master_dataset())
