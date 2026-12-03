"""Data cleaning and custom scikit-learn transformers.

Everything that *learns* from data (medians, clipping bounds, scaling stats,
category lists) lives inside the sklearn Pipeline, so it is fitted on the
training split only. This is what prevents data leakage: the test set and
cross-validation folds never influence those statistics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config

ASSET_COLS = [
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]


# --------------------------------------------------------------------------
# Stateless cleaning (safe to apply before the split: no statistics learned)
# --------------------------------------------------------------------------
def load_primary(path=config.PRIMARY_DATASET) -> pd.DataFrame:
    """Load the Kaggle 'Loan Approval Prediction' CSV and normalise text."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]           # headers have leading spaces
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].str.strip()                           # values have leading spaces
    return df


def clean_primary(df: pd.DataFrame, report: dict | None = None) -> pd.DataFrame:
    """Row-level cleaning that does not learn anything from the data.

    * drops the identifier column (carries no signal, would let a model memorise rows)
    * removes exact duplicate applications
    * marks impossible negative asset values as missing (imputed later, inside CV)
    """
    report = report if report is not None else {}
    df = df.copy()
    df = df.drop(columns=["loan_id"], errors="ignore")
    report["rows_in"] = int(len(df))

    dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = dup

    neg = {}
    for c in ASSET_COLS:
        mask = df[c] < 0
        neg[c] = int(mask.sum())
        df.loc[mask, c] = np.nan
    report["negative_assets_set_to_missing"] = neg
    report["missing_after_cleaning"] = {k: int(v) for k, v in df.isna().sum().items() if v}
    report["rows_out"] = int(len(df))
    return df


# --------------------------------------------------------------------------
# Pipeline transformers
# --------------------------------------------------------------------------
class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Adds interpretable financial ratios. Stateless (fit does nothing)."""

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c in ASSET_COLS:
            X[c] = pd.to_numeric(X[c], errors="coerce")
            X.loc[X[c] < 0, c] = np.nan
        income = X["income_annum"].replace(0, np.nan)
        loan = X["loan_amount"].replace(0, np.nan)
        term = X["loan_term"].replace(0, np.nan)
        X["loan_to_income"] = X["loan_amount"] / income
        X["total_assets"] = X[ASSET_COLS].sum(axis=1, min_count=1)
        X["assets_to_loan"] = X["total_assets"] / loan
        X["annual_principal_to_income"] = (X["loan_amount"] / term) / income
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(config.RAW_FEATURES + config.ENGINEERED_NUMERIC, dtype=object)


# --------------------------------------------------------------------------
# Home-loan dataset (Analytics Vidhya "Dream Housing Finance", Indian HFC)
# --------------------------------------------------------------------------
HOME_RENAME = {
    "Gender": "gender", "Married": "married", "Dependents": "dependents", "Education": "education",
    "Self_Employed": "self_employed", "ApplicantIncome": "applicant_income",
    "CoapplicantIncome": "coapplicant_income", "LoanAmount": "loan_amount",
    "Loan_Amount_Term": "loan_term_months", "Credit_History": "credit_history",
    "Property_Area": "property_area", "Loan_Status": "loan_status",
}
CREDIT_HISTORY_LEVELS = {1.0: "Yes", 0.0: "No"}       # NaN -> "No record"


def load_home(path=config.SECONDARY_DATASET) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_home(df: pd.DataFrame, report: dict | None = None) -> pd.DataFrame:
    """Stateless cleaning of the home-loan dataset (no statistics learned).

    * drops the identifier, removes exact duplicates
    * Dependents '3+' -> 3 (numeric)
    * LoanAmount is recorded in thousands of rupees -> converted to rupees
    * Credit_History 1/0/missing -> 'Yes' / 'No' / 'No record'. Missing is kept as
      its own level because it is informative (applicants without a bureau record)
    * Gender / Married: kept ONLY for the fairness audit, never as model inputs
    Remaining gaps (dependents, self-employed, loan amount, term) are imputed
    inside the pipeline, i.e. on training folds only.
    """
    report = report if report is not None else {}
    df = df.drop(columns=["Loan_ID"], errors="ignore").rename(columns=HOME_RENAME)
    report["rows_in"] = int(len(df))
    report["missing_before_cleaning"] = {k: int(v) for k, v in df.isna().sum().items() if v}
    dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = dup
    df["dependents"] = pd.to_numeric(df["dependents"].replace("3+", "3"), errors="coerce")
    df["loan_amount"] = df["loan_amount"] * 1000
    df["credit_history"] = df["credit_history"].map(CREDIT_HISTORY_LEVELS).fillna("No record")
    for c in ("gender", "married"):
        df[c] = df[c].fillna("Not stated")
    report["credit_history_levels"] = {k: int(v) for k, v in df["credit_history"].value_counts().items()}
    report["missing_after_cleaning"] = {k: int(v) for k, v in df.isna().sum().items() if v}
    report["rows_out"] = int(len(df))
    return df


class HomeFeatureBuilder(BaseEstimator, TransformerMixin):
    """Scale-free affordability ratios for the home-loan model. Stateless.

    The source data is about a decade old and its money units are undocumented,
    so the model is only offered ratios (which do not depend on the rupee scale
    or on inflation), never absolute incomes or loan amounts.
    """

    RAW = ["dependents", "applicant_income", "coapplicant_income", "loan_amount", "loan_term_months",
           "education", "self_employed", "credit_history", "property_area"]
    ENGINEERED = ["loan_to_income", "instalment_to_income", "coapplicant_share"]

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):
        return True

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c in ("applicant_income", "coapplicant_income", "loan_amount", "loan_term_months"):
            X[c] = pd.to_numeric(X[c], errors="coerce")
        total = (X["applicant_income"] + X["coapplicant_income"].fillna(0)).replace(0, np.nan)
        term = X["loan_term_months"].replace(0, np.nan)
        X["loan_to_income"] = X["loan_amount"] / (total * 12)            # loan vs. annual household income
        X["instalment_to_income"] = (X["loan_amount"] / term) / total     # monthly principal vs. monthly income
        X["coapplicant_share"] = X["coapplicant_income"].fillna(0) / total
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(self.RAW + self.ENGINEERED, dtype=object)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clips each numeric column to percentiles learned on the training data.

    Used to soften extreme values for linear models; tree models are largely
    unaffected because clipping preserves order.
    """

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


# --------------------------------------------------------------------------
# Formatting helpers (Indian numbering)
# --------------------------------------------------------------------------
def format_inr(value, decimals: int = 0) -> str:
    """Format a number the Indian way: 500000 -> '₹5,00,000'."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    neg = value < 0
    value = abs(float(value))
    whole = int(round(value)) if decimals == 0 else int(value)
    s = str(whole)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    if decimals:
        frac = f"{value - whole:.{decimals}f}"[1:]
        s += frac
    return ("-₹" if neg else "₹") + s


def format_inr_short(value) -> str:
    """₹12.5 lakh / ₹1.2 crore style, used in sentences."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    v = float(value)
    if abs(v) >= 1e7:
        return f"₹{v / 1e7:.2f} crore"
    if abs(v) >= 1e5:
        return f"₹{v / 1e5:.2f} lakh"
    return format_inr(v)
