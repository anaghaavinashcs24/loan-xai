"""Model profiles: one per training dataset / loan category the system really supports.

* ``general`` – Kaggle "Loan Approval Prediction" (CIBIL score, assets). The data
  has no loan-category field, so it is used for personal, education, vehicle and
  business loans *with that limitation disclosed*.
* ``home``    – Dream Housing Finance home-loan applications (Indian HFC). Used
  only for home loans, because that is the only category it contains.

Everything that differs between the two (columns, cleaning, ratios, what-if
scenarios, fairness attributes, documented limitations) lives here so that
training, explanation and the web app stay generic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import config
from .features import (FeatureBuilder, HomeFeatureBuilder, clean_home, clean_primary, load_home,
                       load_primary)


@dataclass(frozen=True)
class Profile:
    key: str
    title: str
    dataset_name: str
    dataset_short: str
    licence: str
    raw_numeric: list
    raw_categorical: list
    engineered: list
    candidate_raw: list                 # raw columns the model is allowed to use directly
    builder: Callable                   # () -> stateless FeatureBuilder transformer
    loader: Callable                    # (report) -> cleaned DataFrame incl. "y" and fairness columns
    term_col: str
    term_unit: str                      # "years" | "months"
    fairness_cols: list
    feeds: dict                         # raw column -> engineered features computed from it
    band_target_precision: float
    categories_served: list             # loan categories routed to this model
    warning: str                        # shown at the top of the model card
    limitations: list = field(default_factory=list)
    cleaning_notes: list = field(default_factory=list)
    sensitive_note: str = ""

    @property
    def raw_features(self):
        return self.raw_numeric + self.raw_categorical

    @property
    def all_candidates(self):
        return self.candidate_raw + self.engineered

    # artefact locations
    @property
    def models_dir(self) -> Path:
        return config.MODELS_DIR / self.key

    @property
    def pipeline_path(self) -> Path:
        return self.models_dir / "pipeline.joblib"

    @property
    def metadata_path(self) -> Path:
        return self.models_dir / "metadata.json"

    @property
    def background_path(self) -> Path:
        return self.models_dir / "background_sample.joblib"

    @property
    def reports_dir(self) -> Path:
        return config.REPORTS_DIR / self.key

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"


# ---------------------------------------------------------------- loaders
def _load_general(report):
    df = clean_primary(load_primary(), report)
    df["y"] = (df[config.TARGET] == config.POSITIVE_LABEL).astype(int)
    return df


def _load_home(report):
    df = clean_home(load_home(), report)
    df["y"] = (df["loan_status"] == "Y").astype(int)
    return df


# ------------------------------------------------------------- what-if scenarios
def _general_scenarios(raw, meta):
    out = []
    for pct in (0.10, 0.25, 0.40):
        out.append(("loan_amount", raw["loan_amount"] * (1 - pct), f"Request about {int(pct * 100)}% less"))
    for t in sorted(meta.get("term_values", list(range(2, 21, 2)))):
        if t != raw["loan_term"] and abs(t - raw["loan_term"]) <= 6:
            out.append(("loan_term", t, f"Choose a tenure of {int(t)} years"))
    for d in (50, 100):
        if raw["cibil_score"] + d <= 900:
            out.append(("cibil_score", raw["cibil_score"] + d, f"CIBIL score {int(raw['cibil_score'] + d)} (+{d})"))
    return out


def _home_scenarios(raw, meta):
    from .features import format_inr
    out = []
    for pct in (0.10, 0.25, 0.40):
        out.append(("loan_amount", raw["loan_amount"] * (1 - pct), f"Request about {int(pct * 100)}% less"))
    cur = raw.get("loan_term_months") or 360
    for t in sorted(meta.get("term_values", [180, 240, 300, 360])):
        if t != cur and abs(t - cur) <= 120 and t % 12 == 0 and t >= 60:
            out.append(("loan_term_months", t, f"Choose a tenure of {int(t // 12)} years"))
    if raw.get("credit_history") != "Yes":
        out.append(("credit_history", "Yes", "A clean credit record that meets lender guidelines"))
    if not raw.get("coapplicant_income"):
        add = round(raw["applicant_income"] * 0.5, -3)
        if add > 0:
            out.append(("coapplicant_income", add, f"Add an earning co-applicant (about {format_inr(add)} a month)"))
    return out


SCENARIOS = {"general": _general_scenarios, "home": _home_scenarios}


# ------------------------------------------------------------------ registry
GENERAL = Profile(
    key="general",
    title="General loan eligibility model",
    dataset_name="Loan Approval Prediction Dataset (Kaggle: architsharma01/loan-approval-prediction-dataset)",
    dataset_short="Kaggle Loan Approval Prediction",
    licence="MIT",
    raw_numeric=list(config.RAW_NUMERIC),
    raw_categorical=list(config.RAW_CATEGORICAL),
    engineered=list(config.ENGINEERED_NUMERIC),
    candidate_raw=list(config.RAW_FEATURES),
    builder=FeatureBuilder,
    loader=_load_general,
    term_col="loan_term",
    term_unit="years",
    fairness_cols=["education", "self_employed"],
    feeds={
        "income_annum": ["loan_to_income", "annual_principal_to_income"],
        "loan_amount": ["loan_to_income", "assets_to_loan", "annual_principal_to_income"],
        "loan_term": ["annual_principal_to_income"],
        "residential_assets_value": ["total_assets", "assets_to_loan"],
        "commercial_assets_value": ["total_assets", "assets_to_loan"],
        "luxury_assets_value": ["total_assets", "assets_to_loan"],
        "bank_asset_value": ["total_assets", "assets_to_loan"],
    },
    band_target_precision=config.BAND_TARGET_PRECISION,
    categories_served=["personal", "education", "vehicle", "business"],
    warning=("The training dataset is public and its source is undocumented. In it, the CIBIL score almost fully "
             "determines the outcome, and every amount is a round multiple of ₹1 lakh, which suggests synthetic data. "
             "The very high scores below show that the model learned this dataset's pattern. They do not show how a "
             "real bank or NBFC would decide."),
    limitations=[
        "It can't tell personal, education, vehicle and business loans apart: the training data has no loan category. "
        "It is used for these categories as a general eligibility estimate only.",
        "It doesn't know your existing EMIs, age, employment tenure or repayment history. EMIs and collateral are "
        "covered by the separate rule-based affordability check.",
        "It only counts assets you already own, not the vehicle or property a loan would buy.",
        "Its estimates are less reliable for incomes, loan sizes or tenures outside the training range. The app warns "
        "you when this happens.",
    ],
    cleaning_notes=[
        "Stripped whitespace from headers and values; dropped `loan_id`.",
        "Set impossible negative asset values to missing; they are imputed with the training-fold median inside the pipeline.",
    ],
    sensitive_note="The dataset contains no gender, religion, caste or marital-status fields, so those cannot be audited (or used).",
)

HOME = Profile(
    key="home",
    title="Home loan model",
    dataset_name="Loan Prediction Problem – Dream Housing Finance (Analytics Vidhya practice dataset, Kaggle mirror)",
    dataset_short="Dream Housing Finance home loans",
    licence="Not stated by the publisher (public practice dataset; educational use)",
    raw_numeric=["dependents", "applicant_income", "coapplicant_income", "loan_amount", "loan_term_months"],
    raw_categorical=["education", "self_employed", "credit_history", "property_area"],
    engineered=list(HomeFeatureBuilder.ENGINEERED),
    candidate_raw=["dependents", "loan_term_months", "education", "self_employed", "credit_history", "property_area"],
    builder=HomeFeatureBuilder,
    loader=_load_home,
    term_col="loan_term_months",
    term_unit="months",
    fairness_cols=["gender", "married", "property_area", "education", "self_employed"],
    feeds={
        "applicant_income": ["loan_to_income", "instalment_to_income", "coapplicant_share"],
        "coapplicant_income": ["loan_to_income", "instalment_to_income", "coapplicant_share"],
        "loan_amount": ["loan_to_income", "instalment_to_income"],
        "loan_term_months": ["instalment_to_income"],
    },
    # Small, real-world data with noisy labels: a 97% precision target would send
    # nearly every case to review, so the data-driven band targets 85%.
    band_target_precision=0.85,
    categories_served=["home"],
    warning=("This model is trained on 614 real home-loan applications from an Indian housing-finance company, "
             "published as a public practice dataset about a decade ago. The data is small, its money units are not "
             "documented, and its credit information is a yes/no flag rather than a CIBIL score. Its accuracy is "
             "therefore modest, and it should be read as a rough, educational estimate."),
    limitations=[
        "It only learned from home-loan applications; it is not used for other loan categories.",
        "Income and loan amounts are only used as ratios (loan-to-income, repayment-to-income, co-applicant share), "
        "because the source data's money units and price level differ from today's. Absolute amounts never enter the model.",
        "Credit information is a yes / no / no-record flag (\"meets lender guidelines\"), not a CIBIL score. Your CIBIL "
        "score is shown to the loan officer but is not a model input.",
        "Gender and marital status exist in the data but are deliberately excluded from the model; they are used only "
        "to audit fairness.",
        "It doesn't know your existing EMIs or the property value. Those are covered by the rule-based affordability and "
        "RBI loan-to-value checks.",
    ],
    cleaning_notes=[
        "Dropped `Loan_ID`; renamed columns to snake_case.",
        "`Dependents` '3+' → 3. `LoanAmount` (recorded in ₹ thousands) → rupees.",
        "`Credit_History` 1 / 0 / missing → 'Yes' / 'No' / 'No record'; missing is kept as its own level because "
        "applicants without a bureau record are a real group.",
        "`Gender` and `Married` are kept only for the fairness audit and are never model inputs.",
        "Other gaps (dependents, self-employed, loan amount, term) are imputed inside the pipeline on training folds only.",
    ],
    sensitive_note=("Gender and marital status are present in this dataset. They are excluded from the model and "
                    "audited below. Property area is a model input and is audited too."),
)

PROFILES = {p.key: p for p in (GENERAL, HOME)}


def profile_for_category(category: str) -> Profile:
    return HOME if category == "home" else GENERAL


def get(key: str) -> Profile:
    return PROFILES[key]


def used_raw_inputs(profile: Profile, selected: list) -> set:
    """Raw columns that reach the model, directly or through a selected ratio."""
    sel = set(selected)
    return {c for c in profile.raw_features if c in sel or sel & set(profile.feeds.get(c, []))}


