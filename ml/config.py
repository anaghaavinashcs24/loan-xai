"""Central paths and constants shared by training, explanation and the web app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
# Per-model artefacts live in models/<key>/ and reports/<key>/ (see ml/profiles.py).

PRIMARY_DATASET = DATA_RAW / "loan_approval_dataset.csv"            # -> "general" model
SECONDARY_DATASET = DATA_RAW / "home_loan_dreamhousing_train.csv"   # -> "home" model

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET = "loan_status"
POSITIVE_LABEL = "Approved"  # encoded as 1

# Raw input columns the trained pipeline accepts (after cleaning; loan_id dropped).
RAW_NUMERIC = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]
RAW_CATEGORICAL = ["education", "self_employed"]
RAW_FEATURES = RAW_NUMERIC + RAW_CATEGORICAL

# Features added by FeatureBuilder (deterministic ratios, no assumptions).
ENGINEERED_NUMERIC = [
    "loan_to_income",          # loan_amount / income_annum
    "total_assets",            # sum of the four asset values
    "assets_to_loan",          # total_assets / loan_amount
    "annual_principal_to_income",  # (loan_amount / loan_term) / income_annum
]

# Target precision used to set the decision bands from out-of-fold predictions.
# Outside the band the model must have been right at least this often on
# held-out folds; inside it, the case is routed to "Needs Further Review".
BAND_TARGET_PRECISION = 0.97
# Policy margin: whatever the data-driven band says, probabilities inside this
# range are never auto-decided. A model that is (suspiciously) near-perfect on
# its own dataset can still be wrong on real applicants, so borderline cases go
# to a human loan officer.
POLICY_REVIEW_BAND = (0.30, 0.70)
