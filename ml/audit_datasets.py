"""Compare the candidate Indian loan datasets and write reports/dataset_comparison.md.

Run:  python -m ml.audit_datasets
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config
from .features import ASSET_COLS, clean_primary, load_primary


def _single_feature_auc(x: pd.Series, y: pd.Series) -> float:
    m = x.notna()
    auc = roc_auc_score(y[m], x[m])
    return float(max(auc, 1 - auc))


def audit_primary() -> dict:
    raw = load_primary()
    rep: dict = {}
    df = clean_primary(raw, rep)
    y = (df[config.TARGET] == config.POSITIVE_LABEL).astype(int)
    rep["columns"] = list(raw.columns)
    rep["class_balance"] = df[config.TARGET].value_counts(normalize=True).round(4).to_dict()
    rep["numeric_ranges"] = {
        c: {"min": float(df[c].min()), "median": float(df[c].median()), "max": float(df[c].max())}
        for c in config.RAW_NUMERIC
    }
    rep["single_feature_auc"] = {
        c: round(_single_feature_auc(df[c], y), 4) for c in config.RAW_NUMERIC
    }
    # How deterministic is the CIBIL score? Approval rate either side of 550.
    hi = df[df.cibil_score >= 550]
    lo = df[df.cibil_score < 550]
    rep["approval_rate_cibil_ge_550"] = round(float((hi[config.TARGET] == "Approved").mean()), 4)
    rep["approval_rate_cibil_lt_550"] = round(float((lo[config.TARGET] == "Approved").mean()), 4)
    # Second pattern: among CIBIL >= 550, are rejections explained by assets < loan?
    atl = df[ASSET_COLS].sum(axis=1, min_count=1) / df.loan_amount
    hi_ok = df.cibil_score >= 550
    rep["cibil_ge_550_rejections"] = int((hi_ok & (df[config.TARGET] == "Rejected")).sum())
    rep["cibil_ge_550_rejections_with_assets_below_loan"] = int((hi_ok & (df[config.TARGET] == "Rejected") & (atl < 1)).sum())
    rep["approval_rate_cibil_ge_550_assets_below_loan"] = round(float((df[hi_ok & (atl < 1)][config.TARGET] == "Approved").mean()), 4)
    rep["rows_cibil_ge_550_assets_below_loan"] = int((hi_ok & (atl < 1)).sum())
    rep["loan_term_values"] = sorted(df.loan_term.unique().tolist())
    rep["share_multiple_of_1_lakh"] = {
        c: round(float((df[c].dropna() % 100000 == 0).mean()), 4)
        for c in ["income_annum", "loan_amount"] + [x for x in config.RAW_NUMERIC if "asset" in x]
    }
    num = df[config.RAW_NUMERIC]
    corr = num.corr().abs()
    pairs = [
        (a, b, round(float(corr.loc[a, b]), 3))
        for i, a in enumerate(corr.columns) for b in corr.columns[i + 1:]
        if corr.loc[a, b] > 0.8
    ]
    rep["highly_correlated_pairs"] = pairs
    # IQR outlier counts (reported; treatment happens in the pipeline)
    out = {}
    for c in config.RAW_NUMERIC:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        out[c] = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
    rep["iqr_outliers"] = out
    return rep


def audit_secondary() -> dict:
    df = pd.read_csv(config.SECONDARY_DATASET)
    rep = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "duplicates": int(df.drop(columns=["Loan_ID"]).duplicated().sum()),
        "missing": {k: int(v) for k, v in df.isna().sum().items() if v},
        "class_balance": df["Loan_Status"].value_counts(normalize=True).round(4).to_dict(),
    }
    y = (df["Loan_Status"] == "Y").astype(int)
    rep["single_feature_auc"] = {
        c: round(_single_feature_auc(df[c], y), 4)
        for c in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Credit_History"]
    }
    ch = df.dropna(subset=["Credit_History"])
    rep["approval_rate_by_credit_history"] = (
        ch.groupby("Credit_History")["Loan_Status"].apply(lambda s: round(float((s == "Y").mean()), 4)).to_dict()
    )
    return rep


def write_report(a: dict, b: dict) -> None:
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "dataset_audit.json").write_text(json.dumps({"primary": a, "secondary": b}, indent=2, default=str))

    md = f"""# Dataset selection

Both candidates were downloaded from Kaggle's public API and audited with `python -m ml.audit_datasets`.
Every number below is computed from the files; nothing is copied from a dataset's own description.

| Criterion | **A. Loan Approval Prediction** (architsharma01) | **B. Loan Prediction Problem** (Analytics Vidhya / "Dream Housing Finance") |
|---|---|---|
| Rows (after cleaning) | {a['rows_out']:,} | {b['rows']:,} |
| Indian context | INR amounts, **CIBIL score (300–900)** | Indian housing-finance company, income in INR/month, loan in ₹ thousands |
| Loan type | Not stated (general) | Home loans only |
| Credit information | CIBIL score (continuous) | Binary `Credit_History` (meets guidelines or not) |
| Assets / collateral | 4 asset-value columns | None |
| Sensitive attributes | None of gender / marital status | **Gender, Married** (excluded from the model, audited only) |
| Missing values | {sum(a['negative_assets_set_to_missing'].values())} impossible negative asset values, otherwise complete | {sum(b['missing'].values())} missing cells across {len(b['missing'])} columns |
| Duplicates | {a['duplicates_removed']} | {b['duplicates']} |
| Class balance (approved) | {a['class_balance'].get('Approved', 0):.1%} | {b['class_balance'].get('Y', 0):.1%} |
| Licence | MIT | Not stated |
| Provenance | Not documented by the publisher | Public hackathon dataset; original company data, anonymised |

## Decision: two models, each used only for what its data supports

The brief requires that a model only predicts loan categories its training data actually covers. Neither
dataset covers all five categories, so the system trains **one model per dataset** and routes each
application by loan category:

| Loan category | Model | Why |
|---|---|---|
| Home loan | **Home loan model** (Dataset B) | B contains only real home-loan applications from an Indian housing-finance company |
| Personal, education, vehicle, business | **General model** (Dataset A) | A has CIBIL score, INR amounts and assets but **no loan category**, so it is used as a general eligibility estimate, with that limitation shown on screen |

* Dataset A is the only candidate with a **CIBIL score**, explicit **INR** income/loan amounts and asset
  values. It is 7× larger than B, has a clear licence (MIT) and no gender or marital-status columns.
* Dataset B is small (fewer than 620 rows), has a yes/no credit flag instead of a score, and undocumented
  money units from about a decade ago. The home model therefore uses **only scale-free ratios** of income and
  loan amount, never absolute amounts. Gender and marital status are **excluded from the model** and used only
  for the fairness audit.
* No suitable public Indian dataset with approval labels was found for education, vehicle or business loans
  specifically. (L&T Vehicle Loan Default data is Indian but models *default after disbursal*, not approval.)

## Limitations of Dataset A (shown in the app and in the model card)

1. **Provenance is undocumented.** The publisher doesn't say which lender produced it or whether the
   records are real. Several signs point to synthetic or heavily processed data:
   income and loan amount are round multiples of ₹1,00,000 in
   {a['share_multiple_of_1_lakh']['income_annum']:.0%} and {a['share_multiple_of_1_lakh']['loan_amount']:.0%} of rows respectively, and the target is almost
   fully determined by a single feature (CIBIL score alone has a single-feature ROC-AUC of
   **{a['single_feature_auc']['cibil_score']:.3f}**; approval rate is
   {a['approval_rate_cibil_ge_550']:.1%} for CIBIL ≥ 550 versus {a['approval_rate_cibil_lt_550']:.1%} below 550).
   A second pattern explains most of the rest: of the {a['cibil_ge_550_rejections']} rejections with CIBIL ≥ 550,
   {a['cibil_ge_550_rejections_with_assets_below_loan']} have total declared assets below the loan amount.
   Among the {a['rows_cibil_ge_550_assets_below_loan']} applicants with CIBIL ≥ 550 and assets below the loan amount,
   only {a['approval_rate_cibil_ge_550_assets_below_loan']:.1%} were approved.
   Expect very high test scores. They show that the model learned **this dataset's** rules; they don't
   show how well it would predict decisions at a real bank.
2. **No loan category.** The general model cannot tell personal, education, vehicle and business loans apart.
   The app collects the category for the loan officer and for the rule-based affordability check, but
   **doesn't pass it to the model** and says so on screen. Home loans go to the separate home-loan model.
3. **No existing-EMI, age, employment-tenure or repayment-history fields.** Those factors are handled by a
   separate **rule-based affordability check** (FOIR / EMI-to-income), which is clearly labelled as not
   part of the ML model.
4. `loan_term` values are {a['loan_term_values']}. The publisher doesn't give units. They are treated as **years**,
   the reading most commonly used for this dataset; the form takes tenure in years.
5. Training value ranges (applications outside them trigger an "outside training range" warning):
""" + "\n".join(
        f"   * `{k}`: {v['min']:,.0f} – {v['max']:,.0f}" for k, v in a["numeric_ranges"].items()
    ) + f"""

## Limitations of Dataset B (shown in the app and in the home model card)

1. **Small.** {b['rows']} applications, so the held-out test set has only about 120 rows and every metric
   has wide uncertainty.
2. **Coarse credit information.** `Credit_History` is a yes/no flag ("meets guidelines"), missing for some
   applicants. Missing is kept as its own level ("No record") because it is informative.
3. **Undocumented units and an older price level.** Income appears to be monthly rupees and `LoanAmount` is
   in thousands of rupees, but the publisher doesn't say so. The model is only given ratios (loan-to-income,
   repayment-to-income, co-applicant share), which don't depend on the rupee scale.
4. **Sensitive attributes.** Gender and marital status are present; they are never model inputs.

## Other observations used later in preprocessing (Dataset A)

* Highly correlated pairs (|r| > 0.8): {', '.join(f'`{x}`~`{y}` ({r})' for x, y, r in a['highly_correlated_pairs']) or 'none'}.
  These are handled by feature selection and by the ratio features (loan-to-income, assets-to-loan).
* IQR outlier counts: {', '.join(f'{k}={v}' for k, v in a['iqr_outliers'].items() if v) or 'none'}.
  These are valid but extreme values (for example, large asset holdings), so they are clipped at the
  1st and 99th percentiles of the training data rather than deleted.

## International datasets considered and not used

Home Credit Default Risk (and similar international credit-risk sets such as German Credit or LendingClub)
are larger and better documented. However, they model **default risk**, not approval decisions, and they
are not Indian data. Following the project brief, they were not used, and no international data is
presented as Indian banking data.
"""
    (config.REPORTS_DIR / "dataset_comparison.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    a, b = audit_primary(), audit_secondary()
    write_report(a, b)
    print(json.dumps({"primary": a, "secondary": b}, indent=2, default=str))
