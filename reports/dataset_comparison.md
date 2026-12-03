# Dataset selection

Both candidates were downloaded from Kaggle's public API and audited with `python -m ml.audit_datasets`.
Every number below is computed from the files; nothing is copied from a dataset's own description.

| Criterion | **A. Loan Approval Prediction** (architsharma01) | **B. Loan Prediction Problem** (Analytics Vidhya / "Dream Housing Finance") |
|---|---|---|
| Rows (after cleaning) | 4,269 | 614 |
| Indian context | INR amounts, **CIBIL score (300–900)** | Indian housing-finance company, income in INR/month, loan in ₹ thousands |
| Loan type | Not stated (general) | Home loans only |
| Credit information | CIBIL score (continuous) | Binary `Credit_History` (meets guidelines or not) |
| Assets / collateral | 4 asset-value columns | None |
| Sensitive attributes | None of gender / marital status | **Gender, Married** (excluded from the model, audited only) |
| Missing values | 28 impossible negative asset values, otherwise complete | 149 missing cells across 7 columns |
| Duplicates | 0 | 0 |
| Class balance (approved) | 62.2% | 68.7% |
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
   100% and 100% of rows respectively, and the target is almost
   fully determined by a single feature (CIBIL score alone has a single-feature ROC-AUC of
   **0.960**; approval rate is
   99.5% for CIBIL ≥ 550 versus 10.4% below 550).
   A second pattern explains most of the rest: of the 13 rejections with CIBIL ≥ 550,
   11 have total declared assets below the loan amount.
   Among the 11 applicants with CIBIL ≥ 550 and assets below the loan amount,
   only 0.0% were approved.
   Expect very high test scores. They show that the model learned **this dataset's** rules; they don't
   show how well it would predict decisions at a real bank.
2. **No loan category.** The general model cannot tell personal, education, vehicle and business loans apart.
   The app collects the category for the loan officer and for the rule-based affordability check, but
   **doesn't pass it to the model** and says so on screen. Home loans go to the separate home-loan model.
3. **No existing-EMI, age, employment-tenure or repayment-history fields.** Those factors are handled by a
   separate **rule-based affordability check** (FOIR / EMI-to-income), which is clearly labelled as not
   part of the ML model.
4. `loan_term` values are [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]. The publisher doesn't give units. They are treated as **years**,
   the reading most commonly used for this dataset; the form takes tenure in years.
5. Training value ranges (applications outside them trigger an "outside training range" warning):
   * `no_of_dependents`: 0 – 5
   * `income_annum`: 200,000 – 9,900,000
   * `loan_amount`: 300,000 – 39,500,000
   * `loan_term`: 2 – 20
   * `cibil_score`: 300 – 900
   * `residential_assets_value`: 0 – 29,100,000
   * `commercial_assets_value`: 0 – 19,400,000
   * `luxury_assets_value`: 300,000 – 39,200,000
   * `bank_asset_value`: 0 – 14,700,000

## Limitations of Dataset B (shown in the app and in the home model card)

1. **Small.** 614 applications, so the held-out test set has only about 120 rows and every metric
   has wide uncertainty.
2. **Coarse credit information.** `Credit_History` is a yes/no flag ("meets guidelines"), missing for some
   applicants. Missing is kept as its own level ("No record") because it is informative.
3. **Undocumented units and an older price level.** Income appears to be monthly rupees and `LoanAmount` is
   in thousands of rupees, but the publisher doesn't say so. The model is only given ratios (loan-to-income,
   repayment-to-income, co-applicant share), which don't depend on the rupee scale.
4. **Sensitive attributes.** Gender and marital status are present; they are never model inputs.

## Other observations used later in preprocessing (Dataset A)

* Highly correlated pairs (|r| > 0.8): `income_annum`~`loan_amount` (0.927), `income_annum`~`luxury_assets_value` (0.929), `income_annum`~`bank_asset_value` (0.851), `loan_amount`~`luxury_assets_value` (0.861).
  These are handled by feature selection and by the ratio features (loan-to-income, assets-to-loan).
* IQR outlier counts: residential_assets_value=47, commercial_assets_value=37, bank_asset_value=5.
  These are valid but extreme values (for example, large asset holdings), so they are clipped at the
  1st and 99th percentiles of the training data rather than deleted.

## International datasets considered and not used

Home Credit Default Risk (and similar international credit-risk sets such as German Credit or LendingClub)
are larger and better documented. However, they model **default risk**, not approval decisions, and they
are not Indian data. Following the project brief, they were not used, and no international data is
presented as Indian banking data.
