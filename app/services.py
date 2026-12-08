"""Assessment orchestration: validate input -> ML prediction + XAI -> rules -> store."""
from __future__ import annotations

import threading
from datetime import datetime

from flask_login import current_user

from ml import profiles
from ml.affordability import LOAN_CATEGORIES, assess
from ml.explain import LoanExplainer
from ml.features import format_inr
from ml.nl_engine import FEATURE_LABELS, build_narrative, format_feature

from .models import Application, AuditEvent, db

_lock = threading.Lock()
_explainers: dict[str, LoanExplainer] = {}


def explainer(key: str = "general") -> LoanExplainer:
    """Load a trained pipeline once per model (takes a few seconds)."""
    with _lock:
        if key not in _explainers:
            _explainers[key] = LoanExplainer.load(key)
    return _explainers[key]


def all_metas() -> dict:
    return {k: explainer(k).meta for k in profiles.PROFILES}


STATUS_META = {
    "assessed": {"label": "Self-assessment", "tone": "neutral", "icon": "doc"},
    "submitted": {"label": "With loan officer", "tone": "info", "icon": "clock"},
    "info_requested": {"label": "More info requested", "tone": "warn", "icon": "alert"},
    "approved": {"label": "Approved by officer", "tone": "good", "icon": "check"},
    "rejected": {"label": "Rejected by officer", "tone": "bad", "icon": "x"},
    "withdrawn": {"label": "Withdrawn", "tone": "neutral", "icon": "minus"},
}
DECISION_TONE = {"Likely Approved": "good", "Likely Rejected": "bad", "Needs Further Review": "warn"}

EMPLOYMENT = {"salaried": "Salaried", "self_employed": "Self-employed professional", "business": "Business owner",
              "student": "Student"}

# name, label, min, max, required
NUM_FIELDS = [
    ("age", "Age", 18, 80, True),
    ("employment_years", "Years in current job/business", 0, 50, False),
    ("dependents", "Number of dependents", 0, 10, True),
    ("monthly_income", "Monthly income", 0, 1e8, True),
    ("existing_emi", "Existing monthly EMIs", 0, 1e8, True),
    ("cibil_score", "CIBIL score", 300, 900, True),
    ("loan_amount", "Loan amount", 10000, 1e10, True),
    ("tenure_years", "Loan tenure", 1, 30, True),
    ("collateral_value", "Collateral value", 0, 1e11, False),
    ("co_income", "Co-applicant's monthly income", 0, 1e8, False),
    ("res_assets", "Residential property value", 0, 1e11, True),
    ("com_assets", "Commercial property value", 0, 1e11, True),
    ("lux_assets", "Luxury assets value", 0, 1e11, True),
    ("bank_assets", "Bank balance & deposits", 0, 1e11, True),
]


# Home-loan-only questions (the home model's training data has these fields)
CREDIT_RECORD = {
    "clean": ("Yes", "Clean record", "No missed or defaulted payments reported to a credit bureau"),
    "issues": ("No", "Some problems", "Past defaults, settlements or serious payment delays"),
    "none": ("No record", "No credit history yet", "Never had a loan or credit card, or not sure"),
}
PROPERTY_AREA = {"Urban": "Urban (city)", "Semiurban": "Semi-urban (town / outskirts)", "Rural": "Rural (village)"}


def _to_num(s):
    if s is None:
        return None
    s = str(s).replace(",", "").replace("₹", "").strip()
    if s == "":
        return None
    return float(s)


def validate_form(form) -> tuple[dict, dict]:
    """Return (clean inputs, errors)."""
    data, errors = {}, {}
    for name, label, lo, hi, req in NUM_FIELDS:
        try:
            v = _to_num(form.get(name))
        except ValueError:
            errors[name] = f"{label} must be a number."
            continue
        if v is None:
            if req:
                errors[name] = f"{label} is required."
            continue
        if not (lo <= v <= hi):
            errors[name] = f"{label} must be between {lo:,.0f} and {hi:,.0f}."
            continue
        data[name] = v
    for name, allowed, label in (
        ("employment_type", EMPLOYMENT, "Employment type"),
        ("education", {"Graduate": 1, "Not Graduate": 1}, "Education"),
        ("loan_category", LOAN_CATEGORIES, "Loan category"),
    ):
        v = form.get(name)
        if v not in allowed:
            errors[name] = f"Please choose a {label.lower()}."
        else:
            data[name] = v
    if data.get("loan_category") == "home":
        for name, allowed, label in (("credit_record", CREDIT_RECORD, "credit record option"),
                                     ("property_area", PROPERTY_AREA, "property location")):
            v = form.get(name)
            if v not in allowed:
                errors[name] = f"Please choose a {label}."
            else:
                data[name] = v
        data.setdefault("co_income", 0.0)
    else:
        data.pop("co_income", None)
    data["purpose"] = (form.get("purpose") or "").strip()[:300]
    student = data.get("employment_type") == "student"
    if not student:
        if "monthly_income" in data and data["monthly_income"] < 1000:
            errors["monthly_income"] = "Monthly income must be between 1,000 and 100,000,000."
        if "employment_years" not in data and "employment_years" not in errors:
            errors["employment_years"] = "Years in current job/business is required."
    else:
        data.setdefault("employment_years", 0.0)
    if data.get("existing_emi") and "monthly_income" in data and data["existing_emi"] >= data["monthly_income"]:
        errors["existing_emi"] = "Existing EMIs can't be equal to or higher than your monthly income."
    cat = LOAN_CATEGORIES.get(data.get("loan_category"), {})
    if cat.get("secured") and not data.get("collateral_value"):
        errors["collateral_value"] = f"{cat.get('collateral', 'Collateral value')} is required for a {cat['label'].lower()}."
    return data, errors


def model_key_for(d: dict) -> str:
    return profiles.profile_for_category(d["loan_category"]).key


def to_model_row(d: dict, key: str | None = None) -> dict:
    """Map form inputs onto the chosen model's raw feature names."""
    key = key or model_key_for(d)
    self_emp = "Yes" if d["employment_type"] in ("self_employed", "business") else "No"
    if key == "home":
        return {
            "dependents": d["dependents"],
            "education": d["education"],
            "self_employed": self_emp,
            "applicant_income": d["monthly_income"],
            "coapplicant_income": d.get("co_income") or 0.0,
            "loan_amount": d["loan_amount"],
            "loan_term_months": d["tenure_years"] * 12,
            "credit_history": CREDIT_RECORD[d["credit_record"]][0],
            "property_area": d["property_area"],
        }
    return {
        "no_of_dependents": d["dependents"],
        "education": d["education"],
        "self_employed": self_emp,
        "income_annum": d["monthly_income"] * 12,
        "loan_amount": d["loan_amount"],
        "loan_term": d["tenure_years"],
        "cibil_score": d["cibil_score"],
        "residential_assets_value": d["res_assets"],
        "commercial_assets_value": d["com_assets"],
        "luxury_assets_value": d["lux_assets"],
        "bank_asset_value": d["bank_assets"],
    }


# form field -> raw model column, per model
MODEL_MAP = {
    "general": {"dependents": "no_of_dependents", "education": "education", "employment_type": "self_employed",
                "loan_amount": "loan_amount", "tenure_years": "loan_term", "cibil_score": "cibil_score",
                "res_assets": "residential_assets_value", "com_assets": "commercial_assets_value",
                "lux_assets": "luxury_assets_value", "bank_assets": "bank_asset_value",
                "monthly_income": "income_annum"},
    "home": {"dependents": "dependents", "education": "education", "employment_type": "self_employed",
             "monthly_income": "applicant_income", "co_income": "coapplicant_income", "loan_amount": "loan_amount",
             "tenure_years": "loan_term_months", "credit_record": "credit_history", "property_area": "property_area"},
}


def combine(model_decision: str, afford: dict, out_of_range: list) -> tuple[str, list]:
    """System recommendation = ML decision, downgraded to review by rule-based red flags.

    Rules never upgrade a rejection; they can only route a case to a human.
    """
    reasons = [f"ML model: {model_decision}."]
    rec = model_decision
    if out_of_range and rec != "Needs Further Review":
        rec = "Needs Further Review"
        reasons.append("Some details are outside the range of values the model was trained on, so its estimate is less reliable.")
    if afford["needs_review"] and rec == "Likely Approved":
        rec = "Needs Further Review"
        reasons.append("Rule-based affordability check raised red flags: " + "; ".join(afford["flags"]))
    return rec, reasons


def run_assessment(d: dict, statement: dict | None) -> Application:
    key = model_key_for(d)
    ex = explainer(key)
    row = to_model_row(d, key)
    exp = ex.explain(row).to_dict()
    # Joint home loans: lenders assess FOIR on combined (applicant + co-applicant) income.
    afford = assess(monthly_income=d["monthly_income"] + (d.get("co_income") or 0), existing_emi=d["existing_emi"],
                    loan_amount=d["loan_amount"], tenure_years=int(d["tenure_years"]),
                    category=d["loan_category"], collateral_value=d.get("collateral_value"),
                    statement=statement)
    narrative = build_narrative(exp, row, afford)
    rec, reasons = combine(exp["decision"], afford, exp["out_of_range"])
    derived = {
        "income_annum": d["monthly_income"] * 12,
        "household_monthly_income": d["monthly_income"] + (d.get("co_income") or 0),
        "self_employed_flag": row["self_employed"],
        **{k: (None if v != v else v) for k, v in exp["engineered"].items()},
        "new_emi": afford["new_emi"], "foir": afford["foir"], "existing_dti": afford["existing_dti"],
        "ltv": afford["ltv"], "monthly_surplus": afford["monthly_surplus"],
    }
    app = Application(
        user_id=current_user.id, loan_category=d["loan_category"], purpose=d.get("purpose"),
        inputs=d, derived=derived, statement=statement, model_key=key,
        model_version=ex.meta["trained_at"], probability=exp["probability"],
        model_decision=exp["decision"], recommendation=rec, recommendation_reasons=reasons,
        explanation=exp, narrative=narrative, affordability=afford, status="assessed",
    )
    db.session.add(app)
    db.session.flush()
    log(app, "assessed", f"Model estimate {exp['probability']:.0%} ({exp['decision']}); system recommendation: {rec}.")
    db.session.commit()
    return app


def log(app: Application, action: str, note: str = ""):
    db.session.add(AuditEvent(application_id=app.id, actor_id=current_user.id if current_user.is_authenticated else None,
                              action=action, note=note, created_at=datetime.now()))


def provenance(app: Application) -> dict:
    """Split every value by where it came from, and whether the ML model uses it."""
    ex = explainer(app.model_key)
    used = set(ex.selected)
    used_raw = profiles.used_raw_inputs(ex.profile, ex.selected)
    model_map = MODEL_MAP[app.model_key]
    i, dv = app.inputs, app.derived
    labels = {n: l for n, l, *_ in NUM_FIELDS} | {"employment_type": "Employment type", "education": "Education",
                                                  "loan_category": "Loan category", "purpose": "Purpose",
                                                  "credit_record": "Credit record", "property_area": "Property location"}
    money = {"monthly_income", "existing_emi", "loan_amount", "collateral_value", "res_assets", "com_assets",
             "lux_assets", "bank_assets", "co_income"}

    def fmt(k, v):
        if v is None or v == "":
            return "—"
        if k in money:
            return format_inr(v)
        if k == "employment_type":
            return EMPLOYMENT.get(v, v)
        if k == "loan_category":
            return LOAN_CATEGORIES[v]["label"]
        if k == "credit_record":
            return CREDIT_RECORD.get(v, (None, v))[1]
        if k == "property_area":
            return PROPERTY_AREA.get(v, v)
        if k == "tenure_years":
            return f"{int(v)} years"
        if isinstance(v, float) and v.is_integer():
            return f"{int(v)}"
        return v

    def use_of(k):
        m = model_map.get(k)
        if m in used:
            return "ML model"
        if m in used_raw:
            return "ML model (as a ratio)"
        if k in ("existing_emi", "loan_category", "collateral_value", "monthly_income"):
            return "Affordability rules"
        return "Officer reference only"

    supplied = []
    for k in ["age", "employment_type", "employment_years", "education", "dependents", "monthly_income", "co_income",
              "existing_emi", "cibil_score", "credit_record", "loan_category", "loan_amount", "tenure_years",
              "collateral_value", "property_area", "purpose", "res_assets", "com_assets", "lux_assets", "bank_assets"]:
        if k in i:
            supplied.append({"label": labels.get(k, k), "value": fmt(k, i[k]), "use": use_of(k)})

    calc = []
    if app.model_key == "home":
        calc.append({"label": "Household monthly income", "value": format_inr(dv.get("household_monthly_income")),
                     "use": "Display"})
    else:
        calc.append({"label": "Annual income (monthly × 12)", "value": format_inr(dv["income_annum"]),
                     "use": "ML model" if "income_annum" in used else "Display"})
    for f in ex.profile.engineered:
        if f in dv:
            calc.append({"label": FEATURE_LABELS.get(f, f), "value": format_feature(f, dv[f]),
                         "use": "ML model" if f in used else "Display"})
    calc += [
        {"label": "Estimated new EMI", "value": format_inr(dv["new_emi"]), "use": "Affordability rules"},
        {"label": "FOIR after this loan", "value": f"{dv['foir']:.0%}", "use": "Affordability rules"},
        {"label": "Monthly surplus after EMIs", "value": format_inr(dv["monthly_surplus"]), "use": "Affordability rules"},
    ]
    if dv.get("ltv") is not None:
        calc.append({"label": "Loan-to-value (LTV)", "value": f"{dv['ltv']:.0%}", "use": "Affordability rules"})
    stmt = []
    if app.statement:
        s = app.statement
        stmt = [
            {"label": "Statement period", "value": f"{s['period_start']} – {s['period_end']} ({s['months_covered']} months)"},
            {"label": "Average monthly credits", "value": format_inr(s["avg_monthly_credit"])},
            {"label": "Average monthly debits", "value": format_inr(s["avg_monthly_debit"])},
            {"label": "Salary credits / month", "value": format_inr(s["avg_monthly_salary"]) if s.get("avg_monthly_salary") else "Not detected"},
            {"label": "Recurring EMI debits detected", "value": format_inr(s["detected_emi_total"])},
            {"label": "Bounced / returned payments", "value": str(s["bounce_count"])},
        ]
    return {"supplied": supplied, "calculated": calc, "statement": stmt}


def chart_rows(app: Application, which: str = "shap", limit: int = 10):
    """Rows for the diverging bar charts, scaled to the largest absolute value."""
    exp = app.explanation
    rows = exp["shap"] if which == "shap" else exp["lime"]
    key = "contribution" if which == "shap" else "weight"
    rows = rows[:limit]
    m = max((abs(r[key]) for r in rows), default=1) or 1
    out = []
    for r in rows:
        v = r[key]
        out.append({"label": FEATURE_LABELS.get(r["feature"], r["feature"]),
                    "rule": r.get("rule"), "value": v, "width": abs(v) / m * 100, "pos": v >= 0})
    return out
