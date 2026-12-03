"""Natural-language explanation engine.

Turns SHAP contributions (direction + strength), LIME rules, the model-checked
what-if scenarios and the rule-based affordability check into plain English.

Rules this module follows:
* Only features the model actually used can appear as reasons.
* Direction (helped / hurt) always comes from the SHAP sign for this applicant.
* Suggestions for model features are only given when a what-if re-run of the
  model showed the change would raise the estimate, and never as a guarantee.
* Non-changeable attributes (dependents, education, employment type) never
  get a "fix this" suggestion.
"""
from __future__ import annotations

from .features import format_inr, format_inr_short

FEATURE_LABELS = {
    "cibil_score": "CIBIL score",
    "loan_term": "Loan tenure",
    "loan_amount": "Loan amount requested",
    "income_annum": "Annual income",
    "no_of_dependents": "Number of dependents",
    "education": "Education",
    "self_employed": "Employment type",
    "residential_assets_value": "Residential property value",
    "commercial_assets_value": "Commercial property value",
    "luxury_assets_value": "Luxury assets (car, jewellery, etc.)",
    "bank_asset_value": "Bank balance & deposits",
    "loan_to_income": "Loan size vs. income",
    "total_assets": "Total assets",
    "assets_to_loan": "Assets vs. loan size",
    "annual_principal_to_income": "Yearly repayment vs. income",
    # home-loan model
    "dependents": "Number of dependents",
    "applicant_income": "Your monthly income",
    "coapplicant_income": "Co-applicant's monthly income",
    "loan_term_months": "Loan tenure",
    "credit_history": "Credit record",
    "property_area": "Property location",
    "instalment_to_income": "Monthly repayment vs. income",
    "coapplicant_share": "Co-applicant's share of income",
    # fairness-audit only (never model inputs)
    "gender": "Gender",
    "married": "Marital status",
}

# How derived values are displayed: x = "2.4×", pct = "18%", inr = "₹5,00,000"
FEATURE_FORMAT = {
    "loan_to_income": "x", "assets_to_loan": "x", "total_assets": "inr",
    "annual_principal_to_income": "pct", "instalment_to_income": "pct", "coapplicant_share": "pct",
}

NOT_CHANGEABLE = {"no_of_dependents", "dependents", "education", "self_employed", "property_area"}

# Model feature -> raw input that a what-if scenario varies to test a suggestion
TESTED_BY = {
    "cibil_score": "cibil_score", "loan_amount": "loan_amount", "loan_to_income": "loan_amount",
    "annual_principal_to_income": "loan_amount", "instalment_to_income": "loan_amount",
    "loan_term": "loan_term", "loan_term_months": "loan_term_months",
    "credit_history": "credit_history", "coapplicant_share": "coapplicant_income",
}


def format_feature(feature: str, value) -> str:
    kind = FEATURE_FORMAT.get(feature)
    if value is None or (isinstance(value, float) and value != value):
        return "—"
    if kind == "x":
        return f"{value:.2f}×"
    if kind == "pct":
        return f"{value:.0%}"
    if kind == "inr":
        return format_inr(value)
    return str(value)


def _cibil_band(v):
    if v >= 750:
        return "excellent"
    if v >= 700:
        return "good"
    if v >= 650:
        return "fair"
    if v >= 550:
        return "below what most lenders prefer"
    return "low"


def describe(feature: str, value, helped: bool) -> str:
    """One plain-English sentence for a feature, its value and its direction."""
    v = value
    if feature == "cibil_score":
        band = _cibil_band(v)
        if helped:
            return (f"Your CIBIL score of {int(v)} is {band}. It suggests you have repaid past loans and "
                    f"credit cards on time, which made the biggest positive difference.")
        return (f"Your CIBIL score of {int(v)} is {band}. A lower score usually means late or missed payments "
                f"in the past, or very little credit history, so lenders see more risk.")
    if feature == "loan_term":
        if helped:
            return (f"The repayment period you chose ({int(v)} years) is one that was more often approved "
                    f"for similar applicants in the data the model learned from.")
        return (f"The repayment period you chose ({int(v)} years) was less often approved for similar "
                f"applicants in the data the model learned from.")
    if feature == "loan_amount":
        if helped:
            return f"The amount you asked for ({format_inr_short(v)}) is moderate compared to your overall finances."
        return f"The amount you asked for ({format_inr_short(v)}) is large compared to your overall finances."
    if feature == "income_annum":
        m = v / 12
        if helped:
            return f"Your income of about {format_inr(m)} a month ({format_inr_short(v)} a year) supports this loan."
        return f"Your income of about {format_inr(m)} a month ({format_inr_short(v)} a year) is on the lower side for this loan."
    if feature == "loan_to_income":
        if helped:
            return f"The loan is {v:.1f} times your yearly income, which looks manageable."
        return (f"The loan is {v:.1f} times your yearly income. That is high, so repaying it could "
                f"stretch your monthly budget.")
    if feature == "annual_principal_to_income":
        pct = v * 100
        if helped:
            return (f"Repaying the loan amount over your tenure needs about {pct:.0f}% of your yearly income "
                    f"(before interest), which leaves room for other expenses.")
        return (f"Repaying the loan amount over your tenure needs about {pct:.0f}% of your yearly income "
                f"before interest is even added, which may leave little for other expenses.")
    if feature in ("total_assets", "assets_to_loan") or feature.endswith("assets_value"):
        if feature == "assets_to_loan":
            amount = f"about {v:.1f} times the loan amount"
        else:
            amount = format_inr_short(v)
        what = FEATURE_LABELS[feature].lower()
        if helped:
            return f"Your {what} ({amount}) gives the lender extra confidence that the loan can be repaid."
        return f"Your {what} ({amount}) offers limited backing compared to the loan you asked for."
    if feature == "credit_history":
        if v == "Yes":
            return ("Your credit record meets lenders' usual guidelines (no reported defaults or serious delays). "
                    "In past home-loan decisions this was the strongest positive signal." if helped else
                    "Your credit record meets lenders' usual guidelines, but in this case it did not lift the estimate.")
        if v == "No":
            return ("Your credit record does not meet lenders' usual guidelines, for example because of past defaults or "
                    "serious payment delays. In past home-loan decisions this was the most common reason for rejection.")
        return ("You don't have a credit record yet, so the lender has less history to judge repayment by."
                + (" In past decisions this group was still often approved." if helped else ""))
    if feature == "property_area":
        area = {"Urban": "an urban", "Semiurban": "a semi-urban", "Rural": "a rural"}.get(str(v), str(v))
        return (f"The property is in {area} area. In the home-loan data, applications for such properties were "
                f"approved {'more' if helped else 'less'} often than average.")
    if feature == "loan_term_months":
        yrs = v / 12
        return (f"The repayment period you chose ({yrs:.0f} years) was {'more' if helped else 'less'} often approved "
                f"for similar home-loan applicants in the data the model learned from.")
    if feature == "instalment_to_income":
        pct = v * 100
        if helped:
            return (f"Repaying the loan needs about {pct:.0f}% of your household's monthly income before interest, "
                    f"which looks manageable.")
        return (f"Repaying the loan needs about {pct:.0f}% of your household's monthly income before interest is even "
                f"added, which may leave little for other expenses.")
    if feature == "coapplicant_share":
        if v <= 0:
            return ("There is no co-applicant income, so the whole repayment depends on one earner."
                    if not helped else "Applying alone did not count against you here.")
        return (f"A co-applicant brings in about {v:.0%} of the household income, which "
                f"{'spreads the repayment load' if helped else 'did not lift the estimate in this case'}.")
    if feature in ("no_of_dependents", "dependents"):
        if helped:
            return f"Your number of dependents ({int(v)}) did not count against you."
        return f"Supporting {int(v)} dependent(s) means higher household expenses, which slightly weakened the application."
    if feature == "education":
        return f"Your education ({v}) {'slightly helped' if helped else 'slightly weakened'} the estimate in this dataset."
    if feature == "self_employed":
        kind = "self-employed" if str(v).lower() == "yes" else "salaried"
        return f"Being {kind} {'slightly helped' if helped else 'slightly weakened'} the estimate in this dataset."
    return f"{FEATURE_LABELS.get(feature, feature)} {'helped' if helped else 'weakened'} the application."


def _suggestion_for(feature, what_if_by_feat, raw):
    w = what_if_by_feat.get(feature)
    if feature in NOT_CHANGEABLE:
        return None
    if feature == "cibil_score":
        base = ("Pay every EMI and credit-card bill on time, keep card spending well below the limit, avoid "
                "applying for many loans at once, and check your free CIBIL report for errors. Scores improve "
                "over months, not days.")
    elif feature in ("loan_amount", "loan_to_income", "annual_principal_to_income", "instalment_to_income"):
        base = "Consider asking for a smaller loan amount, or adding a down payment from savings."
    elif feature in ("loan_term", "loan_term_months"):
        base = "Consider a different repayment tenure."
    elif feature == "credit_history":
        base = ("Repay every EMI and card bill on time, settle any overdue accounts and keep the no-dues letter, and "
                "check your CIBIL report for errors. A credit record improves over months, not days.")
    elif feature == "coapplicant_share":
        base = ("Home loans often have an earning co-applicant such as a spouse or parent, which adds to the household "
                "income the lender counts.")
    elif feature in ("total_assets", "assets_to_loan") or feature.endswith("assets_value"):
        return ("If you own property, deposits or other assets that you didn't enter, include them. Only declare "
                "assets you can document.")
    else:
        return None
    # For model-tested features we only suggest when the re-scored model agrees.
    w = what_if_by_feat.get(TESTED_BY[feature])
    if w is None:
        return None
    return (f"{base} In our model, keeping everything else the same, \"{w['label']}\" moves the estimated "
            f"approval chance from {raw['_p']:.0%} to {w['probability']:.0%}. This is an estimate, not a guarantee.")


def build_narrative(exp: dict, raw: dict, afford: dict | None = None, top_k: int = 5) -> dict:
    """Return everything the result page needs, in plain language."""
    p = exp["probability"]
    decision = exp["decision"]
    shap_rows = exp["shap"]
    total = sum(abs(r["contribution"]) for r in shap_rows) or 1.0
    raw = dict(raw, _p=p)
    wif = {w["feature"]: w for w in exp.get("what_if", [])}

    factors = []
    for r in shap_rows[:top_k]:
        if abs(r["contribution"]) < 1e-4:
            continue
        helped = r["contribution"] > 0
        share = abs(r["contribution"]) / total
        factors.append({
            "feature": r["feature"],
            "label": FEATURE_LABELS.get(r["feature"], r["feature"]),
            "helped": helped,
            "strength": "Major" if share >= 0.35 else ("Moderate" if share >= 0.12 else "Minor"),
            "share": share,
            "text": describe(r["feature"], r["value"], helped),
        })
    positives = [f for f in factors if f["helped"]]
    negatives = [f for f in factors if not f["helped"]]

    suggestions = []
    seen = set()
    for f in negatives:
        s = _suggestion_for(f["feature"], wif, raw)
        if s and s not in seen:
            seen.add(s)
            suggestions.append({"source": "model", "text": s, "about": f["label"]})
    # A what-if scenario can help even when that feature wasn't among the negatives.
    covered = {TESTED_BY.get(f["feature"]) for f in negatives}
    for feat, w in wif.items():
        if feat in covered:
            continue
        if w["delta"] >= 0.05 and decision != "Likely Approved":
            suggestions.append({"source": "model", "about": FEATURE_LABELS.get(feat, feat),
                                "text": f"In our model, \"{w['label']}\" would move the estimated approval chance from "
                                        f"{p:.0%} to {w['probability']:.0%} (other details unchanged). This is an estimate, not a guarantee."})
    if afford:
        for s in afford.get("suggestions", []):
            suggestions.append({"source": "rules", "text": s, "about": "Affordability check"})

    if decision == "Likely Approved":
        headline = "Your application looks likely to be approved."
    elif decision == "Likely Rejected":
        headline = "Your application looks likely to be rejected in its current form."
    else:
        headline = "Your application is borderline, so a loan officer needs to review it."

    not_changeable = [f["label"] for f in negatives if f["feature"] in NOT_CHANGEABLE]

    caveats = []
    asset_neg = any(f["feature"] in ("assets_to_loan", "total_assets") or f["feature"].endswith("assets_value")
                    for f in negatives)
    if afford and afford.get("category") in ("home", "vehicle") and asset_neg:
        caveats.append("The ML model only counts assets you already own. It does not count the "
                       f"{'property' if afford['category'] == 'home' else 'vehicle'} this loan would buy. "
                       "Lenders treat that as security for a secured loan; see the loan-to-value check in the "
                       "Affordability tab.")

    return {
        "headline": headline,
        "probability_text": (f"Model estimate: {p:.0%} chance of approval. This is a statistical estimate based on past "
                             f"applications in the training data. It is not a promise or a lender's decision."),
        "factors": factors,
        "positives": positives,
        "negatives": negatives,
        "suggestions": suggestions,
        "not_changeable_note": (f"{', '.join(not_changeable)} can't be changed quickly, so there is no suggestion for "
                                f"{'it' if len(not_changeable) == 1 else 'them'}.") if not_changeable else None,
        "agreement_text": _agreement_text(exp.get("agreement", {})),
        "caveats": caveats,
    }


def _agreement_text(a):
    if not a:
        return ""
    s = FEATURE_LABELS.get(a["shap_top"][0], a["shap_top"][0]) if a.get("shap_top") else "?"
    l = FEATURE_LABELS.get(a["lime_top"][0], a["lime_top"][0]) if a.get("lime_top") else "?"
    if a.get("top_feature_match"):
        return f"Both explanation methods (SHAP and LIME) agree that the most important factor is: {s}."
    return (f"The two explanation methods rank factors differently: SHAP puts {s} first, LIME puts {l} first. "
            f"Treat the lower-ranked factors with some caution.")
