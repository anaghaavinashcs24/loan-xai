"""Rule-based affordability check. This is NOT part of the machine-learning model.

The training dataset has no existing-EMI, loan-category or collateral fields,
so these widely used Indian lending indicators are computed with transparent
formulas instead and shown separately from the ML prediction.

Sources and caveats (shown in the UI):
* EMI uses the standard reducing-balance annuity formula.
* Interest rates below are *indicative assumptions* for illustration, not
  quotes. Actual rates vary by lender, product and applicant.
* FOIR (Fixed Obligation to Income Ratio) limits are internal lender policies,
  commonly in the 40–60% range. They are not RBI-mandated numbers.
* Home-loan LTV ceilings follow RBI's prudential norms for individual housing
  loans (90% up to ₹30 lakh, 80% above ₹30 lakh up to ₹75 lakh, 75% above
  ₹75 lakh). Verify against the current RBI Master Circular before relying
  on them.
"""
from __future__ import annotations

from .features import format_inr

LOAN_CATEGORIES = {
    "personal": {"label": "Personal loan", "rate": 13.0, "secured": False},
    "home": {"label": "Home loan", "rate": 8.75, "secured": True, "collateral": "Property value"},
    "education": {"label": "Education loan", "rate": 10.5, "secured": False},
    "vehicle": {"label": "Vehicle loan", "rate": 9.5, "secured": True, "collateral": "Vehicle on-road price"},
    "business": {"label": "Business loan", "rate": 15.0, "secured": False},
}

FOIR_COMFORTABLE = 0.40
FOIR_STRETCHED = 0.55


def emi(principal: float, annual_rate_pct: float, months: int) -> float:
    r = annual_rate_pct / 1200
    if months <= 0:
        return 0.0
    if r == 0:
        return principal / months
    return principal * r * (1 + r) ** months / ((1 + r) ** months - 1)


def home_ltv_cap(loan_amount: float) -> float:
    if loan_amount <= 30_00_000:
        return 0.90
    if loan_amount <= 75_00_000:
        return 0.80
    return 0.75


def assess(*, monthly_income: float, existing_emi: float, loan_amount: float, tenure_years: int,
           category: str, collateral_value: float | None = None, statement: dict | None = None) -> dict:
    cat = LOAN_CATEGORIES.get(category, LOAN_CATEGORIES["personal"])
    new_emi = emi(loan_amount, cat["rate"], int(tenure_years * 12))
    total = existing_emi + new_emi
    # No income (e.g. a student): ratios are undefined, so cap them and force a human review below.
    no_income = monthly_income <= 0
    foir = total / monthly_income if not no_income else 9.99
    existing_ratio = existing_emi / monthly_income if not no_income else (9.99 if existing_emi else 0.0)
    left = monthly_income - total

    checks, flags, suggestions = [], [], []

    def add(name, value, status, detail):
        checks.append({"name": name, "value": value, "status": status, "detail": detail})

    add("Estimated new EMI", format_inr(new_emi), "info",
        f"At an assumed {cat['rate']}% yearly interest for a {cat['label'].lower()} over {tenure_years} years. Your lender's actual rate may differ.")
    add("Existing EMIs vs income (current DTI)", f"{existing_ratio:.0%}",
        "ok" if existing_ratio <= 0.30 else ("warn" if existing_ratio <= 0.50 else "bad"),
        f"You already pay {format_inr(existing_emi)} a month towards loans, out of {format_inr(monthly_income)} income.")
    status = "ok" if foir <= FOIR_COMFORTABLE else ("warn" if foir <= FOIR_STRETCHED else "bad")
    add("All EMIs vs income after this loan (FOIR)", f"{foir:.0%}", status,
        "Many Indian lenders prefer this below 40–55%. Each lender sets its own limit; RBI does not prescribe a single cap.")
    add("Money left each month after all EMIs", format_inr(left), "ok" if left > 0.4 * monthly_income and not no_income else ("warn" if left > 0 else "bad"),
        "This has to cover rent, food, school fees, insurance and savings.")

    if no_income:
        flags.append("No personal income declared, so the loan can't be serviced from the applicant's own earnings. "
                     "A loan officer will look for a co-borrower or guarantor (typical for student loans).")
        suggestions.append("Without personal income, lenders usually require a parent or guardian as co-borrower and "
                           "assess repayment on their income. (Rule-based affordability check, not the ML model.)")
    if status == "bad" and not no_income:
        flags.append("High FOIR: total EMIs would take more than 55% of monthly income.")
        suggestions.append(
            f"After this loan, your EMIs would be {foir:.0%} of your income. Closing or prepaying an existing loan, a longer "
            f"tenure, or a smaller amount would lower this. (Rule-based affordability check, not the ML model.)")
    elif status == "warn":
        suggestions.append(
            f"After this loan, your EMIs would be {foir:.0%} of your income, which is manageable but leaves a tighter budget. "
            f"(Rule-based affordability check, not the ML model.)")

    ltv = None
    if cat.get("secured") and collateral_value:
        ltv = loan_amount / collateral_value
        if category == "home":
            cap = home_ltv_cap(loan_amount)
            add("Loan-to-value (LTV)", f"{ltv:.0%}", "ok" if ltv <= cap else "bad",
                f"RBI's housing-loan LTV ceiling for this loan size is {cap:.0%} of the property value (verify the current circular).")
            if ltv > cap:
                flags.append(f"LTV {ltv:.0%} exceeds the {cap:.0%} housing-loan ceiling.")
                suggestions.append(f"For a home of {format_inr(collateral_value)}, banks can usually lend at most "
                                   f"{format_inr(cap * collateral_value)}. Plan a larger down payment. (Regulatory LTV rule, not the ML model.)")
        else:
            add("Loan-to-value (LTV)", f"{ltv:.0%}", "ok" if ltv <= 0.85 else "warn",
                "Vehicle lenders commonly finance up to about 80–90% of the on-road price.")

    if statement:
        bounces = statement.get("bounce_count", 0)
        add("Bounced / returned payments (statement)", str(bounces), "ok" if bounces == 0 else "bad",
            "Taken from the bank statement you uploaded.")
        if bounces:
            flags.append(f"{bounces} bounced or returned payment(s) in the uploaded statement.")
            suggestions.append("Your statement shows bounced or returned payments. Keep enough balance before each EMI or "
                               "auto-debit date. (Bank statement check, not the ML model.)")
        avg = statement.get("avg_monthly_credit")
        if avg and monthly_income and abs(avg - monthly_income) / monthly_income > 0.30:
            add("Declared income vs statement credits", f"{format_inr(avg)}/month credited", "warn",
                "Average monthly credits differ from your declared income by more than 30%. A loan officer may ask about this.")
            flags.append("Declared income differs from statement credits by more than 30%.")
        det = statement.get("detected_emi_total")
        if det and det > existing_emi * 1.2 + 1000:
            add("EMIs seen in statement", format_inr(det), "warn",
                "Recurring loan or EMI debits in your statement are higher than the EMIs you entered.")
            flags.append("Statement shows more EMI debits than declared.")

    needs_review = no_income or any(c["status"] == "bad" for c in checks)
    return {"category": category, "category_label": cat["label"], "assumed_rate": cat["rate"],
            "new_emi": new_emi, "foir": foir, "existing_dti": existing_ratio, "ltv": ltv,
            "monthly_surplus": left, "checks": checks, "flags": flags, "suggestions": suggestions,
            "needs_review": needs_review}
