"""Consent-based bank-statement analysis (CSV export only).

The app never asks for net-banking user IDs, passwords, PINs or OTPs. The
applicant downloads a CSV statement from their own bank and uploads it. Only
the derived summary below is stored; the uploaded file is discarded right
after parsing.

Expected columns (case-insensitive, common aliases accepted):
    date, description/narration, debit/withdrawal, credit/deposit, balance (optional)
"""
from __future__ import annotations

import io
import re

import pandas as pd

ALIASES = {
    "date": ["date", "txn date", "transaction date", "value date"],
    "description": ["description", "narration", "particulars", "remarks", "details"],
    "debit": ["debit", "withdrawal", "withdrawal amt", "withdrawal amount", "dr", "debit amount"],
    "credit": ["credit", "deposit", "deposit amt", "deposit amount", "cr", "credit amount"],
    "balance": ["balance", "closing balance", "closing bal"],
}
EMI_PAT = re.compile(r"\b(emi|loan|nach|ecs|ach d|si-|standing instruction)\b", re.I)
BOUNCE_PAT = re.compile(r"(bounce|return|insufficient|dishono|reversal chg|chq ret|ecs ret|nach ret)", re.I)
SALARY_PAT = re.compile(r"\b(salary|sal cr|payroll)\b", re.I)
MAX_BYTES = 2 * 1024 * 1024


class StatementError(ValueError):
    pass


def _find(cols, key):
    for c in cols:
        if c.strip().lower() in ALIASES[key]:
            return c
    return None


def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.replace("₹", "").str.strip()
                         .replace({"": None, "nan": None, "-": None}), errors="coerce").fillna(0.0)


def parse_statement(data: bytes) -> dict:
    if len(data) > MAX_BYTES:
        raise StatementError("File is larger than 2 MB.")
    try:
        df = pd.read_csv(io.BytesIO(data))
    except Exception as e:  # noqa: BLE001
        raise StatementError(f"Could not read the CSV file: {e}") from e
    cols = {k: _find(df.columns, k) for k in ALIASES}
    missing = [k for k in ("date", "description", "debit", "credit") if cols[k] is None]
    if missing:
        raise StatementError(f"Missing column(s): {', '.join(missing)}. Expected date, description, debit, credit.")
    d = pd.DataFrame({
        "date": pd.to_datetime(df[cols["date"]], errors="coerce", dayfirst=True),
        "desc": df[cols["description"]].astype(str),
        "debit": _num(df[cols["debit"]]),
        "credit": _num(df[cols["credit"]]),
    }).dropna(subset=["date"])
    if d.empty:
        raise StatementError("No rows with a valid date were found.")
    d["month"] = d["date"].dt.to_period("M")
    months = max(d["month"].nunique(), 1)

    emi_rows = d[(d.debit > 0) & d.desc.str.contains(EMI_PAT)]
    # An EMI is a debit that recurs in at least half the months with a similar amount.
    emi_total = 0.0
    if not emi_rows.empty:
        emi_rows = emi_rows.assign(amt=emi_rows.debit.round(-2))
        rec = emi_rows.groupby("amt")["month"].nunique()
        recurring = rec[rec >= max(2, months // 2)].index
        emi_total = float(sum(recurring))

    salary = d[(d.credit > 0) & d.desc.str.contains(SALARY_PAT)]
    return {
        "period_start": d.date.min().strftime("%d %b %Y"),
        "period_end": d.date.max().strftime("%d %b %Y"),
        "months_covered": int(months),
        "transactions": int(len(d)),
        "avg_monthly_credit": float(d.credit.sum() / months),
        "avg_monthly_debit": float(d.debit.sum() / months),
        "avg_monthly_salary": float(salary.credit.sum() / months) if not salary.empty else None,
        "detected_emi_total": emi_total,
        "bounce_count": int(d.desc.str.contains(BOUNCE_PAT).sum()),
    }
