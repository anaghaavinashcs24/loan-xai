"""Approver (loan officer) module: queue, case review, decisions, analytics.

Human-in-the-loop design: the model only *recommends*. An officer records the
final decision with a mandatory reason; decisions that go against the system
recommendation are flagged as overrides and need a longer justification.
"""
from collections import Counter
from datetime import datetime, timedelta
from functools import wraps

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required
from sqlalchemy import or_

from ml.affordability import LOAN_CATEGORIES

from . import services
from .models import Application, AuditEvent, User, db

bp = Blueprint("approver", __name__, url_prefix="/officer")

QUEUE_STATUSES = ("submitted", "info_requested", "approved", "rejected", "withdrawn")
DECISIONS = {"approve": "approved", "reject": "rejected", "request_info": "info_requested"}


def approver_required(f):
    @wraps(f)
    @login_required
    def wrapper(*a, **kw):
        if not current_user.is_approver:
            abort(403)
        return f(*a, **kw)
    return wrapper


def get_case(app_id) -> Application:
    a = db.session.get(Application, app_id)
    # Self-assessments the applicant never submitted stay private.
    if not a or a.status == "assessed":
        abort(404)
    return a


@bp.route("/")
@approver_required
def dashboard():
    base = Application.query.filter(Application.status.in_(QUEUE_STATUSES))
    pending = base.filter_by(status="submitted").order_by(Application.submitted_at.asc()).all()
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    decided = base.filter(Application.status.in_(("approved", "rejected"))).all()
    stats = {
        "pending": len(pending),
        "info": base.filter_by(status="info_requested").count(),
        "decided_today": sum(1 for a in decided if a.decided_at and a.decided_at >= today),
        "override_rate": (sum(a.is_override for a in decided) / len(decided)) if decided else None,
        "oldest_wait": (datetime.now() - pending[0].submitted_at) if pending else None,
    }
    rec_counts = Counter(a.recommendation for a in pending)
    recent = (AuditEvent.query.join(Application).filter(Application.status != "assessed")
              .order_by(AuditEvent.created_at.desc()).limit(8).all())
    return render_template("approver/dashboard.html", pending=pending[:8], stats=stats,
                           rec_counts=rec_counts, recent=recent)


@bp.route("/queue")
@approver_required
def queue():
    q = Application.query.filter(Application.status.in_(QUEUE_STATUSES))
    status = request.args.get("status", "submitted")
    rec = request.args.get("rec")
    cat = request.args.get("cat")
    term = request.args.get("q", "").strip()
    if status != "all" and status in QUEUE_STATUSES:
        q = q.filter_by(status=status)
    if rec:
        q = q.filter_by(recommendation=rec)
    if cat in LOAN_CATEGORIES:
        q = q.filter_by(loan_category=cat)
    if term:
        q = q.join(User, Application.user_id == User.id).filter(
            or_(User.name.ilike(f"%{term}%"), User.email.ilike(f"%{term}%")))
    sort = request.args.get("sort", "oldest")
    order = {"oldest": Application.submitted_at.asc(), "newest": Application.submitted_at.desc(),
             "prob_low": Application.probability.asc(), "prob_high": Application.probability.desc()}.get(sort)
    apps = q.order_by(order).all()
    return render_template("approver/queue.html", apps=apps, status=status, rec=rec, cat=cat, q=term,
                           sort=sort, categories=LOAN_CATEGORIES)


@bp.route("/cases/<int:app_id>")
@approver_required
def case(app_id):
    a = get_case(app_id)
    others = (Application.query.filter(Application.user_id == a.user_id, Application.id != a.id,
                                       Application.status.in_(QUEUE_STATUSES))
              .order_by(Application.created_at.desc()).all())
    return render_template("approver/case.html", a=a, prov=services.provenance(a),
                           shap_rows=services.chart_rows(a, "shap"), lime_rows=services.chart_rows(a, "lime"),
                           meta=services.explainer(a.model_key).meta, events=a.events.all(), others=others, officer_view=True)


def _is_override(recommendation: str, decision: str) -> bool:
    return ((decision == "approved" and recommendation == "Likely Rejected")
            or (decision == "rejected" and recommendation == "Likely Approved"))


@bp.route("/cases/<int:app_id>/decide", methods=["POST"])
@approver_required
def decide(app_id):
    a = get_case(app_id)
    if a.status != "submitted":
        flash("This case isn't awaiting a decision.", "bad")
        return redirect(url_for("approver.case", app_id=a.id))
    action = request.form.get("decision")
    reason = request.form.get("reason", "").strip()
    if action not in DECISIONS:
        flash("Choose approve, reject or request more information.", "bad")
        return redirect(url_for("approver.case", app_id=a.id))
    new_status = DECISIONS[action]
    override = _is_override(a.recommendation, new_status)
    min_len = 40 if override else 15
    if len(reason) < min_len:
        flash(f"Please write a reason of at least {min_len} characters"
              f"{' (this decision goes against the system recommendation)' if override else ''}.", "bad")
        return redirect(url_for("approver.case", app_id=a.id))
    a.status = new_status
    a.officer_id = current_user.id
    a.officer_reason = reason
    if new_status in ("approved", "rejected"):
        a.officer_decision = new_status
        a.decided_at = datetime.now()
        a.is_override = override
    services.log(a, ("override_" if override else "") + new_status, reason)
    db.session.commit()
    flash({"approved": "Application approved.", "rejected": "Application rejected.",
           "info_requested": "More information requested from the applicant."}[new_status], "good")
    nxt = (Application.query.filter_by(status="submitted").order_by(Application.submitted_at.asc()).first())
    return redirect(url_for("approver.case", app_id=nxt.id) if nxt and request.form.get("next") else
                    url_for("approver.case", app_id=a.id))


@bp.route("/cases/<int:app_id>/note", methods=["POST"])
@approver_required
def note(app_id):
    a = get_case(app_id)
    text = request.form.get("note", "").strip()
    if text:
        services.log(a, "internal_note", text[:2000])
        db.session.commit()
    return redirect(url_for("approver.case", app_id=a.id) + "#audit")


@bp.route("/analytics")
@approver_required
def analytics():
    apps = Application.query.filter(Application.status.in_(QUEUE_STATUSES)).all()
    decided = [a for a in apps if a.status in ("approved", "rejected")]
    recs = ["Likely Approved", "Needs Further Review", "Likely Rejected"]
    matrix = {r: {"approved": 0, "rejected": 0} for r in recs}
    for a in decided:
        matrix.setdefault(a.recommendation, {"approved": 0, "rejected": 0})[a.status] += 1
    by_cat = Counter(LOAN_CATEGORIES[a.loan_category]["label"] for a in apps)
    by_status = Counter(services.STATUS_META[a.status]["label"] for a in apps)
    buckets = [0] * 10
    for a in apps:
        buckets[min(int(a.probability * 10), 9)] += 1
    turnaround = [(a.decided_at - a.submitted_at).total_seconds() / 3600 for a in decided if a.submitted_at and a.decided_at]
    agree = sum(1 for a in decided if not a.is_override and a.recommendation != "Needs Further Review")
    auto_eligible = sum(1 for a in decided if a.recommendation != "Needs Further Review")
    officers = Counter(a.officer.name for a in decided if a.officer)
    week = datetime.now() - timedelta(days=7)
    return render_template("approver/analytics.html", total=len(apps), decided=decided, matrix=matrix, recs=recs,
                           by_cat=by_cat, by_status=by_status, buckets=buckets,
                           avg_turnaround=(sum(turnaround) / len(turnaround)) if turnaround else None,
                           agreement=(agree / auto_eligible) if auto_eligible else None,
                           overrides=[a for a in decided if a.is_override], officers=officers,
                           last_week=sum(1 for a in apps if a.submitted_at and a.submitted_at >= week))
