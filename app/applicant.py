"""Applicant module: dashboard, multi-step assessment, results, history, submission to officer."""
from datetime import datetime
from functools import wraps

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from ml.affordability import LOAN_CATEGORIES
from ml.statement_parser import StatementError, parse_statement

from . import services
from .models import Application, db

bp = Blueprint("applicant", __name__, url_prefix="/app")


def applicant_required(f):
    @wraps(f)
    @login_required
    def wrapper(*a, **kw):
        if current_user.is_approver:
            abort(403)
        return f(*a, **kw)
    return wrapper


def own_app(app_id) -> Application:
    a = db.session.get(Application, app_id)
    if not a or a.user_id != current_user.id:
        abort(404)
    return a


@bp.route("/")
@applicant_required
def dashboard():
    apps = current_user.applications.order_by(Application.created_at.desc()).all()
    stats = {
        "total": len(apps),
        "likely_approved": sum(a.model_decision == "Likely Approved" for a in apps),
        "submitted": sum(a.status in ("submitted", "info_requested", "approved", "rejected") for a in apps),
        "avg_prob": (sum(a.probability for a in apps) / len(apps)) if apps else None,
    }
    actions = [a for a in apps if a.status == "info_requested"]
    decided = [a for a in apps if a.status in ("approved", "rejected")][:3]
    trend = list(reversed([{"p": a.probability, "d": a.created_at, "ref": a.ref} for a in apps[:8]]))
    return render_template("applicant/dashboard.html", apps=apps[:5], stats=stats, actions=actions,
                           decided=decided, trend=trend)


@bp.route("/assess", methods=["GET", "POST"])
@applicant_required
def assess():
    errors, form = {}, {}
    if request.method == "POST":
        form = request.form.to_dict()
        data, errors = services.validate_form(request.form)
        statement = None
        f = request.files.get("statement")
        if f and f.filename:
            if not request.form.get("statement_consent"):
                errors["statement"] = "Please tick the consent box to let us analyse your statement, or remove the file."
            elif not f.filename.lower().endswith(".csv"):
                errors["statement"] = "Please upload the statement as a CSV file."
            else:
                try:
                    statement = parse_statement(f.read())   # file is never written to disk
                except StatementError as e:
                    errors["statement"] = str(e)
        if not errors:
            app = services.run_assessment(data, statement)
            return redirect(url_for("applicant.result", app_id=app.id))
        flash("Please correct the highlighted fields.", "bad")
    elif request.args.get("from"):
        prev = own_app(int(request.args["from"]))
        form = {k: (int(v) if isinstance(v, float) and v.is_integer() else v) for k, v in prev.inputs.items()}
    return render_template("applicant/assess.html", errors=errors, form=form, categories=LOAN_CATEGORIES,
                           employment=services.EMPLOYMENT, metas=services.all_metas(),
                           credit_record=services.CREDIT_RECORD, property_area=services.PROPERTY_AREA)


@bp.route("/applications/<int:app_id>")
@applicant_required
def result(app_id):
    a = own_app(app_id)
    return render_template("applicant/result.html", a=a, prov=services.provenance(a),
                           shap_rows=services.chart_rows(a, "shap"), lime_rows=services.chart_rows(a, "lime"),
                           meta=services.explainer(a.model_key).meta, events=a.events.all(), officer_view=False)


@bp.route("/applications/<int:app_id>/submit", methods=["POST"])
@applicant_required
def submit(app_id):
    a = own_app(app_id)
    if a.status not in ("assessed", "info_requested"):
        abort(400)
    consent = request.form.get("share_consent")
    if not consent:
        flash("Please confirm you agree to share this application with a loan officer.", "bad")
        return redirect(url_for("applicant.result", app_id=a.id))
    note = request.form.get("note", "").strip()[:2000]
    was_info = a.status == "info_requested"
    a.status = "submitted"
    a.submitted_at = a.submitted_at or datetime.now()
    if note:
        a.applicant_note = note
    services.log(a, "resubmitted" if was_info else "submitted", note)
    db.session.commit()
    flash("Sent to a loan officer for review. You'll see their decision here.", "good")
    return redirect(url_for("applicant.result", app_id=a.id))


@bp.route("/applications/<int:app_id>/withdraw", methods=["POST"])
@applicant_required
def withdraw(app_id):
    a = own_app(app_id)
    if a.status not in ("submitted", "info_requested"):
        abort(400)
    a.status = "withdrawn"
    services.log(a, "withdrawn", "Applicant withdrew the application.")
    db.session.commit()
    flash("Application withdrawn.", "info")
    return redirect(url_for("applicant.result", app_id=a.id))


@bp.route("/applications/<int:app_id>/delete", methods=["POST"])
@applicant_required
def delete(app_id):
    a = own_app(app_id)
    if a.status != "assessed":
        flash("Only self-assessments that haven't been sent to an officer can be deleted.", "bad")
        return redirect(url_for("applicant.result", app_id=a.id))
    db.session.delete(a)
    db.session.commit()
    flash("Assessment deleted.", "info")
    return redirect(url_for("applicant.history"))


@bp.route("/history")
@applicant_required
def history():
    q = current_user.applications
    status = request.args.get("status")
    if status in services.STATUS_META:
        q = q.filter_by(status=status)
    return render_template("applicant/history.html", apps=q.order_by(Application.created_at.desc()).all(), status=status)
