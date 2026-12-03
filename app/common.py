"""Pages shared by both roles: landing, model card, figures, SHAP waterfall images."""
import json

from flask import Blueprint, Response, abort, redirect, render_template, request, send_from_directory, url_for
from flask_login import current_user, login_required

from ml import profiles
from ml.nl_engine import FEATURE_LABELS

from . import services
from .models import Application, db

bp = Blueprint("common", __name__)

FIGURES = {
    "shap_summary.png", "shap_bar.png", "roc_pr_curves.png", "confusion_matrices.png",
    "confusion_matrix_final.png", "calibration.png", "shap_waterfall_example_approved.png",
    "shap_waterfall_example_rejected.png", "lime_example.png",
}


@bp.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for("approver.dashboard") if current_user.is_approver else url_for("applicant.dashboard"))
    return render_template("index.html")


@bp.route("/about-model")
def model_card():
    key = request.args.get("m", "general")
    if key not in profiles.PROFILES:
        abort(404)
    meta = services.explainer(key).meta
    results_path = profiles.get(key).reports_dir / "training_results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    return render_template("model_card.html", meta=meta, r=results, labels=FEATURE_LABELS, key=key,
                           all_profiles=profiles.PROFILES)


@bp.route("/figures/<model>/<name>")
def figure(model, name):
    if name not in FIGURES or model not in profiles.PROFILES:
        abort(404)
    return send_from_directory(profiles.get(model).figures_dir, name, max_age=3600)


@bp.route("/applications/<int:app_id>/waterfall.png")
@login_required
def waterfall(app_id):
    a = db.session.get(Application, app_id)
    if not a:
        abort(404)
    allowed = a.user_id == current_user.id or (current_user.is_approver and a.status != "assessed")
    if not allowed:
        abort(404)
    from ml.explain import Explanation
    e = a.explanation
    exp = Explanation(probability=e["probability"], decision=e["decision"], shap_base=e["shap_base"],
                      shap_units=e["shap_units"], shap=e["shap"])
    png = services.explainer(a.model_key).waterfall_png(exp, FEATURE_LABELS)
    return Response(png, mimetype="image/png", headers={"Cache-Control": "private, max-age=86400"})


@bp.app_errorhandler(403)
@bp.app_errorhandler(404)
@bp.app_errorhandler(400)
def error(e):
    return render_template("error.html", e=e), e.code
