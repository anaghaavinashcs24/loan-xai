"""Profile and settings shared by applicants and approvers."""
from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, logout_user

from .auth import password_problems
from .models import db

bp = Blueprint("account", __name__, url_prefix="/account")


@bp.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    errors = {}
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        if len(name) < 2:
            errors["name"] = "Please enter your full name."
        else:
            current_user.name = name
            current_user.phone = request.form.get("phone", "").strip()[:20] or None
            db.session.commit()
            flash("Profile updated.", "good")
            return redirect(url_for("account.profile"))
    stats = None
    if not current_user.is_approver:
        apps = current_user.applications.all()
        stats = {"total": len(apps), "submitted": sum(a.submitted_at is not None for a in apps)}
    return render_template("account/profile.html", errors=errors, stats=stats)


@bp.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    errors = {}
    if request.method == "POST":
        section = request.form.get("section")
        if section == "display":
            current_user.large_text = bool(request.form.get("large_text"))
            db.session.commit()
            flash("Display settings saved.", "good")
            return redirect(url_for("account.settings"))
        if section == "password":
            if not current_user.check_password(request.form.get("current", "")):
                errors["current"] = "Current password is incorrect."
            new = request.form.get("new", "")
            probs = password_problems(new)
            if probs:
                errors["new"] = "Password needs " + " and ".join(probs) + "."
            elif new != request.form.get("confirm", ""):
                errors["confirm"] = "Passwords don't match."
            if not errors:
                current_user.set_password(new)
                db.session.commit()
                flash("Password changed.", "good")
                return redirect(url_for("account.settings"))
        if section == "delete" and not current_user.is_approver:
            if request.form.get("confirm_text") != "DELETE":
                errors["delete"] = "Type DELETE in capital letters to confirm."
            elif not current_user.check_password(request.form.get("password", "")):
                errors["delete"] = "Password is incorrect."
            else:
                u = current_user._get_current_object()
                logout_user()
                db.session.delete(u)
                db.session.commit()
                flash("Your account and all your assessments have been deleted.", "info")
                return redirect(url_for("auth.login"))
    return render_template("account/settings.html", errors=errors)
