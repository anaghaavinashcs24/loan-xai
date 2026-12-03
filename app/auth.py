import re

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user

from .models import User, db

bp = Blueprint("auth", __name__)
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def home_for(user):
    return url_for("approver.dashboard") if user.is_approver else url_for("applicant.dashboard")


def password_problems(pw: str) -> list[str]:
    probs = []
    if len(pw) < 8:
        probs.append("at least 8 characters")
    if not re.search(r"[A-Za-z]", pw) or not re.search(r"\d", pw):
        probs.append("both letters and numbers")
    return probs


@bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(home_for(current_user))
    errors, form = {}, {}
    if request.method == "POST":
        form = request.form
        name = form.get("name", "").strip()
        email = form.get("email", "").strip().lower()
        pw = form.get("password", "")
        if len(name) < 2:
            errors["name"] = "Please enter your full name."
        if not EMAIL_RE.match(email):
            errors["email"] = "Please enter a valid email address."
        elif User.query.filter_by(email=email).first():
            errors["email"] = "An account with this email already exists."
        probs = password_problems(pw)
        if probs:
            errors["password"] = "Password needs " + " and ".join(probs) + "."
        if pw != form.get("confirm", ""):
            errors["confirm"] = "Passwords don't match."
        if not form.get("agree"):
            errors["agree"] = "Please confirm you understand this is an educational estimate."
        if not errors:
            u = User(name=name, email=email, role="applicant", phone=form.get("phone", "").strip()[:20] or None)
            u.set_password(pw)
            db.session.add(u)
            db.session.commit()
            login_user(u)
            flash(f"Welcome, {u.first_name}! Your account is ready.", "good")
            return redirect(url_for("applicant.dashboard"))
    return render_template("auth/register.html", errors=errors, form=form)


@bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(home_for(current_user))
    error = None
    if request.method == "POST":
        u = User.query.filter_by(email=request.form.get("email", "").strip().lower()).first()
        if u and u.check_password(request.form.get("password", "")):
            login_user(u, remember=bool(request.form.get("remember")))
            nxt = request.args.get("next")
            if nxt and nxt.startswith("/") and not nxt.startswith("//"):
                return redirect(nxt)
            return redirect(home_for(u))
        error = "Email or password is incorrect."
    return render_template("auth/login.html", error=error)


@bp.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("auth.login"))
