"""Flask application factory."""
from __future__ import annotations

import os
import secrets
from datetime import datetime
from pathlib import Path

import click
from flask import Flask, abort, request, session
from flask_login import LoginManager

from ml.features import format_inr, format_inr_short

from .models import User, db

login_manager = LoginManager()
login_manager.login_view = "auth.login"
login_manager.login_message = "Please log in to continue."


def _secret_key(instance: Path) -> str:
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    f = instance / "secret_key"
    if not f.exists():
        f.write_text(secrets.token_hex(32))
    return f.read_text().strip()


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__, instance_relative_config=True)
    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    app.config.update(
        SECRET_KEY=_secret_key(Path(app.instance_path)),
        SQLALCHEMY_DATABASE_URI=f"sqlite:///{Path(app.instance_path) / 'loanxai.db'}",
        MAX_CONTENT_LENGTH=3 * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
    )
    if test_config:
        app.config.update(test_config)

    db.init_app(app)
    login_manager.init_app(app)

    from .account import bp as account_bp
    from .applicant import bp as applicant_bp
    from .approver import bp as approver_bp
    from .auth import bp as auth_bp
    from .common import bp as common_bp

    for bp in (auth_bp, applicant_bp, approver_bp, account_bp, common_bp):
        app.register_blueprint(bp)

    # --- CSRF protection for every POST form (no extra dependency) ---------
    @app.before_request
    def csrf_protect():
        if request.method == "POST" and not app.config.get("TESTING_NO_CSRF"):
            token = session.get("_csrf")
            if not token or token != request.form.get("_csrf"):
                abort(400, "Form expired or invalid. Please reload the page and try again.")

    def csrf_token():
        if "_csrf" not in session:
            session["_csrf"] = secrets.token_urlsafe(32)
        return session["_csrf"]

    app.jinja_env.globals["csrf_token"] = csrf_token
    app.jinja_env.filters["inr"] = format_inr
    app.jinja_env.filters["inr_short"] = format_inr_short
    app.jinja_env.filters["pct"] = lambda v, d=0: "—" if v is None else f"{v * 100:.{d}f}%"
    app.jinja_env.filters["dt"] = lambda v: v.strftime("%d %b %Y, %I:%M %p") if isinstance(v, datetime) else v
    app.jinja_env.filters["date"] = lambda v: v.strftime("%d %b %Y") if isinstance(v, datetime) else v

    # Static lookups are registered as globals (not via a context processor) so that
    # macros imported with `{% from "_macros.html" import ... %}` can see them too.
    from ml.nl_engine import FEATURE_LABELS, format_feature

    from .services import STATUS_META
    app.jinja_env.filters["feat"] = lambda v, f: format_feature(f, v)
    app.jinja_env.globals["STATUS_META"] = STATUS_META
    app.jinja_env.globals["labels"] = FEATURE_LABELS

    @app.context_processor
    def inject():
        # Cache-busting token so browsers reload CSS/JS after they change.
        static = Path(app.static_folder)
        v = int(max((static / f).stat().st_mtime for f in ("css/app.css", "js/app.js")))
        return {"now": datetime.now(), "asset_v": v}

    @app.after_request
    def security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "same-origin")
        return resp

    with app.app_context():
        db.create_all()
        _migrate(db)

    @app.cli.command("create-approver")
    @click.option("--name", prompt=True)
    @click.option("--email", prompt=True)
    @click.option("--employee-id", prompt="Employee ID")
    @click.password_option()
    def create_approver(name, email, employee_id, password):
        """Create a loan-officer (approver) account. Approvers cannot self-register."""
        if User.query.filter_by(email=email.lower()).first():
            raise click.ClickException("A user with that email already exists.")
        u = User(name=name, email=email.lower(), role="approver", employee_id=employee_id)
        u.set_password(password)
        db.session.add(u)
        db.session.commit()
        click.echo(f"Approver {email} created.")

    return app


def _migrate(db):
    """Tiny forward-only migration for databases created before a column existed."""
    from sqlalchemy import inspect, text
    cols = {c["name"] for c in inspect(db.engine).get_columns("application")}
    if "model_key" not in cols:
        with db.engine.begin() as conn:
            conn.execute(text("ALTER TABLE application ADD COLUMN model_key VARCHAR(20) NOT NULL DEFAULT 'general'"))


@login_manager.user_loader
def load_user(uid):
    return db.session.get(User, int(uid))
