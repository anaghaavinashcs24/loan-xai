"""Database models: users (applicant / approver), applications, audit trail."""
from __future__ import annotations

from datetime import datetime

from flask_login import UserMixin
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

db = SQLAlchemy()


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(200), unique=True, nullable=False, index=True)
    phone = db.Column(db.String(20))
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="applicant")  # applicant | approver
    employee_id = db.Column(db.String(40))
    large_text = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.now)

    applications = db.relationship("Application", backref="applicant", lazy="dynamic",
                                   foreign_keys="Application.user_id", cascade="all, delete-orphan")

    def set_password(self, pw):
        self.password_hash = generate_password_hash(pw)

    def check_password(self, pw):
        return check_password_hash(self.password_hash, pw)

    @property
    def is_approver(self):
        return self.role == "approver"

    @property
    def first_name(self):
        return self.name.split()[0] if self.name else ""


class Application(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False, index=True)
    created_at = db.Column(db.DateTime, default=datetime.now)
    loan_category = db.Column(db.String(20), nullable=False)
    purpose = db.Column(db.String(300))

    # Provenance-separated data
    inputs = db.Column(db.JSON, nullable=False)        # supplied by the applicant
    derived = db.Column(db.JSON, nullable=False)       # calculated by the system
    statement = db.Column(db.JSON)                     # derived from uploaded statement (summary only)

    # Model output
    model_key = db.Column(db.String(20), nullable=False, default="general")   # which trained model scored it
    model_version = db.Column(db.String(40))
    probability = db.Column(db.Float)
    model_decision = db.Column(db.String(40))          # Likely Approved / Likely Rejected / Needs Further Review
    recommendation = db.Column(db.String(40))          # after rule-based checks
    recommendation_reasons = db.Column(db.JSON)
    explanation = db.Column(db.JSON)
    narrative = db.Column(db.JSON)
    affordability = db.Column(db.JSON)

    # Workflow
    status = db.Column(db.String(20), default="assessed", index=True)
    # assessed -> submitted -> (info_requested <-> submitted) -> approved | rejected ; withdrawn
    submitted_at = db.Column(db.DateTime)
    applicant_note = db.Column(db.Text)
    officer_id = db.Column(db.Integer, db.ForeignKey("user.id"))
    officer = db.relationship("User", foreign_keys=[officer_id])
    officer_decision = db.Column(db.String(20))
    officer_reason = db.Column(db.Text)
    decided_at = db.Column(db.DateTime)
    is_override = db.Column(db.Boolean, default=False)

    events = db.relationship("AuditEvent", backref="application", lazy="dynamic",
                             order_by="AuditEvent.created_at", cascade="all, delete-orphan")

    @property
    def ref(self):
        return f"LA-{self.created_at:%y%m}-{self.id:05d}"


class AuditEvent(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    application_id = db.Column(db.Integer, db.ForeignKey("application.id"), nullable=False, index=True)
    actor_id = db.Column(db.Integer, db.ForeignKey("user.id"))
    actor = db.relationship("User")
    action = db.Column(db.String(40), nullable=False)
    note = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.now)
