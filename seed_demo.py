"""Create demo accounts and a few sample applications so both modules have data.

    python seed_demo.py

Demo logins (local use only - change or delete before deploying anywhere):
    Applicant : priya@example.com   / Demo@1234
    Applicant : rahul@example.com   / Demo@1234
    Officer   : officer@example.com / Officer@1234

Every application below is scored by the real trained model. These are made-up
example applicants, not real people.
"""
from datetime import datetime, timedelta

from flask_login import login_user

from app import create_app
from app import services
from app.models import Application, User, db

APPLICANTS = [
    ("Priya Sharma", "priya@example.com", "9820012345"),
    ("Rahul Verma", "rahul@example.com", "9811198765"),
]

# (applicant index, inputs, submit?, officer action)
CASES = [
    (0, dict(age=31, employment_type="salaried", employment_years=6, education="Graduate", dependents=1,
             monthly_income=95000, existing_emi=12000, cibil_score=782, loan_category="home", loan_amount=4500000,
             tenure_years=20, collateral_value=6200000, purpose="2BHK flat in Pune", co_income=40000,
             credit_record="clean", property_area="Semiurban",
             res_assets=0, com_assets=0, lux_assets=800000, bank_assets=900000), True, None),
    (0, dict(age=31, employment_type="salaried", employment_years=6, education="Graduate", dependents=1,
             monthly_income=95000, existing_emi=12000, cibil_score=782, loan_category="vehicle", loan_amount=900000,
             tenure_years=6, collateral_value=1100000, purpose="Family car",
             res_assets=0, com_assets=0, lux_assets=800000, bank_assets=900000), True, ("approve", "Strong CIBIL history and FOIR within policy. Approved subject to salary slips.")),
    (1, dict(age=27, employment_type="self_employed", employment_years=2, education="Graduate", dependents=2,
             monthly_income=45000, existing_emi=12000, cibil_score=512, loan_category="personal", loan_amount=500000,
             tenure_years=4, purpose="Clinic equipment",
             res_assets=0, com_assets=300000, lux_assets=400000, bank_assets=150000), True, None),
    (1, dict(age=27, employment_type="self_employed", employment_years=2, education="Graduate", dependents=2,
             monthly_income=45000, existing_emi=12000, cibil_score=640, loan_category="business", loan_amount=800000,
             tenure_years=6, purpose="Working capital",
             res_assets=0, com_assets=300000, lux_assets=400000, bank_assets=150000), True, ("request_info", "Please share the last 2 years of ITRs and 6 months of business bank statements.")),
    (1, dict(age=27, employment_type="self_employed", employment_years=2, education="Not Graduate", dependents=2,
             monthly_income=45000, existing_emi=0, cibil_score=715, loan_category="education", loan_amount=600000,
             tenure_years=8, purpose="MBA fees",
             res_assets=0, com_assets=0, lux_assets=200000, bank_assets=100000), False, None),
]


def main():
    app = create_app()
    with app.app_context():
        db.drop_all()
        db.create_all()
        officer = User(name="Anita Desai", email="officer@example.com", role="approver", employee_id="LO-1024")
        officer.set_password("Officer@1234")
        db.session.add(officer)
        users = []
        for name, email, phone in APPLICANTS:
            u = User(name=name, email=email, phone=phone, role="applicant")
            u.set_password("Demo@1234")
            db.session.add(u)
            users.append(u)
        db.session.commit()

        for idx, (ui, inputs, submit, action) in enumerate(CASES):
            u = users[ui]
            with app.test_request_context():
                login_user(u)
                a = services.run_assessment({k: (float(v) if isinstance(v, (int, float)) else v) for k, v in inputs.items()}, None)
                a.created_at = datetime.now() - timedelta(days=len(CASES) - idx, hours=3)
                if submit:
                    a.status = "submitted"
                    a.submitted_at = a.created_at + timedelta(minutes=20)
                    services.log(a, "submitted", "")
                db.session.commit()
                if action:
                    login_user(officer)
                    decision, reason = action
                    a.status = {"approve": "approved", "reject": "rejected", "request_info": "info_requested"}[decision]
                    a.officer_id = officer.id
                    a.officer_reason = reason
                    if decision != "request_info":
                        a.officer_decision = a.status
                        a.decided_at = a.submitted_at + timedelta(hours=5)
                    services.log(a, a.status, reason)
                    db.session.commit()
                print(f"{a.ref}: {u.name:13s} {inputs['loan_category']:9s} [{a.model_key:7s}] p={a.probability:.3f} "
                      f"model={a.model_decision:22s} rec={a.recommendation:22s} status={a.status}")
        print("\nDemo data ready. Logins: priya@example.com / Demo@1234, officer@example.com / Officer@1234")


if __name__ == "__main__":
    main()
