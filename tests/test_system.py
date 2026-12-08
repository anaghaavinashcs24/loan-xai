"""End-to-end and unit tests.   Run:  python -m unittest discover -s tests -v"""
import io
import os
import tempfile
import unittest

from ml import config
from ml.affordability import assess, emi
from ml.features import format_inr
from ml.nl_engine import NOT_CHANGEABLE, build_narrative
from ml.statement_parser import StatementError, parse_statement

GOOD = dict(age="34", employment_type="salaried", employment_years="7", education="Graduate", dependents="1",
            monthly_income="4,50,000", existing_emi="12,000", cibil_score="790", loan_category="personal",
            loan_amount="1,20,00,000", tenure_years="6", res_assets="80,00,000", com_assets="40,00,000",
            lux_assets="60,00,000", bank_assets="30,00,000", purpose="test")
HOME = dict(GOOD, loan_category="home", monthly_income="95,000", co_income="40,000", loan_amount="45,00,000",
            tenure_years="20", collateral_value="62,00,000", credit_record="clean", property_area="Semiurban",
            existing_emi="12,000")


class UnitTests(unittest.TestCase):
    def test_inr_format(self):
        self.assertEqual(format_inr(500000), "₹5,00,000")
        self.assertEqual(format_inr(12345678), "₹1,23,45,678")
        self.assertEqual(format_inr(999), "₹999")

    def test_student_applicant(self):
        from app.services import validate_form
        student = dict(GOOD, employment_type="student", employment_years="", monthly_income="0",
                       existing_emi="0", loan_category="education", loan_amount="8,00,000", tenure_years="7")
        data, errors = validate_form(student)
        self.assertEqual(errors, {})
        self.assertEqual(data["employment_type"], "student")
        r = assess(monthly_income=0, existing_emi=0, loan_amount=800000, tenure_years=7, category="education")
        self.assertTrue(r["needs_review"])
        self.assertTrue(any("No personal income" in f for f in r["flags"]))
        # non-students still need income >= 1,000 and years of employment
        _, errors = validate_form(dict(GOOD, monthly_income="0", employment_years=""))
        self.assertIn("monthly_income", errors)
        self.assertIn("employment_years", errors)

    def test_emi_formula(self):
        # ₹10 lakh at 10% for 10 years: standard EMI ≈ ₹13,215
        self.assertAlmostEqual(emi(1_000_000, 10, 120), 13215.07, places=1)

    def test_affordability_flags_high_foir(self):
        r = assess(monthly_income=45000, existing_emi=20000, loan_amount=800000, tenure_years=3, category="personal")
        self.assertGreater(r["foir"], 0.55)
        self.assertTrue(r["needs_review"])

    def test_home_ltv_cap(self):
        r = assess(monthly_income=200000, existing_emi=0, loan_amount=5_000_000, tenure_years=20,
                   category="home", collateral_value=5_500_000)
        self.assertTrue(any("LTV" in f for f in r["flags"]))   # 91% > 80% cap for 30-75 lakh

    def test_statement_parser(self):
        with open(config.ROOT / "data" / "sample_bank_statement.csv", "rb") as f:
            s = parse_statement(f.read())
        self.assertEqual(s["months_covered"], 4)
        self.assertEqual(s["detected_emi_total"], 12000)
        self.assertEqual(s["bounce_count"], 0)
        self.assertAlmostEqual(s["avg_monthly_salary"], 45000)

    def test_statement_rejects_bad_columns(self):
        with self.assertRaises(StatementError):
            parse_statement(b"a,b\n1,2\n")


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ml.explain import LoanExplainer
        cls.ex = LoanExplainer.load("general")

    def row(self, **kw):
        r = {"no_of_dependents": 1, "education": "Graduate", "self_employed": "No", "income_annum": 5_400_000,
             "loan_amount": 12_000_000, "loan_term": 6, "cibil_score": 790, "residential_assets_value": 8_000_000,
             "commercial_assets_value": 4_000_000, "luxury_assets_value": 6_000_000, "bank_asset_value": 3_000_000}
        r.update(kw)
        return r

    def test_monotone_cibil_extremes(self):
        hi = self.ex.explain(self.row(cibil_score=850), lime_samples=500)
        lo = self.ex.explain(self.row(cibil_score=320), lime_samples=500)
        self.assertGreater(hi.probability, lo.probability)
        self.assertEqual(lo.decision, "Likely Rejected")

    def test_shap_additivity(self):
        e = self.ex.explain(self.row(), lime_samples=500)
        if e.shap_units == "probability":
            total = e.shap_base + sum(r["contribution"] for r in e.shap)
            self.assertAlmostEqual(total, e.probability, places=3)

    def test_explanations_only_use_model_features(self):
        e = self.ex.explain(self.row(cibil_score=500), lime_samples=500).to_dict()
        used = set(self.ex.selected)
        self.assertTrue({r["feature"] for r in e["shap"]} <= used)
        self.assertTrue({r["feature"] for r in e["lime"]} <= used)
        n = build_narrative(e, self.row(cibil_score=500))
        for f in n["factors"]:
            self.assertIn(f["feature"], used)
        for s in n["suggestions"]:
            self.assertNotIn("guarantee approval", s["text"].lower().replace("not a guarantee", ""))
        self.assertFalse(any(f["feature"] in NOT_CHANGEABLE and "suggest" in f["text"] for f in n["factors"]))

    def test_what_if_numbers_are_real_predictions(self):
        r = self.row(cibil_score=520)
        e = self.ex.explain(r, lime_samples=500)
        for w in e.what_if:
            r2 = dict(r, **{w["feature"]: w["new_value"]})
            import pandas as pd
            p = float(self.ex.predict_proba_raw(pd.DataFrame([r2]))[0])
            self.assertAlmostEqual(p, w["probability"], places=6)
            self.assertGreater(w["probability"], e.probability)

    def test_out_of_range_warning(self):
        e = self.ex.explain(self.row(income_annum=50_000), lime_samples=500)
        self.assertTrue(any(o["feature"] == "income_annum" for o in e.out_of_range))


class HomeModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ml.explain import LoanExplainer
        cls.ex = LoanExplainer.load("home")

    def row(self, **kw):
        r = {"dependents": 1, "education": "Graduate", "self_employed": "No", "applicant_income": 95_000,
             "coapplicant_income": 40_000, "loan_amount": 4_500_000, "loan_term_months": 240,
             "credit_history": "Yes", "property_area": "Semiurban"}
        r.update(kw)
        return r

    def test_no_sensitive_or_absolute_money_inputs(self):
        banned = {"gender", "married", "applicant_income", "coapplicant_income", "loan_amount"}
        self.assertFalse(banned & set(self.ex.selected))
        self.assertEqual(self.ex.meta["profile"], "home")

    def test_credit_history_direction(self):
        good = self.ex.explain(self.row(credit_history="Yes"), lime_samples=500)
        bad = self.ex.explain(self.row(credit_history="No"), lime_samples=500)
        self.assertGreater(good.probability, bad.probability)

    def test_scale_free(self):
        """Doubling every rupee amount must not change the estimate: the model only sees ratios."""
        r = self.row()
        r2 = dict(r, applicant_income=r["applicant_income"] * 2, coapplicant_income=r["coapplicant_income"] * 2,
                  loan_amount=r["loan_amount"] * 2)
        import pandas as pd
        p1, p2 = self.ex.predict_proba_raw(pd.DataFrame([r, r2]))
        self.assertAlmostEqual(float(p1), float(p2), places=9)

    def test_shap_additivity_and_what_if(self):
        e = self.ex.explain(self.row(credit_history="No"), lime_samples=500)
        if e.shap_units == "probability":
            self.assertAlmostEqual(e.shap_base + sum(r["contribution"] for r in e.shap), e.probability, places=3)
        import pandas as pd
        for w in e.what_if:
            r2 = dict(self.row(credit_history="No"), **{w["feature"]: w["new_value"]})
            self.assertAlmostEqual(float(self.ex.predict_proba_raw(pd.DataFrame([r2]))[0]), w["probability"], places=6)

    def test_routing(self):
        from ml import profiles
        self.assertEqual(profiles.profile_for_category("home").key, "home")
        for c in ("personal", "education", "vehicle", "business"):
            self.assertEqual(profiles.profile_for_category(c).key, "general")


class AppFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app import create_app
        from app.models import User, db
        cls.tmp = tempfile.mkdtemp()
        cls.app = create_app({"SQLALCHEMY_DATABASE_URI": f"sqlite:///{os.path.join(cls.tmp, 't.db')}",
                              "TESTING": True, "TESTING_NO_CSRF": True})
        with cls.app.app_context():
            o = User(name="Officer One", email="o@test.in", role="approver")
            o.set_password("Officer123")
            db.session.add(o)
            db.session.commit()

    def client_for(self, email, pw, register=False):
        c = self.app.test_client()
        if register:
            r = c.post("/register", data=dict(name="Test User", email=email, password=pw, confirm=pw, agree="1"))
            self.assertEqual(r.status_code, 302)
        else:
            r = c.post("/login", data=dict(email=email, password=pw))
            self.assertEqual(r.status_code, 302)
        return c

    def test_full_workflow(self):
        a = self.client_for("a1@test.in", "Applicant1", register=True)
        # validation errors are reported, not crashed
        r = a.post("/app/assess", data=dict(GOOD, cibil_score="1200"))
        self.assertIn(b"CIBIL score must be between", r.data)
        # valid assessment with statement upload + consent
        data = dict(GOOD)
        with open(config.ROOT / "data" / "sample_bank_statement.csv", "rb") as f:
            data["statement"] = (io.BytesIO(f.read()), "stmt.csv")
        data["statement_consent"] = "1"
        r = a.post("/app/assess", data=data, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 302, r.data[:500])
        url = r.headers["Location"]
        app_id = int(url.rstrip("/").split("/")[-1])
        page = a.get(url)
        self.assertEqual(page.status_code, 200)
        for text in (b"System recommendation", b"SHAP contributions", b"LIME explanation", b"Affordability check",
                     b"From uploaded bank statement", b"not a lending decision"):
            self.assertIn(text, page.data)
        self.assertEqual(a.get(f"/applications/{app_id}/waterfall.png").mimetype, "image/png")

        o = self.client_for("o@test.in", "Officer123")
        # officers cannot see private self-assessments
        self.assertEqual(o.get(f"/officer/cases/{app_id}").status_code, 404)
        # applicant cannot open officer pages
        self.assertEqual(a.get("/officer/").status_code, 403)

        a.post(f"/app/applications/{app_id}/submit", data={"share_consent": "1", "note": "Please review"})
        case = o.get(f"/officer/cases/{app_id}")
        self.assertEqual(case.status_code, 200)
        self.assertIn(b"Your decision", case.data)
        self.assertIn(b"Please review", case.data)

        # short reason rejected
        o.post(f"/officer/cases/{app_id}/decide", data={"decision": "approve", "reason": "ok"})
        from app.models import Application, db
        with self.app.app_context():
            self.assertEqual(db.session.get(Application, app_id).status, "submitted")
        o.post(f"/officer/cases/{app_id}/decide", data={"decision": "request_info", "reason": "Please upload 3 salary slips."})
        a.post(f"/app/applications/{app_id}/submit", data={"share_consent": "1", "note": "Uploaded to branch."})
        o.post(f"/officer/cases/{app_id}/decide",
               data={"decision": "reject", "reason": "Testing an override path with a sufficiently long written justification."})
        with self.app.app_context():
            ap = db.session.get(Application, app_id)
            self.assertEqual(ap.status, "rejected")
            self.assertEqual(ap.is_override, ap.recommendation == "Likely Approved")
            self.assertGreaterEqual(ap.events.count(), 5)
        self.assertIn(b"Loan officer decision: Rejected", a.get(url).data)
        for path in ("/officer/", "/officer/queue?status=all", "/officer/analytics", "/about-model",
                     "/account/profile", "/account/settings"):
            self.assertEqual(o.get(path).status_code, 200, path)

    def test_home_loan_uses_home_model(self):
        a = self.client_for("h1@test.in", "Applicant4", register=True)
        r = a.post("/app/assess", data={k: v for k, v in HOME.items() if k != "credit_record"})
        self.assertIn(b"Please choose a credit record option", r.data)       # home-only question enforced
        r = a.post("/app/assess", data=HOME)
        self.assertEqual(r.status_code, 302, r.data[:500])
        app_id = int(r.headers["Location"].rstrip("/").split("/")[-1])
        from app.models import Application, db
        with self.app.app_context():
            ap = db.session.get(Application, app_id)
            self.assertEqual(ap.model_key, "home")
            self.assertNotIn("assets_to_loan", {f["feature"] for f in ap.explanation["shap"]})
        page = a.get(f"/app/applications/{app_id}")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"home loan model", page.data)
        self.assertEqual(a.get(f"/applications/{app_id}/waterfall.png").mimetype, "image/png")
        for m in ("general", "home"):
            self.assertEqual(a.get(f"/about-model?m={m}").status_code, 200)
            self.assertEqual(a.get(f"/figures/{m}/shap_bar.png").status_code, 200)

    def test_other_applicant_cannot_view(self):
        a = self.client_for("a2@test.in", "Applicant2", register=True)
        r = a.post("/app/assess", data=GOOD)
        app_id = int(r.headers["Location"].rstrip("/").split("/")[-1])
        b = self.client_for("a3@test.in", "Applicant3", register=True)
        self.assertEqual(b.get(f"/app/applications/{app_id}").status_code, 404)
        self.assertEqual(b.get(f"/applications/{app_id}/waterfall.png").status_code, 404)

    def test_csrf_enforced(self):
        self.app.config["TESTING_NO_CSRF"] = False
        try:
            r = self.app.test_client().post("/login", data={"email": "x@y.z", "password": "p"})
            self.assertEqual(r.status_code, 400)
        finally:
            self.app.config["TESTING_NO_CSRF"] = True


if __name__ == "__main__":
    unittest.main()
