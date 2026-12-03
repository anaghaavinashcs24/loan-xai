"""Train, compare, select, evaluate and save the loan-approval models (one per profile).

Run:  python -m ml.train                  (both models, full search; ~10 min)
      python -m ml.train --model home     (one model)
      python -m ml.train --quick          (fewer search iterations, for testing)

Leakage controls
----------------
* Stateless cleaning (dedupe, invalid values -> NaN, unit fixes) happens before the split.
* Every learned step (imputation, winsorising, scaling, encoding, feature
  selection, hyper-parameter search, decision thresholds, model choice) uses the
  TRAINING split only, via cross-validation. The test split is touched once, at
  the end, for reporting.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import sklearn  # noqa: E402
from catboost import CatBoostClassifier  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from scipy.stats import loguniform, randint, uniform  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay, accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, make_scorer, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (  # noqa: E402
    RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from . import config, profiles  # noqa: E402
from .explain import ColumnSelector, LoanExplainer, compare_rankings  # noqa: E402
from .features import Winsorizer  # noqa: E402
from .nl_engine import FEATURE_LABELS  # noqa: E402

RS = config.RANDOM_STATE
CV = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=RS)


# ----------------------------------------------------------------- helpers
def false_approval_rate(y_true, y_pred):
    """Share of truly rejected applications that the model would approve (FPR)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return fp / (fp + tn) if (fp + tn) else 0.0


def false_rejection_rate(y_true, y_pred):
    """Share of truly approved applications that the model would reject (FNR)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return fn / (fn + tp) if (fn + tp) else 0.0


SCORING = {
    "roc_auc": "roc_auc",
    "f1": "f1",
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "false_approval_rate": make_scorer(false_approval_rate, greater_is_better=False),
}


def make_preprocessor(features, categorical):
    num = [f for f in features if f not in categorical]
    cat = [f for f in features if f in categorical]
    steps = []
    if num:
        steps.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clip", Winsorizer(0.01, 0.99)),
            ("scale", StandardScaler()),
        ]), num))
    if cat:
        steps.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)),
        ]), cat))
    return ColumnTransformer(steps, verbose_feature_names_out=False)


def make_pipeline(profile, features, model):
    return Pipeline([
        ("features", profile.builder()),
        ("select", ColumnSelector(features)),
        ("prep", make_preprocessor(features, profile.raw_categorical)),
        ("model", model),
    ])


def candidate_models():
    """(name, estimator, param distributions, interpretability rank: lower = simpler)."""
    return [
        ("Logistic Regression", LogisticRegression(max_iter=5000, random_state=RS), {
            "model__C": loguniform(1e-3, 1e2),
            "model__class_weight": [None, "balanced"],
        }, 0),
        ("Decision Tree", DecisionTreeClassifier(random_state=RS), {
            "model__max_depth": randint(2, 12),
            "model__min_samples_leaf": randint(1, 40),
            "model__criterion": ["gini", "entropy"],
            "model__class_weight": [None, "balanced"],
        }, 1),
        ("Random Forest", RandomForestClassifier(random_state=RS, n_jobs=-1), {
            "model__n_estimators": randint(150, 500),
            "model__max_depth": [None, 4, 6, 10, 16],
            "model__min_samples_leaf": randint(1, 20),
            "model__max_features": ["sqrt", 0.5, 0.8],
            "model__class_weight": [None, "balanced"],
        }, 2),
        ("LightGBM", LGBMClassifier(random_state=RS, verbose=-1), {
            "model__n_estimators": randint(100, 600),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__num_leaves": randint(4, 64),
            "model__min_child_samples": randint(5, 60),
            "model__subsample": uniform(0.6, 0.4),
            "model__subsample_freq": [1],
            "model__colsample_bytree": uniform(0.6, 0.4),
            "model__reg_lambda": loguniform(1e-3, 10),
            "model__class_weight": [None, "balanced"],
        }, 3),
        ("XGBoost", XGBClassifier(random_state=RS, eval_metric="logloss", n_jobs=-1), {
            "model__n_estimators": randint(100, 600),
            "model__learning_rate": loguniform(0.01, 0.2),
            "model__max_depth": randint(2, 8),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.6, 0.4),
            "model__min_child_weight": randint(1, 10),
            "model__reg_lambda": loguniform(1e-3, 10),
        }, 3),
        # CatBoost can't take auto_class_weights=None via set_params, so the search
        # space is two grids: one without class weighting and one with it.
        ("CatBoost", CatBoostClassifier(random_state=RS, verbose=0, thread_count=-1, allow_writing_files=False), [
            dict(_CATBOOST_SPACE),
            dict(_CATBOOST_SPACE, model__auto_class_weights=["Balanced"]),
        ], 4),
    ]


_CATBOOST_SPACE = {
    "model__iterations": randint(200, 700),
    "model__learning_rate": loguniform(0.01, 0.2),
    "model__depth": randint(3, 8),
    "model__l2_leaf_reg": loguniform(1, 10),
}


def test_metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat), "f1": f1_score(y, yhat),
        "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "false_approval_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "false_rejection_rate": fn / (fn + tp) if (fn + tp) else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def review_band(y, p, target):
    """Pick [low, high] so that outside the band OOF precision >= target."""
    hi_grid = np.linspace(0.5, 0.99, 50)
    hi = next((t for t in hi_grid if (p >= t).sum() > 0 and y[p >= t].mean() >= target), 0.99)
    lo_grid = np.linspace(0.5, 0.01, 50)
    lo = next((t for t in lo_grid if (p <= t).sum() > 0 and (1 - y[p <= t]).mean() >= target), 0.01)
    lo = min(lo, hi - 0.02)
    return float(round(lo, 3)), float(round(hi, 3))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------- main
def train_profile(profile: profiles.Profile, quick=False):
    n_iter = 6 if quick else 30
    for d in (profile.models_dir, profile.reports_dir, profile.figures_dir, config.DATA_PROCESSED):
        d.mkdir(parents=True, exist_ok=True)
    logfile = open(profile.reports_dir / "training_log.txt", "w", encoding="utf-8")

    def plog(msg):
        log(f"[{profile.key}] {msg}")
        logfile.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")

    def savefig(name):
        plt.tight_layout()
        plt.savefig(profile.figures_dir / name, dpi=130, bbox_inches="tight")
        plt.close("all")

    # 1. Load + stateless cleaning ------------------------------------------------
    clean_report = {}
    df = profile.loader(clean_report)
    df.to_csv(config.DATA_PROCESSED / f"{profile.key}_clean.csv", index=False)
    X = df[profile.raw_features]
    y = df["y"].to_numpy()
    plog(f"cleaned data: {clean_report}")

    # 2. Split (stratified, held-out test set untouched until step 7) ------------
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y, random_state=RS)
    plog(f"train={len(X_tr)} test={len(X_te)}  approved share train={y_tr.mean():.3f}")

    # 3. Feature selection on the training split only ------------------------------
    # Permutation importance (drop in ROC-AUC) on each CV validation fold of a
    # random forest that sees every candidate feature. Permuting a raw column also
    # changes the ratios derived from it, so importance is measured on raw inputs.
    plog("feature selection (permutation importance inside CV)...")

    def rf():
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=RS, n_jobs=-1)

    imps = []
    for a, b in CV.split(X_tr, y_tr):
        pipe = make_pipeline(profile, profile.all_candidates, rf())
        pipe.fit(X_tr.iloc[a], y_tr[a])
        r = permutation_importance(pipe, X_tr.iloc[b], y_tr[b], scoring="roc_auc",
                                   n_repeats=5, random_state=RS, n_jobs=-1)
        imps.append(pd.Series(r.importances_mean, index=X_tr.columns))
    imp = pd.concat(imps, axis=1)
    fs = pd.DataFrame({"mean_auc_drop": imp.mean(axis=1), "std": imp.std(axis=1)}).sort_values("mean_auc_drop", ascending=False)
    keep_raw = [c for c in fs.index[fs["mean_auc_drop"] > 0.001] if c in profile.candidate_raw]
    if not keep_raw:                         # always keep the single strongest candidate
        keep_raw = [next(c for c in fs.index if c in profile.candidate_raw)]

    # Engineered ratios: kept only if adding them improves CV AUC on top of keep_raw
    def cv_auc(feats):
        return cross_val_score(make_pipeline(profile, feats, rf()), X_tr, y_tr, cv=CV, scoring="roc_auc").mean()

    base_auc = cv_auc(keep_raw)
    selected = list(keep_raw)
    eng_report = {}
    for f in profile.engineered:
        auc = cv_auc(selected + [f])
        eng_report[f] = {"cv_auc_with": float(auc), "cv_auc_without": float(base_auc)}
        if auc > base_auc + 0.0005:
            selected.append(f)
            base_auc = auc
    full_auc = cv_auc(profile.all_candidates)
    plog(f"selected features: {selected}  (CV AUC {base_auc:.4f} vs all candidates {full_auc:.4f})")
    fs_report = {
        "method": "Permutation importance (ROC-AUC drop) on 5 CV validation folds, training split only; "
                  "candidate raw features kept if mean drop > 0.001; engineered ratios kept only if they raise CV AUC.",
        "raw_importance": fs.round(5).to_dict(orient="index"),
        "candidate_raw": profile.candidate_raw,
        "engineered_tests": eng_report,
        "selected": selected, "cv_auc_selected": float(base_auc), "cv_auc_all_features": float(full_auc),
    }

    # 4. Model comparison with tuning (CV on training split) ----------------------
    rows, fitted = [], {}
    for name, est, params, interp in candidate_models():
        plog(f"tuning {name} ({n_iter} iterations x {config.CV_FOLDS} folds)...")
        search = RandomizedSearchCV(make_pipeline(profile, selected, est), params, n_iter=n_iter, cv=CV,
                                    scoring=SCORING, refit="roc_auc", random_state=RS,
                                    n_jobs=1 if name == "CatBoost" else -1)
        search.fit(X_tr, y_tr)
        i = search.best_index_
        res = search.cv_results_
        row = {"model": name, "interpretability_rank": interp,
               "best_params": {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                               for k, v in search.best_params_.items()}}
        for m in SCORING:
            sign = -1 if m == "false_approval_rate" else 1
            row[f"cv_{m}"] = float(sign * res[f"mean_test_{m}"][i])
            row[f"cv_{m}_std"] = float(res[f"std_test_{m}"][i])
        rows.append(row)
        fitted[name] = search.best_estimator_
        plog(f"  {name}: CV AUC={row['cv_roc_auc']:.4f} F1={row['cv_f1']:.4f} FAR={row['cv_false_approval_rate']:.4f}")
    cv_table = pd.DataFrame(rows)

    # 5. Model selection rule (CV only) -------------------------------------------
    # Keep models within 0.005 ROC-AUC of the best (or within one CV standard error of
    # the best, whichever is wider: on small data a 0.005 gap is noise). Among them
    # prefer the lowest false-approval rate (a false approval costs a lender more than
    # a manual review), and then the simpler / more interpretable model.
    best = cv_table.loc[cv_table.cv_roc_auc.idxmax()]
    tol = max(0.005, float(best.cv_roc_auc_std) / np.sqrt(config.CV_FOLDS))
    shortlist = cv_table[cv_table.cv_roc_auc >= best.cv_roc_auc - tol].copy()
    shortlist["far_rounded"] = shortlist.cv_false_approval_rate.round(2 if tol > 0.005 else 3)
    chosen = shortlist.sort_values(["far_rounded", "interpretability_rank", "cv_roc_auc"],
                                   ascending=[True, True, False]).iloc[0]["model"]
    plog(f"selected model: {chosen}  (AUC tolerance {tol:.4f}; shortlist: {shortlist.model.tolist()})")
    final = fitted[chosen]

    # 6. Thresholds from out-of-fold predictions of the chosen configuration ------
    # The binary threshold maximises Youden's J (true-approval rate minus false-approval
    # rate), which weighs both error types equally. Maximising F1 on the approved class
    # would push the threshold down and approve almost everyone when approvals are the
    # majority class.
    oof = cross_val_predict(clone(final), X_tr, y_tr, cv=CV, method="predict_proba")[:, 1]
    fpr_c, tpr_c, thr_c = roc_curve(y_tr, oof)
    ok = np.isfinite(thr_c)
    decision_thr = round(float(np.clip(thr_c[ok][np.argmax((tpr_c - fpr_c)[ok])], 0.01, 0.99)), 3)
    lo_data, hi_data = review_band(y_tr, oof, profile.band_target_precision)
    lo = min(lo_data, config.POLICY_REVIEW_BAND[0])
    hi = max(hi_data, config.POLICY_REVIEW_BAND[1])
    in_band = (oof > lo) & (oof < hi)
    plog(f"decision threshold={decision_thr}  review band=({lo}, {hi})  OOF share in band={in_band.mean():.3%}")

    # 7. Held-out test evaluation (reporting only) --------------------------------
    test, probs = {}, {}
    for name, model in fitted.items():
        p = model.predict_proba(X_te)[:, 1]
        probs[name] = p
        test[name] = test_metrics(y_te, p, 0.5)
    p_final = probs[chosen]
    final_test = test_metrics(y_te, p_final, decision_thr)
    band_te = (p_final > lo) & (p_final < hi)
    outside = ~band_te
    band_stats = {
        "share_routed_to_review": float(band_te.mean()),
        "accuracy_outside_band": float(((p_final[outside] >= hi).astype(int) == y_te[outside]).mean()) if outside.any() else None,
        "approved_by_model": int((p_final >= hi).sum()), "rejected_by_model": int((p_final <= lo).sum()),
        "false_approvals_outside_band": int(((p_final >= hi) & (y_te == 0)).sum()),
        "false_rejections_outside_band": int(((p_final <= lo) & (y_te == 1)).sum()),
    }
    plog(f"final test: {json.dumps({k: round(v, 4) for k, v in final_test.items() if isinstance(v, float)})}")
    plog(f"review band on test: {band_stats}")

    # 8. Plots: ROC, PR, confusion matrices, calibration ------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        ax[0].plot(fpr, tpr, lw=2.2 if name == chosen else 1, label=f"{name} (AUC {roc_auc_score(y_te, p):.3f})")
        pr, rc, _ = precision_recall_curve(y_te, p)
        ax[1].plot(rc, pr, lw=2.2 if name == chosen else 1, label=f"{name} (AP {average_precision_score(y_te, p):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.7)
    ax[0].set(title=f"ROC curve (test set) – {profile.title}", xlabel="False approval rate", ylabel="True approval rate")
    ax[1].set(title="Precision–Recall curve (test set)", xlabel="Recall (approved)", ylabel="Precision (approved)")
    for a in ax:
        a.legend(fontsize=8)
    savefig("roc_pr_curves.png")

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for a, (name, p) in zip(axes.ravel(), probs.items()):
        ConfusionMatrixDisplay(confusion_matrix(y_te, (p >= 0.5).astype(int)),
                               display_labels=["Rejected", "Approved"]).plot(ax=a, colorbar=False, cmap="Blues")
        a.set_title(name + (" (selected)" if name == chosen else ""))
    savefig("confusion_matrices.png")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay(confusion_matrix(y_te, (p_final >= decision_thr).astype(int)),
                           display_labels=["Rejected", "Approved"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{chosen} @ threshold {decision_thr}")
    savefig("confusion_matrix_final.png")

    frac, mean_p = calibration_curve(y_te, p_final, n_bins=10 if len(y_te) > 300 else 5, strategy="quantile")
    plt.figure(figsize=(5.5, 5))
    plt.plot(mean_p, frac, "o-", label=chosen)
    plt.plot([0, 1], [0, 1], "k--", lw=0.7, label="perfect calibration")
    plt.xlabel("Predicted approval probability")
    plt.ylabel("Observed approval rate")
    plt.legend()
    plt.title("Calibration (test set)")
    savefig("calibration.png")

    # 9. Fairness check on the test set -------------------------------------------------
    # Group attributes come from the cleaned frame, so attributes that are NOT model
    # inputs (e.g. gender, marital status) can still be audited.
    fair = {}
    yhat = (p_final >= decision_thr).astype(int)
    groups_te = df.loc[X_te.index]
    for g in profile.fairness_cols:
        grp = {}
        col = groups_te[g].fillna("Not stated").astype(str)
        for lvl in sorted(col.unique()):
            m = (col == lvl).to_numpy()
            yt, yp = y_te[m], yhat[m]
            grp[lvl] = {"n": int(m.sum()), "actual_approval_rate": float(yt.mean()),
                        "predicted_approval_rate": float(yp.mean()),
                        "true_positive_rate": float(recall_score(yt, yp, zero_division=0)),
                        "false_approval_rate": float(false_approval_rate(yt, yp))}
        big = {k: v for k, v in grp.items() if v["n"] >= 10} or grp   # ignore tiny groups in the gaps
        rates = [v["predicted_approval_rate"] for v in big.values()]
        tprs = [v["true_positive_rate"] for v in big.values()]
        fars = [v["false_approval_rate"] for v in big.values()]
        fair[g] = {"groups": grp, "demographic_parity_difference": float(max(rates) - min(rates)),
                   "equal_opportunity_difference": float(max(tprs) - min(tprs)),
                   "false_approval_rate_difference": float(max(fars) - min(fars)),
                   "used_by_model": g in selected}

    # 10. Save model + background sample + metadata -------------------------------------
    X_tr_eng = final.named_steps["features"].transform(X_tr)
    joblib.dump(final, profile.pipeline_path)
    joblib.dump(X_tr_eng[selected].reset_index(drop=True), profile.background_path)
    eng_all = profile.builder().transform(X)

    meta = {
        "profile": profile.key,
        "title": profile.title,
        "categories_served": profile.categories_served,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"name": profile.dataset_name, "short": profile.dataset_short, "licence": profile.licence,
                    "rows": int(len(df)), "train_rows": int(len(X_tr)), "test_rows": int(len(X_te)),
                    "approved_share": float(y.mean()), "cleaning": clean_report},
        "warning": profile.warning,
        "limitations": profile.limitations,
        "sensitive_note": profile.sensitive_note,
        "model_name": chosen,
        "model_params": cv_table.set_index("model").loc[chosen, "best_params"],
        "selected_features": selected,
        "thresholds": {"decision": decision_thr, "review_low": lo, "review_high": hi,
                       "data_driven_band": [lo_data, hi_data], "policy_band": list(config.POLICY_REVIEW_BAND),
                       "band_target_precision": profile.band_target_precision},
        "training_ranges": {c: {"min": float(df[c].min()), "max": float(df[c].max())} for c in profile.raw_numeric},
        "engineered_ranges": {c: {"min": float(eng_all[c].min()), "max": float(eng_all[c].max())}
                              for c in profile.engineered},
        "term_col": profile.term_col, "term_unit": profile.term_unit,
        "term_values": sorted(int(v) for v in df[profile.term_col].dropna().unique()),
        "categories": {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in profile.raw_categorical},
        "test_metrics": final_test, "review_band_test": band_stats,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "shap": shap.__version__},
    }
    profile.metadata_path.write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")

    # 11. Explainability: global SHAP plots, example waterfalls, SHAP-vs-LIME agreement ----
    plog("computing SHAP global explanations...")
    explainer = LoanExplainer(final, meta, X_tr_eng)
    X_te_sel = final[:2].transform(X_te)
    sample = X_te_sel.sample(min(400, len(X_te_sel)), random_state=RS)
    sv, base = explainer.shap_by_feature(sample)
    labels = [FEATURE_LABELS.get(c, c) for c in selected]
    disp = sample.copy()
    for c in explainer.cat_features:            # colour categorical dots by their level code
        disp[c] = disp[c].map({v: i for i, v in enumerate(explainer.cat_levels[c])})
    disp = disp.astype(float)
    shap.summary_plot(sv.to_numpy(), disp.to_numpy(), feature_names=labels, show=False)
    plt.title(f"SHAP summary – {chosen} ({explainer.shap_units})")
    savefig("shap_summary.png")
    shap.summary_plot(sv.to_numpy(), disp.to_numpy(), feature_names=labels, plot_type="bar", show=False)
    plt.title("Mean |SHAP| – global feature importance")
    savefig("shap_bar.png")
    global_imp = sv.abs().mean().sort_values(ascending=False)

    for tag, idx in (("approved", int(np.argmax(p_final))), ("rejected", int(np.argmin(p_final)))):
        row = X_te.iloc[idx].to_dict()
        e = explainer.explain(row, lime_samples=1000)
        (profile.figures_dir / f"shap_waterfall_example_{tag}.png").write_bytes(
            explainer.waterfall_png(e, FEATURE_LABELS))
        if tag == "rejected":
            lime_rows = e.lime[:8][::-1]
            plt.figure(figsize=(7.5, 0.45 * len(lime_rows) + 1.2))
            plt.barh([r["rule"] for r in lime_rows], [r["weight"] for r in lime_rows],
                     color=["#2a9d8f" if r["weight"] > 0 else "#d1495b" for r in lime_rows])
            plt.axvline(0, color="#333", lw=0.7)
            plt.xlabel("LIME weight (towards approval →)")
            plt.title(f"LIME explanation – example test application (model estimate {e.probability:.0%})")
            savefig("lime_example.png")

    plog("comparing SHAP and LIME on test applications...")
    n_cmp = min(100, len(X_te_sel))
    agree = []
    lime_imp = pd.Series(0.0, index=selected)
    for _, r in X_te_sel.sample(n_cmp, random_state=RS).iterrows():
        one = pd.DataFrame([r])
        s, _ = explainer.shap_by_feature(one)
        s_rows = sorted([{"feature": f, "contribution": float(s.iloc[0][f])} for f in selected],
                        key=lambda d: -abs(d["contribution"]))
        l_rows, _, _ = explainer.lime_for_row(one, num_samples=1500)
        for lr in l_rows:
            lime_imp[lr["feature"]] += abs(lr["weight"]) / n_cmp
        agree.append(compare_rankings(s_rows, l_rows))
    ag = pd.DataFrame(agree)
    agreement = {
        "n": n_cmp,
        "top_feature_match_rate": float(ag.top_feature_match.mean()),
        "mean_top3_overlap": float(ag.top3_overlap.mean()),
        "mean_sign_agreement": float(ag.sign_agreement.mean()),
        "mean_rank_correlation": float(ag.rank_correlation.dropna().mean()) if ag.rank_correlation.notna().any() else None,
        "global_mean_abs_shap": global_imp.round(5).to_dict(),
        "global_mean_abs_lime_weight": lime_imp.sort_values(ascending=False).round(5).to_dict(),
    }

    # 12. Reports ---------------------------------------------------------------
    results = {"profile": profile.key, "cleaning": clean_report, "feature_selection": fs_report, "cv_results": rows,
               "selected_model": chosen, "selection_shortlist": shortlist.model.tolist(), "selection_tolerance": tol,
               "test_results_all_models_at_0.5": test, "final_test": final_test,
               "thresholds": meta["thresholds"], "review_band_test": band_stats,
               "fairness": fair, "shap_vs_lime": agreement, "shap_units": explainer.shap_units}
    (profile.reports_dir / "training_results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    write_markdown_report(profile, results, meta)
    plog(f"done. artefacts in {profile.models_dir.relative_to(config.ROOT).as_posix()}/ "
         f"and {profile.reports_dir.relative_to(config.ROOT).as_posix()}/")
    logfile.close()
    return results


def write_markdown_report(profile, r, meta):
    def pct(x):
        return "—" if x is None else f"{x:.1%}"

    cv = pd.DataFrame(r["cv_results"])
    cv_md = "| Model | CV ROC-AUC | CV F1 | CV Precision | CV Recall | CV False-approval rate |\n|---|---|---|---|---|---|\n" + "\n".join(
        f"| {x.model}{' **(selected)**' if x.model == r['selected_model'] else ''} | {x.cv_roc_auc:.4f} ± {x.cv_roc_auc_std:.4f} | "
        f"{x.cv_f1:.4f} | {x.cv_precision:.4f} | {x.cv_recall:.4f} | {x.cv_false_approval_rate:.4f} |"
        for x in cv.itertuples())
    te = r["test_results_all_models_at_0.5"]
    te_md = "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | False approvals | False rejections |\n|---|---|---|---|---|---|---|---|---|\n" + "\n".join(
        f"| {k} | {v['accuracy']:.4f} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} | {v['roc_auc']:.4f} | "
        f"{v['pr_auc']:.4f} | {v['confusion_matrix']['fp']} | {v['confusion_matrix']['fn']} |" for k, v in te.items())
    f = r["final_test"]
    b = r["review_band_test"]
    th = r["thresholds"]
    fs = r["feature_selection"]
    ds = meta["dataset"]
    fair_md = ""
    for g, d in r["fairness"].items():
        fair_md += f"\n**{FEATURE_LABELS.get(g, g)}** (used by model: {'yes' if d['used_by_model'] else 'no'}): demographic-parity difference " \
                   f"{d['demographic_parity_difference']:.3f}, equal-opportunity difference {d['equal_opportunity_difference']:.3f}, " \
                   f"false-approval-rate difference {d['false_approval_rate_difference']:.3f}\n\n| Group | n | Actual approval | Predicted approval | TPR | False-approval rate |\n|---|---|---|---|---|---|\n"
        fair_md += "\n".join(f"| {k} | {v['n']} | {pct(v['actual_approval_rate'])} | {pct(v['predicted_approval_rate'])} | "
                             f"{v['true_positive_rate']:.3f} | {v['false_approval_rate']:.3f} |" for k, v in d["groups"].items()) + "\n"
    a = r["shap_vs_lime"]
    near_perfect = f["roc_auc"] > 0.98
    band_note = ("The model is near-perfect on this dataset, so the data-driven band is very narrow, and the policy band "
                 "makes sure borderline estimates still go to a human." if near_perfect else
                 "The final band is the wider of the two, so only confident estimates are auto-labelled.")
    cleaning_lines = "\n".join(f"* {c}" for c in profile.cleaning_notes)
    limitations = "\n".join(f"* {x}" for x in profile.limitations)
    md = f"""# Model training report – {profile.title}

Generated by `python -m ml.train --model {profile.key}` on {meta['trained_at']}. All numbers below are computed by that run.

Used for loan categories: **{', '.join(profile.categories_served)}**.

## 1. Data and cleaning
* Dataset: {ds['name']}. Licence: {ds['licence']}.
* Rows: {r['cleaning']['rows_in']:,}; duplicates removed: {r['cleaning']['duplicates_removed']}. Approved share: {pct(ds['approved_share'])}.
{cleaning_lines}
* Cleaning summary: `{json.dumps({k: v for k, v in r['cleaning'].items() if k not in ('rows_in', 'rows_out', 'duplicates_removed')})}`
* Split: stratified 80/20, giving {ds['train_rows']:,} training rows and {ds['test_rows']:,} test rows.
  The test set was used only in the final evaluation.

## 2. Preprocessing (inside the sklearn Pipeline, so it is fitted on training folds only)
| Step | Why |
|---|---|
| Feature builder adds {', '.join(profile.engineered)} | Interpretable affordability ratios that make the explanations meaningful |
| Median imputation (numeric), most-frequent imputation (categorical) | Handles missing values without dropping applications |
| Winsorising at the 1st and 99th training percentiles | Limits the influence of extreme values (IQR outliers) without deleting valid rows |
| Standard scaling | Needed by Logistic Regression; has no effect on tree models |
| One-hot encoding (binary categories collapsed to one column) | {', '.join(profile.raw_categorical)} |
| Class imbalance | Approved share {pct(ds['approved_share'])}. Each model's search compared no weighting with balanced class weights where supported; no resampling (SMOTE) was needed |

## 3. Feature selection
{fs['method']}

Candidate raw inputs: {', '.join(fs['candidate_raw'])}. Selected features: **{', '.join(fs['selected'])}**.
CV ROC-AUC with the selected features is {fs['cv_auc_selected']:.4f}, compared with {fs['cv_auc_all_features']:.4f} using all candidates.

| Raw input | Mean AUC drop when permuted | Std | Direct model candidate |
|---|---|---|---|
""" + "\n".join(f"| {k} | {v['mean_auc_drop']:.5f} | {v['std']:.5f} | {'yes' if k in fs['candidate_raw'] else 'no (feeds ratios only)'} |"
                for k, v in fs["raw_importance"].items()) + f"""

## 4. Model comparison (5-fold CV on the training split, randomised hyper-parameter search)
{cv_md}

**Selection rule:** keep every model within {r['selection_tolerance']:.4f} CV ROC-AUC of the best (0.005, or one standard
error of the best model's CV AUC if that is wider). Among those, prefer the lowest CV false-approval rate, because a wrongly
approved loan costs more than a manual review. If still tied, prefer the more interpretable model.
Shortlist: {', '.join(r['selection_shortlist'])}. Selected: **{r['selected_model']}**.

## 5. Held-out test set
All models at a 0.5 threshold:

{te_md}

**Selected model at its tuned threshold ({th['decision']}, chosen by maximising Youden's J – true-approval rate minus false-approval rate – on out-of-fold training predictions):**
accuracy {f['accuracy']:.4f}, precision {f['precision']:.4f}, recall {f['recall']:.4f}, F1 {f['f1']:.4f}, ROC-AUC {f['roc_auc']:.4f},
PR-AUC {f['pr_auc']:.4f}, Brier score {f['brier']:.4f}.
False approvals: {f['confusion_matrix']['fp']} (rate {pct(f['false_approval_rate'])}). False rejections: {f['confusion_matrix']['fn']} (rate {pct(f['false_rejection_rate'])}).

### Three-way decision ("Needs Further Review")
The band is the wider of two ranges:
* the **data-driven band** {th['data_driven_band']}, chosen on out-of-fold training predictions so that automatic calls
  were at least {pct(th['band_target_precision'])} correct on held-out folds
* a fixed **policy band** {th['policy_band']}

{band_note}

Final rule:
* probability ≥ {th['review_high']} → **Likely Approved**
* probability ≤ {th['review_low']} → **Likely Rejected**
* otherwise → **Needs Further Review**, which goes to a loan officer

On the test set, {pct(b['share_routed_to_review'])} of applications were routed to review. Accuracy on the remaining automatic calls was {pct(b['accuracy_outside_band'])},
with {b['false_approvals_outside_band']} false approvals and {b['false_rejections_outside_band']} false rejections.

Figures: `figures/roc_pr_curves.png`, `figures/confusion_matrices.png`, `figures/confusion_matrix_final.png`, `figures/calibration.png`.

## 6. Fairness check (test set, at the tuned threshold)
{profile.sensitive_note} Differences are computed over groups with at least 10 test applications.
{fair_md}

## 7. Explainability
* Global SHAP: `figures/shap_summary.png` (beeswarm) and `figures/shap_bar.png` (mean |SHAP|).
  SHAP values are in **{r['shap_units']}** units.
* Example per-application waterfalls: `figures/shap_waterfall_example_approved.png` and `figures/shap_waterfall_example_rejected.png`.
* Example LIME explanation: `figures/lime_example.png`.

### SHAP vs LIME on {a['n']} random test applications
| Measure | Value |
|---|---|
| Same most-important feature | {pct(a['top_feature_match_rate'])} |
| Mean overlap of top-3 features | {pct(a['mean_top3_overlap'])} |
| Mean agreement on direction (helps or hurts) | {pct(a['mean_sign_agreement'])} |
| Mean Spearman rank correlation of importance | {a['mean_rank_correlation'] if a['mean_rank_correlation'] is None else round(a['mean_rank_correlation'], 3)} |

Global mean |SHAP|: {', '.join(f'{k}={v}' for k, v in a['global_mean_abs_shap'].items())}

Global mean |LIME weight|: {', '.join(f'{k}={v}' for k, v in a['global_mean_abs_lime_weight'].items())}

**Why the two methods can disagree:**
* SHAP computes Shapley values for the model against a background sample. Its contributions add up exactly to the
  prediction minus the baseline, and they are deterministic.
* LIME fits a small weighted linear model to random perturbations around the applicant, after splitting each feature
  into quartile bins. Its weights describe the effect of the applicant's bin locally. They are approximate, depend on
  the random sample, and do not add up to the prediction.
* When features are correlated or interact, the two methods can rank secondary factors differently. The main driver
  usually matches. The app shows both and flags disagreement.

## 8. Known limitations
{limitations}
* This is an educational eligibility estimate. It is not a credit decision by an RBI-regulated bank or NBFC.
"""
    (profile.reports_dir / "model_report.md").write_text(md, encoding="utf-8")


def main(which="all", quick=False):
    keys = list(profiles.PROFILES) if which == "all" else [which]
    for k in keys:
        train_profile(profiles.get(k), quick=quick)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["all", *profiles.PROFILES], default="all")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    main(args.model, args.quick)
